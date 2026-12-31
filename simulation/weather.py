"""Live weather for the corridor, and what it does to the traffic.

Two halves:

1. **Acquisition.**  :class:`WeatherService` reads the current conditions at
   the corridor from Open-Meteo (no API key) on a background thread, every
   ``refresh_interval_s``.  The control loop never waits for the network: it
   reads whatever the service last stored.  Each good response is cached to
   disk; when the network is down the cache is used (marked stale), and when
   there is no usable cache a fixed profile is used (marked as such).  So the
   simulation always has weather, and the dashboard always says where it
   came from.

2. **Effect.**  :func:`derive_effect` turns a reading into a small set of
   driving parameters -- desired-speed factor, acceleration/deceleration,
   reaction time (tau), driver imperfection (sigma), minimum gap -- that the
   traffic engine applies to every vehicle type.  The model is continuous, not
   a lookup table: wetness saturates with rainfall, low visibility slows
   drivers, strong wind slows them a little, and the speed response to
   reduced friction follows the published friction-device speed curve.

   Numbers are engineering assumptions taken from the literature range
   (FHWA reports roughly 6-17 % free-flow speed loss in heavy rain and
   10-12 % in low visibility).  They are documented, not calibrated against
   Nagpur data.

Deterministic profiles (``clear``, ``rain``, ``heavy_rain``, ``fog``,
``storm``, ``haze``) exist so comparison runs do not depend on a changing
live feed (``--weather clear``).

Every reading is labelled ``EXTERNAL_API`` when it came from the feed.
"""

from __future__ import annotations

import json
import logging
import math
import random
import threading
import time
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from controller.observation import IST

LOGGER = logging.getLogger(__name__)

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
USER_AGENT = "AEMTIS-traffic-prototype/1.0"

# -- continuous model constants (see module docstring) ----------------------

RAIN_WETNESS_SCALE_MM_H = 2.5
RAIN_FRICTION_LOSS = 0.40
SNOW_WETNESS_SCALE_CM_H = 1.0
SNOW_FRICTION_LOSS = 0.65
VISIBILITY_SPEED_LOSS = 0.15
VISIBILITY_SCALE_M = 300.0
WIND_ONSET_KMH = 24.0
WIND_SCALE_KMH = 24.0
WIND_SPEED_LOSS = 0.06
TAU_SEVERITY_GAIN = 1.8
SIGMA_SEVERITY_GAIN = 0.25
MIN_GAP_SEVERITY_GAIN = 0.15
#: A road stays wet after the rain stops; recent hours count at this weight.
RECENT_RAIN_WEIGHT = 0.5

# -- WMO weather codes -> words ----------------------------------------------

WMO_CODES = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Drizzle",
    55: "Dense drizzle",
    56: "Freezing drizzle",
    57: "Dense freezing drizzle",
    61: "Light rain",
    63: "Rain",
    65: "Heavy rain",
    66: "Freezing rain",
    67: "Heavy freezing rain",
    71: "Light snow",
    73: "Snow",
    75: "Heavy snow",
    77: "Snow grains",
    80: "Light rain showers",
    81: "Rain showers",
    82: "Violent rain showers",
    85: "Snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with hail",
    99: "Thunderstorm with heavy hail",
}

#: Places for ``location: random``, kept from the earlier single-junction
#: iteration.  A random offset near a real city avoids landing in the sea.
URBAN_CENTRES = (
    ("Delhi", 28.6139, 77.2090),
    ("Mumbai", 19.0760, 72.8777),
    ("Bengaluru", 12.9716, 77.5946),
    ("Hyderabad", 17.3850, 78.4867),
    ("Chennai", 13.0827, 80.2707),
    ("Pune", 18.5204, 73.8567),
    ("Nagpur", 21.1458, 79.0882),
    ("Kolkata", 22.5726, 88.3639),
    ("Ahmedabad", 23.0225, 72.5714),
)


@dataclass(frozen=True)
class WeatherReading:
    """Conditions at one place and time, with where they came from."""

    location: str
    latitude: float
    longitude: float
    temperature_c: float = 28.0
    humidity_pct: float = 50.0
    #: Precipitation *rates*, per hour, whatever the feed's interval.
    rain_mm_h: float = 0.0
    snowfall_cm_h: float = 0.0
    #: Precipitation over the last few hours, for residual road wetness.
    recent_rain_mm: float = 0.0
    weather_code: int = 0
    visibility_m: float = 20000.0
    wind_kmh: float = 5.0
    gust_kmh: float = 10.0
    cloud_cover_pct: float = 0.0
    is_day: bool = True
    #: When the provider says the conditions applied (local time string).
    observed_at: str = ""
    #: When this process obtained the reading.
    fetched_at: str = ""
    #: ``live`` (fresh from the feed), ``cache`` (an earlier live reading),
    #: ``profile`` (a fixed test profile), or ``off``.
    origin: str = "profile"
    provider: str = ""
    note: str = ""

    @property
    def condition(self) -> str:
        return WMO_CODES.get(int(self.weather_code), f"WMO code {self.weather_code}")

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["condition"] = self.condition
        return payload


@dataclass(frozen=True)
class WeatherEffect:
    """What a reading does to drivers and vehicles in the simulation."""

    friction: float = 1.0
    #: Multiplies every vehicle type's desired-speed factor.
    speed_factor: float = 1.0
    accel_factor: float = 1.0
    decel_factor: float = 1.0
    #: Multiplies the car-following reaction time (``tau``).
    tau_factor: float = 1.0
    #: Added to driver imperfection (``sigma``).
    sigma_add: float = 0.0
    min_gap_factor: float = 1.0
    #: Analytic saturation-flow ratio against dry conditions.
    capacity_factor: float = 1.0
    #: 0 = no effect, 1 = the worst the model produces.
    severity: float = 0.0
    wetness: float = 0.0
    visibility_index: float = 0.0
    wind_index: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {key: round(value, 4) for key, value in asdict(self).items()}

    def summary(self) -> str:
        if self.severity < 0.005:
            return "no measurable effect on driving"
        return (
            f"speed x{self.speed_factor:.2f}, reaction time x{self.tau_factor:.2f}, "
            f"gaps x{self.min_gap_factor:.2f}, capacity x{self.capacity_factor:.2f}"
        )


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-value))


def derive_effect(reading: WeatherReading) -> WeatherEffect:
    """Continuous weather -> driving-behaviour model."""
    if reading.origin == "off":
        return WeatherEffect()

    rain = max(0.0, reading.rain_mm_h) + RECENT_RAIN_WEIGHT * max(
        0.0, reading.recent_rain_mm
    ) / 3.0
    snow = max(0.0, reading.snowfall_cm_h)

    wetness = 1.0 - math.exp(-rain / RAIN_WETNESS_SCALE_MM_H)
    snow_index = 1.0 - math.exp(-snow / SNOW_WETNESS_SCALE_CM_H)

    precipitating = rain > 0.01 or snow > 0.01
    freezing = _sigmoid((1.5 - reading.temperature_c) / 1.0) if precipitating else 0.0
    ice = max(snow_index, wetness * freezing)

    friction = _clamp(
        1.0 - RAIN_FRICTION_LOSS * wetness - SNOW_FRICTION_LOSS * ice, 0.35, 1.0
    )
    # Friction-device speed response.
    if friction >= 0.999:
        friction_speed = 1.0
    else:
        friction_speed = -0.3491 * friction * friction + 0.8922 * friction + 0.4493
    friction_speed = _clamp(friction_speed, 0.50, 1.0)

    visibility_index = math.exp(-max(1.0, reading.visibility_m) / VISIBILITY_SCALE_M)
    visibility_speed = 1.0 - VISIBILITY_SPEED_LOSS * visibility_index

    wind = max(reading.wind_kmh, 0.6 * reading.gust_kmh)
    wind_index = 1.0 - math.exp(-max(0.0, wind - WIND_ONSET_KMH) / WIND_SCALE_KMH)
    wind_speed = 1.0 - WIND_SPEED_LOSS * wind_index

    driver_speed = visibility_speed * wind_speed
    speed_factor = _clamp(friction_speed * driver_speed, 0.50, 1.0)
    severity = _clamp(1.0 - speed_factor, 0.0, 1.0)

    traction = math.sqrt(friction)
    accel = _clamp(traction * driver_speed, 0.55, 1.0)
    decel = _clamp(traction * driver_speed, 0.55, 1.0)
    tau = 1.0 + TAU_SEVERITY_GAIN * severity
    sigma_add = SIGMA_SEVERITY_GAIN * severity
    min_gap = 1.0 + MIN_GAP_SEVERITY_GAIN * severity

    # Krauss gross headway: (length + minGap) / speed + tau, for a typical
    # 4.4 m car with a 2.5 m gap at 13 m/s.
    dry = (4.4 + 2.5) / 13.0 + 1.0
    wet = (4.4 + 2.5 * min_gap) / (13.0 * speed_factor) + tau
    capacity = _clamp(dry / wet, 0.40, 1.0)

    return WeatherEffect(
        friction=friction,
        speed_factor=speed_factor,
        accel_factor=accel,
        decel_factor=decel,
        tau_factor=tau,
        sigma_add=sigma_add,
        min_gap_factor=min_gap,
        capacity_factor=capacity,
        severity=severity,
        wetness=wetness,
        visibility_index=visibility_index,
        wind_index=wind_index,
    )


# -- fixed profiles ---------------------------------------------------------

PROFILES: dict[str, dict[str, Any]] = {
    "clear": dict(weather_code=0, temperature_c=30.0, visibility_m=20000.0, wind_kmh=8.0, gust_kmh=15.0),
    "haze": dict(weather_code=3, temperature_c=27.0, visibility_m=1500.0, wind_kmh=4.0, gust_kmh=8.0, cloud_cover_pct=80.0),
    "rain": dict(weather_code=63, temperature_c=25.0, rain_mm_h=3.0, recent_rain_mm=6.0, visibility_m=6000.0, wind_kmh=15.0, gust_kmh=28.0, humidity_pct=90.0, cloud_cover_pct=100.0),
    "heavy_rain": dict(weather_code=65, temperature_c=24.0, rain_mm_h=12.0, recent_rain_mm=25.0, visibility_m=1500.0, wind_kmh=25.0, gust_kmh=45.0, humidity_pct=97.0, cloud_cover_pct=100.0),
    "fog": dict(weather_code=45, temperature_c=14.0, visibility_m=120.0, wind_kmh=3.0, gust_kmh=5.0, humidity_pct=99.0, cloud_cover_pct=100.0),
    "storm": dict(weather_code=95, temperature_c=26.0, rain_mm_h=20.0, recent_rain_mm=30.0, visibility_m=800.0, wind_kmh=45.0, gust_kmh=80.0, humidity_pct=95.0, cloud_cover_pct=100.0),
}


def profile_reading(name: str, location: str, latitude: float, longitude: float) -> WeatherReading:
    values = PROFILES.get(name, PROFILES["clear"])
    now = datetime.now(IST)
    return WeatherReading(
        location=location,
        latitude=latitude,
        longitude=longitude,
        observed_at=now.strftime("%Y-%m-%dT%H:%M"),
        fetched_at=now.isoformat(timespec="seconds"),
        origin="profile",
        provider=f"fixed profile '{name if name in PROFILES else 'clear'}'",
        note="deterministic test profile, not a live observation",
        **values,
    )


def parse_open_meteo(payload: dict[str, Any], location: str) -> WeatherReading:
    """Turn an Open-Meteo ``current`` response into a reading."""
    current = payload.get("current") or {}
    if not current:
        raise ValueError("response has no 'current' block")

    interval = float(current.get("interval") or 3600.0)
    per_hour = 3600.0 / interval if interval > 0 else 1.0

    def number(key: str, default: float = 0.0) -> float:
        value = current.get(key)
        try:
            return float(value) if value is not None else default
        except (TypeError, ValueError):
            return default

    rain = (number("rain") + number("showers")) or number("precipitation")
    hourly = payload.get("hourly") or {}
    recent = sum(
        float(value)
        for value in (hourly.get("precipitation") or [])
        if isinstance(value, (int, float))
    )

    return WeatherReading(
        location=location,
        latitude=float(payload.get("latitude", 0.0)),
        longitude=float(payload.get("longitude", 0.0)),
        temperature_c=number("temperature_2m", 28.0),
        humidity_pct=number("relative_humidity_2m", 50.0),
        rain_mm_h=rain * per_hour,
        snowfall_cm_h=number("snowfall") * per_hour,
        recent_rain_mm=recent,
        weather_code=int(number("weather_code", 0)),
        visibility_m=number("visibility", 20000.0),
        wind_kmh=number("wind_speed_10m", 0.0),
        gust_kmh=number("wind_gusts_10m", 0.0),
        cloud_cover_pct=number("cloud_cover", 0.0),
        is_day=bool(int(number("is_day", 1))),
        observed_at=str(current.get("time", "")),
        fetched_at=datetime.now(IST).isoformat(timespec="seconds"),
        origin="live",
        provider="Open-Meteo",
    )


@dataclass
class WeatherState:
    """What the service currently believes, read by the control loop."""

    reading: WeatherReading
    effect: WeatherEffect
    version: int = 0
    last_error: str = ""
    next_refresh_at: float = 0.0
    history: list[dict[str, Any]] = field(default_factory=list)


class WeatherService:
    """Fetches weather in the background; never blocks the caller.

    ``mode`` is ``live`` (Open-Meteo, falling back to cache then the
    fallback profile), ``off`` (no weather effect at all), or the name of a
    fixed profile.
    """

    def __init__(
        self,
        *,
        mode: str = "live",
        latitude: float = 21.1412,
        longitude: float = 79.0802,
        location: str = "Nagpur corridor",
        refresh_interval_s: float = 300.0,
        timeout_s: float = 8.0,
        fallback_profile: str = "clear",
        cache_path: Path | None = None,
        cache_max_age_s: float = 21600.0,
        random_location: bool = False,
        seed: int | None = None,
    ):
        self.mode = (mode or "live").strip().lower()
        self.latitude = float(latitude)
        self.longitude = float(longitude)
        self.location = location
        self.refresh_interval_s = max(60.0, float(refresh_interval_s))
        self.timeout_s = float(timeout_s)
        self.fallback_profile = fallback_profile if fallback_profile in PROFILES else "clear"
        self.cache_path = cache_path
        self.cache_max_age_s = float(cache_max_age_s)
        self.random_location = random_location
        self._rng = random.Random(seed)

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None

        initial = self._initial_reading()
        self._state = WeatherState(reading=initial, effect=derive_effect(initial), version=1)
        self._remember(initial)

    # -- construction ----------------------------------------------------

    @classmethod
    def from_settings(
        cls,
        settings: Any,
        *,
        override: str | None = None,
        scenario_weather: str | None = None,
    ) -> "WeatherService":
        config = dict(settings.weather or {})
        mode = (override or scenario_weather or str(config.get("mode", "live"))).lower()

        latitude = config.get("latitude")
        longitude = config.get("longitude")
        location = str(config.get("location_name", "")) or "Nagpur corridor"
        centre = settings.corridor_centre()
        if (latitude is None or longitude is None) and centre is not None:
            latitude, longitude = centre
        if latitude is None or longitude is None:
            latitude, longitude = 21.1412, 79.0802

        cache = config.get("cache_file")
        cache_path = None
        if cache:
            cache_path = Path(str(cache))
            if not cache_path.is_absolute():
                cache_path = settings.root / cache_path

        endpoint = OPEN_METEO_URL
        timeout_s = float(config.get("timeout_s", 8))
        if mode == "unreachable":
            # A weather-service outage, for testing the fallback (report
            # scenario S7): the live path runs against a closed local port,
            # with no cache, so it fails fast and the fallback profile is
            # applied with that provenance recorded.
            mode, endpoint, cache_path, timeout_s = "live", "http://127.0.0.1:9/v1/forecast", None, 2.0

        service = cls(
            mode=mode,
            latitude=float(latitude),
            longitude=float(longitude),
            location=location,
            refresh_interval_s=float(config.get("refresh_interval_s", 300)),
            timeout_s=float(config.get("timeout_s", 8)),
            fallback_profile=str(config.get("fallback_profile", "clear")),
            cache_path=cache_path,
            cache_max_age_s=float(config.get("cache_max_age_s", 21600)),
            random_location=str(config.get("location", "corridor")).lower() == "random",
        )
        service.endpoint = endpoint
        service.timeout_s = timeout_s
        return service

    def _initial_reading(self) -> WeatherReading:
        if self.mode == "off":
            return replace(
                profile_reading("clear", self.location, self.latitude, self.longitude),
                origin="off",
                provider="weather switched off",
                note="no weather effect applied",
            )
        if self.mode in PROFILES:
            return profile_reading(self.mode, self.location, self.latitude, self.longitude)
        cached = self._load_cache()
        if cached is not None:
            return cached
        return replace(
            profile_reading(self.fallback_profile, self.location, self.latitude, self.longitude),
            note="no live reading yet; using the fallback profile",
        )

    # -- lifecycle -------------------------------------------------------

    @property
    def live(self) -> bool:
        return self.mode == "live"

    def start(self) -> None:
        if not self.live or self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name="aemtis-weather", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def refresh_now(self) -> None:
        """Ask the background thread for an immediate refresh."""
        self._wake.set()

    # -- reads -----------------------------------------------------------

    def current(self) -> WeatherState:
        with self._lock:
            return WeatherState(
                reading=self._state.reading,
                effect=self._state.effect,
                version=self._state.version,
                last_error=self._state.last_error,
                next_refresh_at=self._state.next_refresh_at,
                history=list(self._state.history),
            )

    @property
    def version(self) -> int:
        with self._lock:
            return self._state.version

    def describe(self) -> dict[str, Any]:
        state = self.current()
        reading = state.reading
        seconds = (
            max(0.0, state.next_refresh_at - time.monotonic())
            if self.live and state.next_refresh_at
            else None
        )
        return {
            "mode": self.mode,
            "reading": reading.to_dict(),
            "effect": state.effect.to_dict(),
            "summary": state.effect.summary(),
            "headline": headline(reading),
            "last_error": state.last_error,
            "next_refresh_s": round(seconds) if seconds is not None else None,
            "version": state.version,
        }

    # -- background ------------------------------------------------------

    def _run(self) -> None:
        while not self._stop.is_set():
            self._refresh()
            with self._lock:
                self._state.next_refresh_at = time.monotonic() + self.refresh_interval_s
            self._wake.wait(self.refresh_interval_s)
            self._wake.clear()

    def _refresh(self) -> None:
        latitude, longitude, location = self._where()
        try:
            reading = self.fetch(latitude, longitude, location)
        except Exception as error:  # noqa: BLE001 - network failures are normal
            message = _short(error)
            LOGGER.info("Live weather unavailable: %s", message)
            with self._lock:
                self._state.last_error = message
                reading = self._state.reading
            if reading.origin == "live":
                # Keep the last live reading, but say it is getting old.
                self._publish(
                    replace(reading, origin="cache", note=f"live feed unavailable: {message}")
                )
            return
        self._save_cache(reading)
        with self._lock:
            self._state.last_error = ""
        self._publish(reading)

    def fetch(self, latitude: float, longitude: float, location: str) -> WeatherReading:
        query = urlencode(
            {
                "latitude": f"{latitude:.5f}",
                "longitude": f"{longitude:.5f}",
                "current": (
                    "temperature_2m,relative_humidity_2m,precipitation,rain,showers,"
                    "snowfall,weather_code,visibility,wind_speed_10m,wind_gusts_10m,"
                    "cloud_cover,is_day"
                ),
                "hourly": "precipitation",
                "past_hours": 3,
                "forecast_hours": 1,
                "timezone": "Asia/Kolkata",
            }
        )
        endpoint = getattr(self, "endpoint", OPEN_METEO_URL)
        request = Request(f"{endpoint}?{query}", headers={"User-Agent": USER_AGENT})
        with urlopen(request, timeout=self.timeout_s) as response:  # noqa: S310 - fixed https URL
            payload = json.loads(response.read().decode("utf-8"))
        reading = parse_open_meteo(payload, location)
        # Report the place asked for; the provider snaps to its grid cell.
        return replace(reading, latitude=latitude, longitude=longitude)

    def _where(self) -> tuple[float, float, str]:
        if not self.random_location:
            return self.latitude, self.longitude, self.location
        name, latitude, longitude = self._rng.choice(URBAN_CENTRES)
        return (
            latitude + self._rng.uniform(-0.05, 0.05),
            longitude + self._rng.uniform(-0.05, 0.05),
            f"near {name} (random location)",
        )

    def _publish(self, reading: WeatherReading) -> None:
        effect = derive_effect(reading)
        with self._lock:
            previous = self._state.reading
            changed = (
                _material(previous) != _material(reading)
                or previous.origin != reading.origin
            )
            self._state.reading = reading
            self._state.effect = effect
            if changed:
                self._state.version += 1
        self._remember(reading)

    def _remember(self, reading: WeatherReading) -> None:
        entry = {
            "fetched_at": reading.fetched_at,
            "observed_at": reading.observed_at,
            "origin": reading.origin,
            "condition": reading.condition,
            "temperature_c": reading.temperature_c,
            "rain_mm_h": round(reading.rain_mm_h, 2),
            "visibility_m": reading.visibility_m,
        }
        with self._lock:
            self._state.history.append(entry)
            del self._state.history[:-48]

    # -- cache -----------------------------------------------------------

    def _load_cache(self) -> WeatherReading | None:
        if self.cache_path is None or not self.cache_path.exists():
            return None
        try:
            raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
            raw.pop("condition", None)
            reading = WeatherReading(**raw)
            fetched = datetime.fromisoformat(reading.fetched_at)
        except Exception as error:  # noqa: BLE001 - a bad cache is just ignored
            LOGGER.debug("Ignoring weather cache: %s", error)
            return None
        age = (datetime.now(IST) - fetched).total_seconds()
        if age > self.cache_max_age_s:
            return None
        if abs(reading.latitude - self.latitude) > 0.2 and not self.random_location:
            return None
        minutes = int(age // 60)
        return replace(
            reading,
            origin="cache",
            note=f"last live reading, {minutes} min old; refreshing",
        )

    def _save_cache(self, reading: WeatherReading) -> None:
        if self.cache_path is None:
            return
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            payload = asdict(reading)
            self.cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except OSError as error:
            LOGGER.debug("Could not write the weather cache: %s", error)


def headline(reading: WeatherReading, *, ascii_only: bool = False) -> str:
    """One line for the dashboard (or, with ``ascii_only``, a console)."""
    degree = " C" if ascii_only else "\N{DEGREE SIGN}C"
    parts = [reading.condition, f"{reading.temperature_c:.0f}{degree}"]
    if reading.rain_mm_h > 0.05:
        parts.append(f"rain {reading.rain_mm_h:.1f} mm/h")
    if reading.visibility_m < 10000:
        parts.append(f"visibility {reading.visibility_m / 1000:.1f} km")
    parts.append(f"wind {reading.wind_kmh:.0f} km/h")
    return ", ".join(parts)


def _material(reading: WeatherReading) -> tuple:
    """The fields that change the traffic.  Re-applying for noise is waste."""
    return (
        int(reading.weather_code),
        round(reading.rain_mm_h, 1),
        round(reading.recent_rain_mm, 1),
        round(reading.visibility_m / 250.0),
        round(reading.wind_kmh / 5.0),
        round(reading.temperature_c),
    )


def _short(error: BaseException) -> str:
    text = str(error).strip().splitlines()
    return (text[0] if text else type(error).__name__)[:160]



#: How each class's share responds to bad weather (log-scale per unit of
#: shift): two-wheeler riders switch to cars, autos and buses in rain.
MIX_WEATHER_SENSITIVITY = {
    "car": 0.2,
    "motorcycle": -0.8,
    "auto_rickshaw": 0.1,
    "bus": 0.5,
    "truck": 0.0,
}


def weather_mix(base_mix: dict[str, float], severity: float) -> dict[str, float]:
    """The vehicle mix under weather of this severity (report section 3.4.2).

    Severity 0 returns the base mix (normalised).  The shift saturates at
    severity 0.15 (steady rain): before renormalising, motorcycles fall to
    45 % of their dry share, buses rise by 65 %, cars by 22 %, autos by
    10 %.  With the report's base mix, heavy rain gives about car 64 %,
    motorcycle 9 %, auto 10 %, bus 8 %, truck 9 %.  These are assumptions,
    not Nagpur measurements.
    """
    import math as _math

    shift = max(0.0, min(1.0, float(severity) / 0.15))
    weights = {
        kind: float(share) * _math.exp(MIX_WEATHER_SENSITIVITY.get(kind, 0.0) * shift)
        for kind, share in base_mix.items()
        if float(share) > 0
    }
    total = sum(weights.values()) or 1.0
    return {kind: value / total for kind, value in weights.items()}
