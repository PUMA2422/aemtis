"""Traffic-data providers behind one interface.

Each provider answers one question per probe: *how fast is traffic moving
here, compared with how fast it moves when the road is empty?*  That ratio,
plus a confidence and a closure flag, is all the estimator uses.  Signal
states are never read from a provider.

==========  =========================================================  ======
Provider    Request                                                    Calls
==========  =========================================================  ======
TomTom      Traffic Flow Segment Data, one point per probe             1/probe
HERE        Traffic API v7 ``flow`` for a bounding box of all probes   1 total
Mapbox      Directions ``driving-traffic`` along each probe's road     1/probe
==========  =========================================================  ======

Every answer is checked against the probe's direction of travel: on a
divided road the nearest segment may be the other carriageway.  A mismatch
is kept (congestion is usually similar both ways) but its confidence is
halved and the reading says so.

Keys are never written to logs or error messages.
"""

from __future__ import annotations

import json
import logging
import math
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from live.probes import Probe, direction_matches, metres_between

LOGGER = logging.getLogger(__name__)

USER_AGENT = "AEMTIS-traffic-prototype/1.0"


class ProviderError(RuntimeError):
    """The provider could not answer at all (no key, network, quota...)."""

    def __init__(self, message: str, *, kind: str = "error"):
        super().__init__(message)
        #: no_key | auth | quota | network | bad_response | error
        self.kind = kind


@dataclass
class SegmentReading:
    """One provider's answer for one probe."""

    probe_id: str
    provider: str
    current_speed_kmh: float
    free_flow_speed_kmh: float
    confidence: float = 1.0
    closure: bool = False
    #: HERE's 0-10 jam factor, when available.
    jam_factor: float | None = None
    #: True/False when the answer's direction could be checked.
    direction_ok: bool | None = None
    distance_m: float | None = None
    fetched_at: float = field(default_factory=time.time)
    note: str = ""

    @property
    def ratio(self) -> float:
        """Current / free-flow speed, 0..1 (1 = moving freely)."""
        if self.closure:
            return 0.0
        if self.free_flow_speed_kmh <= 0:
            return 1.0
        return max(0.0, min(1.0, self.current_speed_kmh / self.free_flow_speed_kmh))

    @property
    def match_factor(self) -> float:
        """How much the matched road can be trusted to be the probe's road.

        1 when the provider's segment passes within ``MATCH_NEAR_M`` of the
        probe, falling to 0.1 at ``MATCH_FAR_M`` and beyond: a provider that
        snapped to a road 200 m away is describing some other street.
        """
        if self.distance_m is None or self.distance_m <= MATCH_NEAR_M:
            return 1.0
        if self.distance_m >= MATCH_FAR_M:
            return 0.1
        span = (self.distance_m - MATCH_NEAR_M) / (MATCH_FAR_M - MATCH_NEAR_M)
        return 1.0 - 0.9 * span

    @property
    def effective_confidence(self) -> float:
        value = max(0.0, min(1.0, self.confidence)) * self.match_factor
        if self.direction_ok is False:
            value *= 0.5
        return value

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["ratio"] = round(self.ratio, 3)
        return payload


#: Matched-segment distances (metres) between which trust in a reading fades.
MATCH_NEAR_M = 30.0
MATCH_FAR_M = 100.0
#: Below this effective confidence a reading does not stand for its probe
#: (the estimator falls back to history and the prior; the feed asks the
#: next provider).
USABLE_CONFIDENCE = 0.4


def redact(text: str) -> str:
    """Remove anything that looks like a key from a URL or message."""
    return re.sub(r"(key|apiKey|access_token)=[^&\s]+", r"\1=***", str(text))


def http_json(url: str, timeout: float, *, data: bytes | None = None, headers: dict | None = None) -> Any:
    request = Request(url, data=data, headers={"User-Agent": USER_AGENT, **(headers or {})})
    try:
        with urlopen(request, timeout=timeout) as response:  # noqa: S310 - provider HTTPS URLs
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        code = error.code
        kind = "auth" if code in (401, 403) else "quota" if code == 429 else "bad_response"
        detail = ""
        try:
            detail = error.read().decode("utf-8", errors="ignore")[:200]
        except Exception:  # noqa: BLE001
            pass
        raise ProviderError(redact(f"HTTP {code} {detail}".strip()), kind=kind) from None
    except (URLError, TimeoutError, OSError) as error:
        raise ProviderError(redact(f"network: {error}"), kind="network") from None
    except ValueError as error:
        raise ProviderError(f"not JSON: {error}", kind="bad_response") from None


class Provider:
    """Base class.  Subclasses implement :meth:`fetch`."""

    name = "base"
    #: Requests one call of :meth:`fetch` costs, per probe or in total.
    per_probe_requests = True

    def __init__(self, key: str | None, *, timeout_s: float = 10.0):
        self.key = (key or "").strip() or None
        self.timeout_s = float(timeout_s)

    @property
    def configured(self) -> bool:
        return self.key is not None

    def requests_for(self, probes: list[Probe]) -> int:
        return len(probes) if self.per_probe_requests else 1

    def fetch(self, probes: list[Probe]) -> dict[str, SegmentReading]:
        """Readings for whichever probes it could answer.

        Raises :class:`ProviderError` when it cannot answer at all.  A probe
        it cannot answer is simply missing from the result.
        """
        raise NotImplementedError


# ---------------------------------------------------------------------------
# TomTom
# ---------------------------------------------------------------------------


class TomTomProvider(Provider):
    """TomTom Traffic Flow Segment Data (``flowSegmentData``)."""

    name = "tomtom"
    URL = "https://api.tomtom.com/traffic/services/4/flowSegmentData/absolute/10/json"

    def fetch(self, probes: list[Probe]) -> dict[str, SegmentReading]:
        if not self.configured:
            raise ProviderError("no TomTom key configured", kind="no_key")
        out: dict[str, SegmentReading] = {}
        failures: list[ProviderError] = []
        for probe in probes:
            query = urlencode(
                {"point": f"{probe.latitude:.6f},{probe.longitude:.6f}", "unit": "KMPH", "key": self.key}
            )
            try:
                payload = http_json(f"{self.URL}?{query}", self.timeout_s)
            except ProviderError as error:
                if error.kind in ("auth", "quota", "no_key"):
                    raise  # every other probe would fail the same way
                failures.append(error)
                if not out and len(failures) >= 2 and all(f.kind == "network" for f in failures):
                    raise  # the network is down: do not wait out every probe
                continue
            reading = self.parse(probe, payload)
            if reading is not None:
                out[probe.probe_id] = reading
        if not out and failures:
            raise failures[0]
        return out

    def parse(self, probe: Probe, payload: dict[str, Any]) -> SegmentReading | None:
        data = (payload or {}).get("flowSegmentData") or {}
        if "currentSpeed" not in data:
            return None
        shape = [
            (float(p["latitude"]), float(p["longitude"]))
            for p in ((data.get("coordinates") or {}).get("coordinate") or [])
        ]
        ok, distance = direction_matches(probe, shape)
        return SegmentReading(
            probe_id=probe.probe_id,
            provider=self.name,
            current_speed_kmh=float(data.get("currentSpeed", 0.0)),
            free_flow_speed_kmh=float(data.get("freeFlowSpeed", 0.0)),
            confidence=float(data.get("confidence", 1.0)),
            closure=bool(data.get("roadClosure", False)),
            direction_ok=ok,
            distance_m=distance,
            note=f"FRC {data.get('frc', '?')}",
        )


# ---------------------------------------------------------------------------
# HERE
# ---------------------------------------------------------------------------


class HereProvider(Provider):
    """HERE Traffic API v7 ``flow``: one request for the whole corridor."""

    name = "here"
    per_probe_requests = False
    URL = "https://data.traffic.hereapi.com/v7/flow"
    #: How near (m) a HERE segment must pass to a probe to describe it.
    MATCH_RADIUS_M = 35.0

    def fetch(self, probes: list[Probe]) -> dict[str, SegmentReading]:
        if not self.configured:
            raise ProviderError("no HERE key configured", kind="no_key")
        if not probes:
            return {}
        pad = 0.002
        west = min(p.longitude for p in probes) - pad
        east = max(p.longitude for p in probes) + pad
        south = min(p.latitude for p in probes) - pad
        north = max(p.latitude for p in probes) + pad
        query = urlencode(
            {
                "in": f"bbox:{west:.5f},{south:.5f},{east:.5f},{north:.5f}",
                "locationReferencing": "shape",
                "apiKey": self.key,
            }
        )
        payload = http_json(f"{self.URL}?{query}", self.timeout_s)
        return self.parse(probes, payload)

    def parse(self, probes: list[Probe], payload: dict[str, Any]) -> dict[str, SegmentReading]:
        segments = []
        for result in (payload or {}).get("results") or []:
            flow = result.get("currentFlow") or {}
            if "speed" not in flow:
                continue
            for link in ((result.get("location") or {}).get("shape") or {}).get("links") or []:
                shape = [(float(p["lat"]), float(p["lng"])) for p in link.get("points") or []]
                if len(shape) >= 2:
                    segments.append((shape, flow))
        out: dict[str, SegmentReading] = {}
        for probe in probes:
            best = None
            for shape, flow in segments:
                ok, distance = direction_matches(probe, shape)
                if distance is None or distance > self.MATCH_RADIUS_M:
                    continue
                # Prefer the right direction, then the nearest.
                rank = (0 if ok else 1, distance)
                if best is None or rank < best[0]:
                    best = (rank, ok, distance, flow)
            if best is None:
                continue
            _, ok, distance, flow = best
            speed = float(flow.get("speedUncapped", flow.get("speed", 0.0))) * 3.6
            free = float(flow.get("freeFlow", 0.0)) * 3.6
            out[probe.probe_id] = SegmentReading(
                probe_id=probe.probe_id,
                provider=self.name,
                current_speed_kmh=speed,
                free_flow_speed_kmh=free,
                confidence=float(flow.get("confidence", 0.8)),
                closure=str(flow.get("traversability", "open")).lower() == "closed",
                jam_factor=float(flow["jamFactor"]) if "jamFactor" in flow else None,
                direction_ok=ok,
                distance_m=distance,
            )
        return out


# ---------------------------------------------------------------------------
# Mapbox
# ---------------------------------------------------------------------------


class MapboxProvider(Provider):
    """Mapbox Directions, ``driving-traffic`` profile, along each probe's road.

    A short route is requested *in the probe's direction of travel* (from
    60 m before to 60 m after it), so direction is right by construction.
    Mapbox gives the live speed and a 0-100 congestion level but no
    free-flow speed, so free flow is inferred from the two, and confidence
    is set lower than the other providers'.
    """

    name = "mapbox"
    URL = "https://api.mapbox.com/directions/v5/mapbox/driving-traffic/"
    SPAN_M = 60.0

    def fetch(self, probes: list[Probe]) -> dict[str, SegmentReading]:
        if not self.configured:
            raise ProviderError("no Mapbox token configured", kind="no_key")
        out: dict[str, SegmentReading] = {}
        failures: list[ProviderError] = []
        for probe in probes:
            start = _offset(probe, -self.SPAN_M)
            end = _offset(probe, self.SPAN_M)
            coords = f"{start[1]:.6f},{start[0]:.6f};{end[1]:.6f},{end[0]:.6f}"
            query = urlencode(
                {
                    "annotations": "speed,congestion_numeric,distance",
                    "overview": "false",
                    "access_token": self.key,
                }
            )
            try:
                payload = http_json(f"{self.URL}{coords}?{query}", self.timeout_s)
            except ProviderError as error:
                if error.kind in ("auth", "quota", "no_key"):
                    raise
                failures.append(error)
                if not out and len(failures) >= 2 and all(f.kind == "network" for f in failures):
                    raise
                continue
            reading = self.parse(probe, payload)
            if reading is not None:
                out[probe.probe_id] = reading
        if not out and failures:
            raise failures[0]
        return out

    def parse(self, probe: Probe, payload: dict[str, Any]) -> SegmentReading | None:
        routes = (payload or {}).get("routes") or []
        if not routes:
            return None
        legs = routes[0].get("legs") or []
        if not legs:
            return None
        annotation = legs[0].get("annotation") or {}
        speeds = annotation.get("speed") or []
        distances = annotation.get("distance") or [1.0] * len(speeds)
        congestion = [c for c in (annotation.get("congestion_numeric") or []) if c is not None]
        if not speeds:
            return None
        total = sum(distances[: len(speeds)]) or 1.0
        speed = sum(s * d for s, d in zip(speeds, distances)) / total * 3.6
        level = sum(congestion) / len(congestion) if congestion else 0.0
        ratio = max(0.05, 1.0 - level / 100.0)
        free = max(speed, speed / ratio) if ratio > 0 else speed
        # A route that is much longer than the span left the road.
        route_distance = float(routes[0].get("distance", 0.0))
        detoured = route_distance > 4 * self.SPAN_M
        return SegmentReading(
            probe_id=probe.probe_id,
            provider=self.name,
            current_speed_kmh=speed,
            free_flow_speed_kmh=free,
            confidence=0.4 if detoured else 0.7,
            direction_ok=not detoured,
            note="free flow inferred from congestion level",
        )


def _offset(probe: Probe, metres: float) -> tuple[float, float]:
    bearing = math.radians(probe.bearing_deg)
    dlat = metres * math.cos(bearing) / 110574.0
    dlon = metres * math.sin(bearing) / (111320.0 * math.cos(math.radians(probe.latitude)))
    return probe.latitude + dlat, probe.longitude + dlon


# ---------------------------------------------------------------------------
# Synthetic (explicit test/demo use only)
# ---------------------------------------------------------------------------


class SyntheticProvider(Provider):
    """Made-up readings with a time-of-day shape, for demos and tests.

    Never part of the automatic fallback chain: it has to be listed in
    ``live_traffic.providers`` by name, and every reading says SYNTHETIC.
    """

    name = "synthetic"
    per_probe_requests = False

    def __init__(self, key: str | None = None, *, timeout_s: float = 0.0, seed: int = 0,
                 incident_probe: str | None = None):
        super().__init__("synthetic", timeout_s=timeout_s)
        import random

        self.rng = random.Random(seed)
        self.incident_probe = incident_probe

    def fetch(self, probes: list[Probe]) -> dict[str, SegmentReading]:
        from datetime import datetime

        from controller.observation import IST

        now = datetime.now(IST)
        hour = now.hour + now.minute / 60
        peak = max(0.0, 1 - min(abs(hour - 9.5), abs(hour - 18.5)) / 3)
        out = {}
        for probe in probes:
            ratio = max(0.2, min(1.0, 0.95 - 0.35 * peak + self.rng.gauss(0, 0.05)))
            if probe.probe_id == self.incident_probe:
                ratio = 0.15
            free = probe.speed_limit_kmh * 1.1
            out[probe.probe_id] = SegmentReading(
                probe_id=probe.probe_id,
                provider=self.name,
                current_speed_kmh=free * ratio,
                free_flow_speed_kmh=free,
                confidence=0.9,
                direction_ok=True,
                distance_m=0.0,
                note="SYNTHETIC: not a live reading",
            )
        return out


PROVIDERS = {
    "tomtom": TomTomProvider,
    "here": HereProvider,
    "mapbox": MapboxProvider,
    "synthetic": SyntheticProvider,
}


def build_providers(names: Iterable[str], keys: dict[str, str | None], timeout_s: float) -> list[Provider]:
    out: list[Provider] = []
    for name in names:
        cls = PROVIDERS.get(str(name).lower())
        if cls is None:
            LOGGER.warning("Unknown traffic provider %r; skipped", name)
            continue
        if cls is SyntheticProvider:
            out.append(SyntheticProvider())
        else:
            out.append(cls(keys.get(cls.name), timeout_s=timeout_s))
    return out


__all__ = [
    "PROVIDERS",
    "HereProvider",
    "MapboxProvider",
    "Provider",
    "ProviderError",
    "SegmentReading",
    "SyntheticProvider",
    "TomTomProvider",
    "build_providers",
    "http_json",
    "metres_between",
    "redact",
]
