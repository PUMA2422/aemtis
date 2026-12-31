"""The live-traffic feed: providers on a timer, with fallbacks at every level.

For each snapshot:

1. Providers are tried in the configured order.  ``combine: first`` asks
   each provider only for the probes still missing, so a second provider
   fills the gaps of the first.  ``combine: fuse`` asks every available
   provider for every probe and averages them, weighted by confidence.
2. A provider is skipped -- and says why -- when it has no key, when this
   snapshot would exceed its daily quota, or when it fails (network,
   authentication, rate limit, bad response).
3. A probe no provider answered keeps its last good reading for up to
   ``cache_max_age_s``, with confidence fading as it ages.
4. Anything still missing is left to the estimator, which falls back to
   recent history and then the time-of-day prior.

The feed never blocks the control loop: it runs on its own thread and the
loop reads the latest snapshot.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from live.history import TrafficHistory
from live.probes import Probe, shift_left
from live.providers import USABLE_CONFIDENCE, Provider, ProviderError, SegmentReading, build_providers

LOGGER = logging.getLogger(__name__)

#: Sideways shifts (metres to the left of travel) tried, in order, when a
#: provider's answer for a probe runs the wrong way.
OFFSET_LADDER = (8.0, 16.0, 24.0)

KEY_ENVIRONMENT = {
    "tomtom": ("AEMTIS_TOMTOM_KEY", "TOMTOM_API_KEY"),
    "here": ("AEMTIS_HERE_KEY", "HERE_API_KEY"),
    "mapbox": ("AEMTIS_MAPBOX_TOKEN", "MAPBOX_ACCESS_TOKEN"),
}


def load_keys(config_dir: Path) -> dict[str, str | None]:
    """API keys from the environment, then ``config/secrets.yaml``."""
    keys: dict[str, str | None] = {}
    file_keys: dict[str, Any] = {}
    path = Path(config_dir) / "secrets.yaml"
    if path.exists():
        try:
            import yaml

            file_keys = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("traffic_keys") or {}
        except Exception as error:  # noqa: BLE001 - a broken secrets file is reported, not fatal
            LOGGER.warning("Could not read %s: %s", path.name, error)
    for provider, names in KEY_ENVIRONMENT.items():
        value = next((os.environ[n] for n in names if os.environ.get(n)), None)
        keys[provider] = (value or str(file_keys.get(provider) or "")).strip() or None
    return keys


@dataclass
class ProviderStatus:
    name: str
    state: str = "idle"  # ok | no_key | quota_saved | auth | quota | network | bad_response | error | idle
    detail: str = ""
    answered: int = 0
    requests_today: int = 0
    daily_limit: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "state": self.state,
            "detail": self.detail,
            "answered": self.answered,
            "requests_today": self.requests_today,
            "daily_limit": self.daily_limit,
        }


@dataclass
class LiveSnapshot:
    taken_at: float
    readings: dict[str, SegmentReading]
    #: probe -> "live:<provider>" | "fused:<a>+<b>" | "cache" | "missing"
    origin: dict[str, str]
    providers: list[ProviderStatus]
    version: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def live_count(self) -> int:
        return sum(1 for value in self.origin.values() if value.startswith(("live", "fused")))

    def to_dict(self) -> dict[str, Any]:
        return {
            "taken_at": self.taken_at,
            "origin": dict(self.origin),
            "providers": [p.to_dict() for p in self.providers],
            "readings": {k: v.to_dict() for k, v in self.readings.items()},
            "live_count": self.live_count,
            "notes": list(self.notes),
        }


class LiveTrafficFeed:
    def __init__(
        self,
        probes: list[Probe],
        providers: list[Provider],
        history: TrafficHistory,
        *,
        interval_s: float = 600.0,
        combine: str = "first",
        cache_max_age_s: float = 1800.0,
        daily_limits: dict[str, int] | None = None,
    ):
        self.probes = list(probes)
        self.providers = list(providers)
        self.history = history
        self.interval_s = max(60.0, float(interval_s))
        self.combine = combine if combine in ("first", "fuse") else "first"
        self.cache_max_age_s = float(cache_max_age_s)
        self.daily_limits = {k: int(v) for k, v in (daily_limits or {}).items()}
        self._last_good: dict[str, SegmentReading] = {}
        self._snapshot: LiveSnapshot | None = None
        self._version = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None
        self.next_at: float | None = None

    @classmethod
    def from_settings(cls, settings, probes: list[Probe], history: TrafficHistory) -> "LiveTrafficFeed":
        config = dict(settings.application.get("live_traffic") or {})
        keys = load_keys(settings.root / "config")
        providers = build_providers(
            config.get("providers") or ["tomtom", "here", "mapbox"],
            keys,
            float(config.get("timeout_s", 10)),
        )
        return cls(
            probes,
            providers,
            history,
            interval_s=float(config.get("interval_s", 600)),
            combine=str(config.get("combine", "first")),
            cache_max_age_s=float(config.get("cache_max_age_s", 1800)),
            daily_limits=dict(config.get("daily_limits") or {}),
        )

    # -- lifecycle -------------------------------------------------------

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="aemtis-live-traffic", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    def refresh_now(self) -> None:
        self._forced = True
        self._wake.set()

    def _run(self) -> None:
        while not self._stop.is_set():
            latest = self.latest()
            due = latest is None or time.time() - latest.taken_at >= self.interval_s - 1
            if due or getattr(self, "_forced", False):
                self._forced = False
                try:
                    self.fetch_once()
                except Exception as error:  # noqa: BLE001 - the feed must keep going
                    LOGGER.warning("Live traffic snapshot failed: %s", error)
                latest = self.latest()
            wait = self.interval_s - (time.time() - latest.taken_at) if latest else self.interval_s
            self.next_at = time.time() + max(1.0, wait)
            self._wake.wait(max(1.0, wait))
            self._wake.clear()

    # -- reads -------------------------------------------------------------

    def latest(self) -> LiveSnapshot | None:
        with self._lock:
            return self._snapshot

    @property
    def version(self) -> int:
        with self._lock:
            return self._version

    # -- carriageway calibration ---------------------------------------------

    @staticmethod
    def _placed(provider: Provider, probe: Probe, learnt: dict[str, tuple[float, str]]) -> Probe:
        offset, _state = learnt.get(probe.probe_id, (0.0, "unknown"))
        return shift_left(probe, offset)

    def _calibrate(self, provider: Provider, wanted: list[Probe], got: dict[str, SegmentReading],
                   learnt: dict[str, tuple[float, str]]) -> int:
        """Retry wrong-way answers a little to the left; remember what works.

        On a divided road the probe's own carriageway is to its left (India
        drives on the left).  Each probe is calibrated once per provider; a
        probe where no shift helps (a two-way street served by one segment)
        is marked and left alone.  Returns the extra requests made.
        """
        extra = 0
        for probe in wanted:
            reading = got.get(probe.probe_id)
            offset, state = learnt.get(probe.probe_id, (0.0, "unknown"))
            if reading is None or state == "none":
                continue
            if reading.direction_ok is not False:
                if reading.direction_ok is True and state != "ok":
                    self.history.set_offset(provider.name, probe.probe_id, offset, "ok")
                continue
            # Wrong way: never calibrated, or the learnt shift stopped working.
            fixed = None
            for candidate in OFFSET_LADDER:
                if candidate == offset:
                    continue
                extra += 1
                try:
                    trial = provider.fetch([shift_left(probe, candidate)]).get(probe.probe_id)
                except ProviderError:
                    break
                if trial is not None and trial.direction_ok:
                    fixed = (candidate, trial)
                    break
            if fixed is not None:
                self.history.set_offset(provider.name, probe.probe_id, fixed[0], "ok")
                got[probe.probe_id] = fixed[1]
                LOGGER.info("Probe %s: %s answers on its own carriageway %.0f m left",
                            probe.probe_id, provider.name, fixed[0])
            else:
                self.history.set_offset(provider.name, probe.probe_id, 0.0, "none")
        return extra

    # -- one snapshot ------------------------------------------------------

    def fetch_once(self) -> LiveSnapshot:
        now = time.time()
        statuses: list[ProviderStatus] = []
        collected: dict[str, list[SegmentReading]] = {}
        missing = {probe.probe_id for probe in self.probes}

        for provider in self.providers:
            status = ProviderStatus(
                name=provider.name,
                daily_limit=self.daily_limits.get(provider.name),
                requests_today=self.history.usage_today(provider.name),
            )
            statuses.append(status)
            wanted = [p for p in self.probes if self.combine == "fuse" or p.probe_id in missing]
            if not wanted:
                status.state, status.detail = "idle", "nothing left to ask"
                continue
            if not provider.configured:
                status.state, status.detail = "no_key", "no key configured"
                continue
            cost = provider.requests_for(wanted)
            if status.daily_limit is not None and status.requests_today + cost > status.daily_limit:
                status.state = "quota_saved"
                status.detail = f"{status.requests_today}/{status.daily_limit} requests used today"
                continue
            learnt = self.history.offsets(provider.name)
            try:
                got = provider.fetch([self._placed(provider, p, learnt) for p in wanted])
                if provider.per_probe_requests:
                    extra = self._calibrate(provider, wanted, got, learnt)
                    cost += extra
            except ProviderError as error:
                status.state, status.detail = error.kind, str(error)
                if error.kind not in ("no_key",):
                    self.history.add_usage(provider.name, cost)
                    status.requests_today += cost
                LOGGER.info("Traffic provider %s: %s", provider.name, error)
                continue
            self.history.add_usage(provider.name, cost)
            status.requests_today += cost
            status.state, status.answered = "ok", len(got)
            status.detail = f"answered {len(got)} of {len(wanted)} probes"
            for probe_id, reading in got.items():
                collected.setdefault(probe_id, []).append(reading)
                if reading.effective_confidence >= USABLE_CONFIDENCE:
                    missing.discard(probe_id)  # else let the next provider try

        readings: dict[str, SegmentReading] = {}
        origin: dict[str, str] = {}
        for probe in self.probes:
            items = collected.get(probe.probe_id) or []
            if len(items) > 1 and self.combine != "fuse":
                # A later provider was asked only because an earlier answer was
                # untrustworthy: keep the most trustworthy one.
                items = [max(items, key=lambda r: r.effective_confidence)]
            if items:
                reading = items[0] if len(items) == 1 else _fuse(items)
                readings[probe.probe_id] = reading
                origin[probe.probe_id] = (
                    f"live:{reading.provider}" if len(items) == 1
                    else "fused:" + "+".join(i.provider for i in items)
                )
                self._last_good[probe.probe_id] = reading
                continue
            cached = self._last_good.get(probe.probe_id)
            age = now - cached.fetched_at if cached else None
            if cached is not None and age is not None and age <= self.cache_max_age_s:
                fade = max(0.1, 1.0 - age / self.cache_max_age_s)
                readings[probe.probe_id] = replace(
                    cached, confidence=cached.confidence * fade, note=f"cached {age / 60:.0f} min"
                )
                origin[probe.probe_id] = "cache"
            else:
                origin[probe.probe_id] = "missing"

        self.history.record_readings(
            r for pid, r in readings.items() if origin[pid].startswith(("live", "fused"))
        )
        with self._lock:
            self._version += 1
            snapshot = LiveSnapshot(now, readings, origin, statuses, version=self._version)
            self._snapshot = snapshot
        return snapshot


def _fuse(items: list[SegmentReading]) -> SegmentReading:
    """Confidence-weighted average of several providers' readings."""
    weights = [max(0.01, r.effective_confidence) for r in items]
    total = sum(weights)
    ratio = sum(r.ratio * w for r, w in zip(items, weights)) / total
    free = sum(r.free_flow_speed_kmh * w for r, w in zip(items, weights)) / total
    return SegmentReading(
        probe_id=items[0].probe_id,
        provider="+".join(r.provider for r in items),
        current_speed_kmh=free * ratio,
        free_flow_speed_kmh=free,
        confidence=min(1.0, max(r.effective_confidence for r in items) + 0.1),
        closure=any(r.closure and r.effective_confidence >= 0.5 for r in items),
        jam_factor=next((r.jam_factor for r in items if r.jam_factor is not None), None),
        direction_ok=True if any(r.direction_ok for r in items) else None,
        note="fused",
    )
