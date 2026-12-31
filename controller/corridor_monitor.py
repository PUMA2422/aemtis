"""Corridor-level indicators the report asks for (sections 3.6, 5.8).

``SpillbackMonitor``
    Counts inter-junction spillback: the queue on a link between two
    junctions reaching back to the junction upstream, so that junction's
    green into the link is wasted (vehicles cannot leave its box).  An event
    starts when the rearmost queued vehicle is within ``onset_m`` of the
    link's start and ends when the gap reopens past ``clear_m``.

``ConceptChangeMonitor``
    The report's Concept-Change Indicator: per junction, moving averages of
    the vehicle-class mix and of the observations' provenance (simulated,
    camera, external API, manual) over a short and a long window.  When the
    short-window distribution drifts from the long-window one by more than a
    threshold (total variation distance) for long enough, the indicator is
    raised; it clears when the two agree again.  Weather changing the mix,
    a camera taking over an approach, or a surge of buses all show up here.
    It flags; it does not retrain anything (the report leaves online
    retraining to future work).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable


# ---------------------------------------------------------------------------
# Spillback
# ---------------------------------------------------------------------------


@dataclass
class LinkSpill:
    upstream: str
    downstream: str
    approach: str
    active: bool = False
    since: float = 0.0
    events: int = 0
    seconds: float = 0.0
    longest_s: float = 0.0

    @property
    def name(self) -> str:
        return f"{self.upstream}->{self.downstream}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "link": self.name,
            "approach": f"{self.downstream} {self.approach}",
            "events": self.events,
            "seconds": round(self.seconds, 1),
            "longest_s": round(self.longest_s, 1),
            "active": self.active,
        }


class SpillbackMonitor:
    def __init__(self, links: Iterable[tuple[str, str, str]], *, onset_m: float = 7.5, clear_m: float = 25.0):
        """``links``: (upstream junction, downstream junction, downstream approach)."""
        self.links = [LinkSpill(u, d, a) for u, d, a in links]
        self.onset_m = onset_m
        self.clear_m = clear_m
        self._last: float | None = None

    @classmethod
    def for_settings(cls, settings: Any, **kwargs: Any) -> "SpillbackMonitor":
        links = []
        for junction in settings.junctions:
            for neighbour_id, detail in junction.neighbours.items():
                approach = str(getattr(detail, "via_approach", "") or "").upper()
                if approach:
                    links.append((neighbour_id, junction.id, approach))
        return cls(links, **kwargs)

    def update(self, sim_time: float, observations: dict[str, Any]) -> list[dict[str, Any]]:
        dt = 0.0 if self._last is None else max(0.0, sim_time - self._last)
        self._last = sim_time
        events: list[dict[str, Any]] = []
        for link in self.links:
            observation = observations.get(link.downstream)
            if observation is None:
                continue
            reading = observation.approach(link.approach)
            gap = getattr(reading, "upstream_gap_m", None)
            if link.active:
                link.seconds += dt
                link.longest_s = max(link.longest_s, sim_time - link.since)
                if gap is None or gap > self.clear_m:
                    link.active = False
                    events.append({"event": "SPILLBACK_CLEARED", "link": link.name,
                                   "duration_s": round(sim_time - link.since, 1)})
            elif gap is not None and gap <= self.onset_m:
                link.active = True
                link.since = sim_time
                link.events += 1
                events.append({
                    "event": "SPILLBACK", "link": link.name,
                    "approach": f"{link.downstream} {link.approach}",
                    "queue": int(reading.queued_count),
                })
        return events

    @property
    def total_events(self) -> int:
        return sum(link.events for link in self.links)

    def summary(self) -> dict[str, Any]:
        return {
            "events": self.total_events,
            "seconds": round(sum(link.seconds for link in self.links), 1),
            "definition": (
                f"queue on a link between two junctions reaching within {self.onset_m:.1f} m "
                f"of the upstream junction (cleared past {self.clear_m:.0f} m)"
            ),
            "links": [link.to_dict() for link in self.links],
        }

    def active_links(self) -> list[str]:
        return [link.name for link in self.links if link.active]


# ---------------------------------------------------------------------------
# Concept change
# ---------------------------------------------------------------------------


def total_variation(p: dict[str, float], q: dict[str, float]) -> float:
    keys = set(p) | set(q)
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in keys)


def _normalise(counts: dict[str, float]) -> dict[str, float]:
    total = sum(counts.values())
    return {k: v / total for k, v in counts.items()} if total > 0 else {}


@dataclass
class _Ewma:
    tau_s: float
    value: dict[str, float] = field(default_factory=dict)
    weight: float = 0.0

    def update(self, sample: dict[str, float], dt: float) -> None:
        if not sample:
            return
        self.weight += dt
        # Until a full time constant has passed this is the plain running
        # mean, so the average is not biased towards the first samples.
        a = max(1.0 - math.exp(-dt / self.tau_s), dt / self.weight) if self.value else 1.0
        keys = set(self.value) | set(sample)
        self.value = {k: (1 - a) * self.value.get(k, 0.0) + a * sample.get(k, 0.0) for k in keys}


@dataclass
class JunctionDrift:
    junction_id: str
    fast_mix: _Ewma
    slow_mix: _Ewma
    fast_source: _Ewma
    slow_source: _Ewma
    raised: bool = False
    above_s: float = 0.0
    below_s: float = 0.0
    mix_distance: float = 0.0
    source_distance: float = 0.0
    raised_count: int = 0
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "junction_id": self.junction_id,
            "raised": self.raised,
            "mix_distance": round(self.mix_distance, 3),
            "source_distance": round(self.source_distance, 3),
            "raised_count": self.raised_count,
            "reason": self.reason,
            "mix_now": {k: round(v, 3) for k, v in sorted(self.fast_mix.value.items())},
            "mix_usual": {k: round(v, 3) for k, v in sorted(self.slow_mix.value.items())},
        }


class ConceptChangeMonitor:
    def __init__(
        self,
        junction_ids: Iterable[str],
        *,
        fast_tau_s: float = 120.0,
        slow_tau_s: float = 1800.0,
        mix_threshold: float = 0.12,
        source_threshold: float = 0.3,
        hold_s: float = 30.0,
        clear_s: float = 60.0,
        warmup_s: float = 600.0,
        min_vehicles: int = 15,
    ):
        self.min_vehicles = min_vehicles
        self.mix_threshold = mix_threshold
        self.source_threshold = source_threshold
        self.hold_s = hold_s
        self.clear_s = clear_s
        self.warmup_s = warmup_s
        self.junctions = {
            j: JunctionDrift(j, _Ewma(fast_tau_s), _Ewma(slow_tau_s), _Ewma(fast_tau_s), _Ewma(slow_tau_s))
            for j in junction_ids
        }
        self._last: float | None = None
        self.events: list[dict[str, Any]] = []

    @classmethod
    def from_settings(cls, junction_ids: Iterable[str], config: dict[str, Any] | None) -> "ConceptChangeMonitor":
        config = dict(config or {})
        keys = ("fast_tau_s", "slow_tau_s", "mix_threshold", "source_threshold", "hold_s", "clear_s", "warmup_s",
                "min_vehicles")
        values = {k: float(config[k]) for k in keys if k in config}
        if "min_vehicles" in values:
            values["min_vehicles"] = int(values["min_vehicles"])
        return cls(junction_ids, **values)

    def update(self, sim_time: float, observations: dict[str, Any]) -> list[dict[str, Any]]:
        dt = 1.0 if self._last is None else max(0.0, sim_time - self._last)
        self._last = sim_time
        out: list[dict[str, Any]] = []
        if dt <= 0:
            return out
        for junction_id, observation in observations.items():
            drift = self.junctions.get(junction_id)
            if drift is None:
                continue
            mix: dict[str, float] = {}
            sources: dict[str, float] = {}
            for reading in observation.approaches.values():
                for vehicle_class, count in (getattr(reading, "class_counts", {}) or {}).items():
                    key = "emergency" if vehicle_class.startswith("emergency") else vehicle_class
                    mix[key] = mix.get(key, 0.0) + count
                source = getattr(reading, "source", None)
                label = getattr(source, "value", str(source))
                sources[label] = sources.get(label, 0.0) + 1.0
            # A mix read off a handful of vehicles is noise, not a shift.
            mix_p = _normalise(mix) if sum(mix.values()) >= self.min_vehicles else {}
            source_p = _normalise(sources)
            drift.fast_mix.update(mix_p, dt)
            drift.slow_mix.update(mix_p, dt)
            drift.fast_source.update(source_p, dt)
            drift.slow_source.update(source_p, dt)
            if drift.slow_source.weight < self.warmup_s:
                continue
            drift.mix_distance = total_variation(drift.fast_mix.value, drift.slow_mix.value)
            drift.source_distance = total_variation(drift.fast_source.value, drift.slow_source.value)
            over = drift.mix_distance >= self.mix_threshold or drift.source_distance >= self.source_threshold
            calm = (
                drift.mix_distance < 0.6 * self.mix_threshold
                and drift.source_distance < 0.6 * self.source_threshold
            )
            drift.above_s = drift.above_s + dt if over else 0.0
            drift.below_s = drift.below_s + dt if calm else 0.0
            if not drift.raised and drift.above_s >= self.hold_s:
                drift.raised = True
                drift.raised_count += 1
                drift.reason = self._reason(drift)
                event = {"event": "CONCEPT_CHANGE_RAISED", "junction_id": junction_id,
                         "sim_time": round(sim_time, 1), "reason": drift.reason,
                         "mix_distance": round(drift.mix_distance, 3),
                         "source_distance": round(drift.source_distance, 3)}
                out.append(event)
            elif drift.raised and drift.below_s >= self.clear_s:
                drift.raised = False
                event = {"event": "CONCEPT_CHANGE_CLEARED", "junction_id": junction_id,
                         "sim_time": round(sim_time, 1),
                         "reason": "class mix and data sources back to their usual distribution"}
                drift.reason = ""
                out.append(event)
        self.events.extend(out)
        return out

    def _reason(self, drift: JunctionDrift) -> str:
        parts = []
        if drift.mix_distance >= self.mix_threshold:
            fast, slow = drift.fast_mix.value, drift.slow_mix.value
            keys = sorted(set(fast) | set(slow), key=lambda k: -abs(fast.get(k, 0) - slow.get(k, 0)))[:2]
            changes = ", ".join(f"{k} {slow.get(k, 0):.0%} -> {fast.get(k, 0):.0%}" for k in keys)
            parts.append(
                f"vehicle mix shifted (distance {drift.mix_distance:.2f} >= {self.mix_threshold:.2f}: {changes})"
            )
        if drift.source_distance >= self.source_threshold:
            fast, slow = drift.fast_source.value, drift.slow_source.value
            now = max(fast, key=fast.get) if fast else "?"
            usual = max(slow, key=slow.get) if slow else "?"
            parts.append(f"data provenance changed ({usual} -> {now}, distance {drift.source_distance:.2f})")
        return "; ".join(parts)

    def status(self) -> dict[str, Any]:
        return {j: d.to_dict() for j, d in self.junctions.items()}

    def summary(self) -> dict[str, Any]:
        return {
            "raised": sum(d.raised_count for d in self.junctions.values()),
            "events": list(self.events),
            "junctions": self.status(),
            "thresholds": {"mix": self.mix_threshold, "source": self.source_threshold},
        }
