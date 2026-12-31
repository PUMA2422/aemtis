"""Randomised traffic anomalies for a live-feeling run.

The scripted scenarios (S1-S8) inject events at fixed times so they can be
compared run against run.  This module does the opposite: it produces the
irregular events a real corridor sees, at random, so the controller can be
watched dealing with situations nobody scripted.

What it can generate
--------------------
``accident``          every lane of one approach blocked for minutes
``breakdown``         the near-side lane of one approach blocked
``roadwork``          one lane blocked for a long period
``emergency_vehicle`` an ambulance or fire engine inserted on a route that
                      crosses one or more junctions
``demand_surge``      extra arrivals on one approach for a while (a school
                      letting out, an event crowd, a diverted route)

Timing is a Poisson process with mean gap ``mean_interval_s``.  Bad weather
raises the rate and tilts the mix towards accidents and breakdowns:
``weather_coupling`` x weather severity is added to both.  The generator is
seeded, so the same seed and the same weather produce the same anomalies.

Every anomaly is simulated and labelled as such; none of it is a report of
something that happened on the real road.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Iterable

DIRECTIONS = ("NORTH", "EAST", "SOUTH", "WEST")

#: kind -> defaults.  ``weight`` is the relative chance; ``weather`` is how
#: strongly bad weather multiplies that chance.
DEFAULT_TYPES: dict[str, dict[str, Any]] = {
    "accident": {"weight": 1.0, "weather": 2.0, "duration_s": (180, 480), "lanes": "all"},
    "breakdown": {"weight": 1.5, "weather": 1.0, "duration_s": (120, 360), "lanes": "one"},
    "roadwork": {"weight": 0.3, "weather": 0.0, "duration_s": (600, 1500), "lanes": "one"},
    "emergency_vehicle": {"weight": 1.0, "weather": 0.3, "classes": ("ambulance", "ambulance", "fire_engine")},
    "demand_surge": {"weight": 1.0, "weather": 0.0, "duration_s": (300, 900), "extra_veh_h": (350, 900)},
}

INCIDENT_KINDS = {"accident", "breakdown", "roadwork"}

NOTES = {
    "accident": "Simulated collision; the approach is closed until cleared.",
    "breakdown": "Simulated stalled vehicle in the near-side lane.",
    "roadwork": "Simulated lane closure for roadworks.",
}


@dataclass
class Anomaly:
    """One generated event."""

    anomaly_id: str
    kind: str
    start_s: float
    end_s: float | None
    junction_id: str | None = None
    approach: str | None = None
    detail: dict[str, Any] = field(default_factory=dict)
    weather_severity: float = 0.0

    def active(self, sim_time: float) -> bool:
        return self.start_s <= sim_time and (self.end_s is None or sim_time < self.end_s)

    def describe(self) -> str:
        where = f"{self.junction_id} {self.approach}" if self.junction_id else "corridor"
        if self.kind == "emergency_vehicle":
            route = " -> ".join(self.detail.get("via", ())) or where
            return f"{self.detail.get('vehicle_class', 'ambulance')} crossing {route}"
        if self.kind == "demand_surge":
            return (
                f"demand surge on {where}: +{self.detail.get('extra_veh_h', 0):.0f} veh/h "
                f"for {self._minutes()} min"
            )
        lanes = "all lanes" if self.detail.get("lanes") == "all" else "one lane"
        return f"{self.kind} on {where} ({lanes}) for {self._minutes()} min"

    def _minutes(self) -> int:
        if self.end_s is None:
            return 0
        return max(1, round((self.end_s - self.start_s) / 60.0))

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.anomaly_id,
            "kind": self.kind,
            "start_s": round(self.start_s, 1),
            "end_s": round(self.end_s, 1) if self.end_s is not None else None,
            "junction_id": self.junction_id,
            "approach": self.approach,
            "detail": dict(self.detail),
            "weather_severity": round(self.weather_severity, 3),
            "description": self.describe(),
            "source": "SIMULATED_ANOMALY",
        }


class AnomalyGenerator:
    """Decides, each simulated second, whether something goes wrong."""

    def __init__(
        self,
        junction_ids: Iterable[str],
        *,
        corridor_order: Iterable[str] | None = None,
        mean_interval_s: float = 240.0,
        start_after_s: float = 60.0,
        max_active: int = 2,
        weather_coupling: float = 2.0,
        weights: dict[str, float] | None = None,
        seed: int = 0,
        prefix: str = "A",
    ):
        self.prefix = prefix
        self.junction_ids = list(junction_ids)
        self.corridor_order = list(corridor_order or self.junction_ids)
        self.mean_interval_s = max(10.0, float(mean_interval_s))
        self.start_after_s = max(0.0, float(start_after_s))
        self.max_active = max(1, int(max_active))
        self.weather_coupling = max(0.0, float(weather_coupling))
        self.types = {kind: dict(spec) for kind, spec in DEFAULT_TYPES.items()}
        for kind, weight in (weights or {}).items():
            if kind in self.types:
                self.types[kind]["weight"] = max(0.0, float(weight))
        self.rng = random.Random(seed)
        self._counter = 0
        self._next_at: float | None = None
        self.generated: list[Anomaly] = []

    @classmethod
    def from_config(
        cls,
        config: dict[str, Any],
        junction_ids: Iterable[str],
        *,
        corridor_order: Iterable[str] | None = None,
        seed: int = 0,
    ) -> "AnomalyGenerator":
        return cls(
            junction_ids,
            corridor_order=corridor_order,
            mean_interval_s=float(config.get("mean_interval_s", 240)),
            start_after_s=float(config.get("start_after_s", 60)),
            max_active=int(config.get("max_active", 2)),
            weather_coupling=float(config.get("weather_coupling", 2.0)),
            weights=dict(config.get("weights") or {}),
            seed=int(config.get("seed", seed)),
        )

    # -- the process -------------------------------------------------------

    def rate_multiplier(self, severity: float) -> float:
        return 1.0 + self.weather_coupling * max(0.0, min(1.0, severity))

    def _schedule(self, now: float, severity: float) -> None:
        mean = self.mean_interval_s / self.rate_multiplier(severity)
        self._next_at = now + self.rng.expovariate(1.0 / mean)

    def poll(
        self,
        sim_time: float,
        *,
        severity: float = 0.0,
        active: Iterable[Anomaly] = (),
        busy_junctions: Iterable[str] = (),
    ) -> list[Anomaly]:
        """Anomalies that start now.  Call once per simulated step."""
        if sim_time < self.start_after_s:
            return []
        if self._next_at is None:
            self._schedule(sim_time, severity)
            return []
        if sim_time < self._next_at:
            return []

        self._schedule(sim_time, severity)
        live = [item for item in active if item.active(sim_time)]
        if len(live) >= self.max_active:
            return []

        anomaly = self._make(sim_time, severity, set(busy_junctions))
        if anomaly is None:
            return []
        self.generated.append(anomaly)
        return [anomaly]

    def force(
        self,
        kind: str,
        sim_time: float,
        *,
        severity: float = 0.0,
        junction_id: str | None = None,
        approach: str | None = None,
        busy_junctions: Iterable[str] = (),
    ) -> Anomaly | None:
        """Create a named anomaly now (the operator's "inject" button)."""
        anomaly = self._make(
            sim_time,
            severity,
            set(busy_junctions),
            kind=kind,
            junction_id=junction_id,
            approach=approach,
        )
        if anomaly is not None:
            self.generated.append(anomaly)
        return anomaly

    # -- building one -------------------------------------------------------

    def _pick_kind(self, severity: float, busy: set[str]) -> str | None:
        choices: list[tuple[str, float]] = []
        free = [junction for junction in self.junction_ids if junction not in busy]
        for kind, spec in self.types.items():
            weight = float(spec.get("weight", 0.0))
            weight *= 1.0 + float(spec.get("weather", 0.0)) * self.weather_coupling * severity
            if kind in INCIDENT_KINDS and not free:
                weight = 0.0
            if weight > 0:
                choices.append((kind, weight))
        if not choices:
            return None
        total = sum(weight for _, weight in choices)
        pick = self.rng.uniform(0, total)
        for kind, weight in choices:
            pick -= weight
            if pick <= 0:
                return kind
        return choices[-1][0]

    def _make(
        self,
        sim_time: float,
        severity: float,
        busy: set[str],
        *,
        kind: str | None = None,
        junction_id: str | None = None,
        approach: str | None = None,
    ) -> Anomaly | None:
        kind = kind or self._pick_kind(severity, busy)
        if kind is None or kind not in self.types:
            return None
        spec = self.types[kind]
        self._counter += 1
        anomaly_id = f"{self.prefix}{self._counter:03d}"

        if kind in INCIDENT_KINDS:
            candidates = [j for j in self.junction_ids if j not in busy] or self.junction_ids
            junction_id = junction_id or self.rng.choice(candidates)
            approach = approach or self.rng.choice(DIRECTIONS)
            low, high = spec["duration_s"]
            duration = self.rng.uniform(low, high)
            return Anomaly(
                anomaly_id=anomaly_id,
                kind=kind,
                start_s=sim_time,
                end_s=sim_time + duration,
                junction_id=junction_id,
                approach=approach,
                detail={"lanes": spec.get("lanes", "one"), "note": NOTES[kind]},
                weather_severity=severity,
            )

        if kind == "demand_surge":
            junction_id = junction_id or self.rng.choice(self.junction_ids)
            approach = approach or self.rng.choice(DIRECTIONS)
            low, high = spec["duration_s"]
            extra_low, extra_high = spec["extra_veh_h"]
            return Anomaly(
                anomaly_id=anomaly_id,
                kind=kind,
                start_s=sim_time,
                end_s=sim_time + self.rng.uniform(low, high),
                junction_id=junction_id,
                approach=approach,
                detail={"extra_veh_h": round(self.rng.uniform(extra_low, extra_high))},
                weather_severity=severity,
            )

        if kind == "emergency_vehicle":
            vehicle_class = self.rng.choice(tuple(spec.get("classes", ("ambulance",))))
            route = self._emergency_route(junction_id, approach)
            return Anomaly(
                anomaly_id=anomaly_id,
                kind=kind,
                start_s=sim_time,
                end_s=sim_time + 180.0,
                junction_id=route["entry_junction"],
                approach=route["entry_approach"],
                detail={
                    "vehicle_class": vehicle_class,
                    "via": route["via"],
                    "pattern": route["pattern"],
                    "vehicle_id": f"EMV_{anomaly_id}",
                },
                weather_severity=severity,
            )
        return None

    def _emergency_route(
        self, junction_id: str | None, approach: str | None
    ) -> dict[str, Any]:
        """Either the whole corridor, or straight across one junction."""
        order = self.corridor_order
        if junction_id is None and len(order) >= 2 and self.rng.random() < 0.6:
            if self.rng.random() < 0.5:
                return {
                    "pattern": "corridor_southbound",
                    "via": list(order),
                    "entry_junction": order[0],
                    "entry_approach": "NORTH",
                }
            return {
                "pattern": "corridor_northbound",
                "via": list(reversed(order)),
                "entry_junction": order[-1],
                "entry_approach": "SOUTH",
            }
        junction_id = junction_id or self.rng.choice(self.junction_ids)
        approach = approach or self.rng.choice(("EAST", "WEST"))
        return {
            "pattern": "crossing",
            "via": [junction_id],
            "entry_junction": junction_id,
            "entry_approach": approach,
        }


def poisson_arrivals(rng: random.Random, rate_veh_h: float, step_s: float) -> int:
    """How many vehicles arrive in one step at a given hourly rate."""
    expected = max(0.0, rate_veh_h) * step_s / 3600.0
    if expected <= 0:
        return 0
    # Knuth: fine for the small expectations used here.
    limit = math.exp(-expected)
    count, product = 0, rng.random()
    while product > limit and count < 20:
        count += 1
        product *= rng.random()
    return count
