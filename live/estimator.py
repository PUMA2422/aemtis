"""From live readings to a traffic *state* the simulation can run on.

Inputs: the latest snapshot (speed ratio per probe), the last few hours of
history at each probe, the current weather, the scenario's base demand and
vehicle mix, and the time of day in Nagpur.

Output, a :class:`TrafficState`:

* **arrival rate** on every entry road (vehicles/hour), with a short-term
  trend, how strongly arrivals bunch into platoons, and the drivers'
  desired-speed distribution;
* **density** on every road, to warm-start a run so it begins looking like
  the corridor does now;
* the **vehicle mix** for this hour and this weather;
* **congestion**, classified as ordinary (more demand: the controller clears
  it with green time) or as a likely **incident** (accident, breakdown,
  closure), which becomes an obstruction in the simulation that the
  controller then has to work around until live data shows recovery.

Every number carries the reason it has that value, in plain words.  Signal
states are never estimated or used: the simulation's signals are always the
controller's own.

The model (all parameters in ``live_traffic.estimator`` / ``.anomalies``)
---------------------------------------------------------------------------
Arrivals.  A road's travel time grows with its volume/capacity ratio x,
by the BPR function t/t0 = 1 + alpha * x^beta.  With r = speed / free-flow
speed = t0/t, the reading gives x = ((1/r - 1) / alpha)^(1/beta).  Capacity
is lanes x saturation flow x green share, converted from passenger-car units
to vehicles with the current mix (IRC:106-1990 PCU values).  Near free-flow
speed a reading cannot tell light traffic from moderate traffic, so the live
estimate is blended with a time-of-day prior, weighted by how informative
the reading is: w = confidence * clamp((0.95 - r) / 0.25, 0, 1).  Even an
uninformative free-flow reading still caps the prior: free traffic means
demand is well below capacity.

History (last ``history_window_h`` hours at the same probe).
* calibration: median(live estimate / prior) over informative readings
  rescales the prior;
* trend: least-squares slope of the estimates, used to aim the rate half an
  interval ahead;
* platooning: coefficient of variation of the estimates -> mean platoon
  size 1 + 3*cv, within 1-3 vehicles;
* speeds: free-moving readings give the drivers' desired-speed factor (mean
  and spread relative to the speed limit), with the weather's own speed
  effect divided out, because the engine applies weather separately;
* normal congestion: median and spread of the speed ratio.

Incidents.  A congested reading (r < congested_ratio) is a *likely
incident* when it is unusual -- well below the recent median for that place
-- or sudden -- a drop of incident_drop or more since the previous reading.
Otherwise it is ordinary congestion.  r < accident_ratio suggests an
accident (all lanes), otherwise a breakdown (one lane).  A provider-reported
closure is a closure.  An incident ends when the reading recovers.  With no
history yet, only a very low ratio is called an incident.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from controller.observation import IST
from live.history import TrafficHistory
from live.probes import Probe
from simulation.traffic import ALL_VEHICLE_TYPES, diurnal_multiplier

#: Passenger-car units, IRC:106-1990 (urban roads).
PCU = {
    "car": 1.0,
    "motorcycle": 0.5,
    "auto_rickshaw": 1.2,
    "bus": 2.2,
    "truck": 2.2,
    "emergency_ambulance": 1.0,
    "emergency_fire_engine": 2.2,
}

#: How bad weather shifts the mix (positive = more likely in bad weather):
#: two-wheelers drop sharply in rain, buses and cars gain.
from simulation.weather import weather_mix  # noqa: E402

DEFAULTS: dict[str, Any] = {
    "bpr_alpha": 0.8,
    "bpr_beta": 4.0,
    "max_vc_ratio": 1.25,
    "saturation_flow_pcu_h": 1800.0,
    # Calibrated against TomTom on 2026-11-09 (see config/application.yaml).
    # "auto": each approach is green for its share of the cycle (90% of the
    # cycle split among the junction's stages; the rest is amber/all-red).
    "green_share": 0.225,
    "min_confidence": 0.4,
    "history_window_h": 3.0,
}

ANOMALY_DEFAULTS: dict[str, Any] = {
    "policy": "auto",  # auto | congestion | anomaly
    "congested_ratio": 0.6,
    "incident_drop": 0.25,
    "accident_ratio": 0.3,
    "recovery_ratio": 0.7,
    "unusual_mad_factor": 3.0,
}


@dataclass
class ProbeState:
    probe_id: str
    kind: str
    junction_id: str
    approach: str
    source: str  # live:<provider> | fused:... | cache | history | prior
    ratio: float | None
    confidence: float
    level: str  # free | moderate | congested | severe | closed | unknown
    #: Entry probes: vehicles/hour to send into the simulation.
    rate_veh_h: float = 0.0
    prior_veh_h: float = 0.0
    target_veh_h: float = 0.0
    live_weight: float = 0.0
    history_scale: float = 1.0
    trend_veh_h_per_h: float = 0.0
    platoon_mean: float = 1.0
    speed_mean: float = 1.0
    speed_sd: float = 0.1
    #: Vehicles per km per lane, for a warm start.
    density_veh_km_lane: float = 0.0
    queued_share: float = 0.0
    congestion: str = "none"  # none | normal | anomaly
    explanation: str = ""

    def to_dict(self) -> dict[str, Any]:
        out = dict(self.__dict__)
        for key in ("ratio", "confidence", "rate_veh_h", "prior_veh_h", "target_veh_h", "live_weight",
                    "history_scale", "trend_veh_h_per_h", "platoon_mean", "speed_mean", "speed_sd",
                    "density_veh_km_lane", "queued_share"):
            if isinstance(out.get(key), float):
                out[key] = round(out[key], 3)
        return out


@dataclass
class InferredAnomaly:
    probe_id: str
    kind: str  # accident | breakdown | closure
    lanes: str  # all | one
    junction_id: str
    approach: str
    edge_id: str
    #: Metres before the stop line where the obstruction sits.
    to_stop_line_m: float
    ratio: float | None
    reason: str
    since: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        out = dict(self.__dict__)
        out["source"] = "LIVE_INFERRED"
        return out


@dataclass
class TrafficState:
    estimated_at: float
    clock: str
    probes: dict[str, ProbeState]
    mix: dict[str, float]
    new_anomalies: list[InferredAnomaly]
    recovered: list[str]
    active_anomalies: list[InferredAnomaly]
    live_probes: int
    notes: list[str] = field(default_factory=list)

    def entry(self) -> list[ProbeState]:
        return [p for p in self.probes.values() if p.kind == "entry"]

    def headline(self) -> str:
        entries = self.entry()
        total = sum(p.rate_veh_h for p in entries)
        congested = [p.probe_id for p in self.probes.values() if p.congestion == "normal"]
        parts = [
            f"{self.live_probes}/{len(self.probes)} probes live",
            f"inflow {total:,.0f} veh/h",
        ]
        if congested:
            parts.append("congested: " + ", ".join(congested))
        if self.active_anomalies:
            parts.append("likely incidents: " + ", ".join(
                f"{a.kind} {a.junction_id} {a.approach}" for a in self.active_anomalies))
        return " | ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "estimated_at": self.estimated_at,
            "clock": self.clock,
            "probes": {k: v.to_dict() for k, v in self.probes.items()},
            "mix": {k: round(v, 4) for k, v in self.mix.items()},
            "new_anomalies": [a.to_dict() for a in self.new_anomalies],
            "recovered": list(self.recovered),
            "active_anomalies": [a.to_dict() for a in self.active_anomalies],
            "live_probes": self.live_probes,
            "headline": self.headline(),
            "notes": list(self.notes),
        }


class TrafficStateEstimator:
    def __init__(
        self,
        probes: list[Probe],
        history: TrafficHistory,
        *,
        base_demand: dict[str, dict[str, float]],
        base_mix: dict[str, float],
        interval_s: float = 600.0,
        config: dict[str, Any] | None = None,
        anomaly_config: dict[str, Any] | None = None,
    ):
        self.probes = {p.probe_id: p for p in probes}
        self.history = history
        self.base_demand = base_demand
        self.base_mix = {k: float(v) for k, v in base_mix.items() if float(v) > 0} or {"car": 1.0}
        self.interval_s = float(interval_s)
        self.config = {**DEFAULTS, **(config or {})}
        self.anomaly_config = {**ANOMALY_DEFAULTS, **(anomaly_config or {})}
        self.active: dict[str, InferredAnomaly] = {}

    # -- building blocks ---------------------------------------------------

    def vc_from_ratio(self, ratio: float) -> float:
        ratio = max(0.05, min(1.0, ratio))
        alpha = float(self.config["bpr_alpha"])
        beta = float(self.config["bpr_beta"])
        x = ((1.0 / ratio - 1.0) / alpha) ** (1.0 / beta) if ratio < 1.0 else 0.0
        return min(float(self.config["max_vc_ratio"]), x)

    def green_share(self, probe: Probe) -> float:
        share = self.config.get("green_share", "auto")
        if share in (None, "auto"):
            return 0.9 / max(1, probe.junction_stages)
        return float(share)

    def capacity_veh_h(self, probe: Probe, mix: dict[str, float]) -> float:
        total = sum(mix.values()) or 1.0
        mean_pcu = sum(PCU.get(k, 1.0) * v for k, v in mix.items()) / total
        pcu = probe.lanes * float(self.config["saturation_flow_pcu_h"]) * self.green_share(probe)
        return pcu / max(0.3, mean_pcu)

    def jam_density(self, mix: dict[str, float]) -> float:
        """Vehicles per km per lane when stopped, for this mix."""
        total = sum(mix.values()) or 1.0
        spacing = 0.0
        for kind, share in mix.items():
            attrs = ALL_VEHICLE_TYPES.get(kind, {})
            spacing += share / total * (float(attrs.get("length", 4.5)) + float(attrs.get("minGap", 2.5)))
        return 1000.0 / max(3.0, spacing)

    def prior_rate(self, probe: Probe, hour: float) -> float:
        base = float(self.base_demand.get(probe.junction_id, {}).get(probe.approach, 0.0))
        return base * diurnal_multiplier(hour)

    def mix_for(self, hour: float, weather_severity: float) -> dict[str, float]:
        weights = dict(self.base_mix)
        night = hour < 5 or hour >= 23
        peak = 8 <= hour < 11 or 17 <= hour < 20
        for kind in list(weights):
            factor = 1.0
            if kind == "truck":
                # Daytime heavy-vehicle restrictions in Indian city centres.
                factor *= 0.5 if 8 <= hour < 22 else 1.8
            if peak and kind in ("motorcycle", "bus"):
                factor *= 1.15 if kind == "motorcycle" else 1.2
            if night:
                factor *= {"bus": 0.3, "auto_rickshaw": 0.6, "motorcycle": 0.8}.get(kind, 1.0)
            weights[kind] *= factor
        return weather_mix(weights, weather_severity)

    @staticmethod
    def level(ratio: float | None, closure: bool = False) -> str:
        if closure:
            return "closed"
        if ratio is None:
            return "unknown"
        if ratio >= 0.85:
            return "free"
        if ratio >= 0.6:
            return "moderate"
        if ratio >= 0.35:
            return "congested"
        return "severe"

    # -- the estimate ------------------------------------------------------

    def estimate(self, snapshot, *, weather_effect=None, now: float | None = None) -> TrafficState:
        now = now or time.time()
        local = datetime.fromtimestamp(now, IST)
        hour = local.hour + local.minute / 60.0
        severity = float(getattr(weather_effect, "severity", 0.0) or 0.0)
        weather_speed = float(getattr(weather_effect, "speed_factor", 1.0) or 1.0)
        mix = self.mix_for(hour, severity)
        window = float(self.config["history_window_h"])
        min_conf = float(self.config["min_confidence"])
        kj = self.jam_density(mix)
        readings = snapshot.readings if snapshot is not None else {}
        origins = snapshot.origin if snapshot is not None else {}

        states: dict[str, ProbeState] = {}
        new_anomalies: list[InferredAnomaly] = []
        recovered: list[str] = []
        notes: list[str] = []
        live_count = 0

        for probe_id, probe in self.probes.items():
            reading = readings.get(probe_id)
            origin = origins.get(probe_id, "missing")
            past = self.history.readings(probe_id, hours=window, now=now - 1)
            past_estimates = self.history.estimates(probe_id, hours=window, now=now - 1)
            usable = reading is not None and reading.effective_confidence >= min_conf
            if usable and origin.startswith(("live", "fused")):
                live_count += 1

            ratio = reading.ratio if usable else None
            confidence = reading.effective_confidence if usable else 0.0
            closure = bool(reading.closure) if usable else False
            source = origin if usable else ("history" if past else "prior")
            if ratio is None and past:
                # No usable reading now: the recent median stands in.
                ratio = statistics.median(p.ratio for p in past[-6:])
                confidence = 0.3
            state = ProbeState(
                probe_id=probe_id,
                kind=probe.kind,
                junction_id=probe.junction_id,
                approach=probe.approach,
                source=source,
                ratio=ratio,
                confidence=confidence,
                level=self.level(ratio, closure),
            )
            reasons: list[str] = []

            # -- drivers' speeds ------------------------------------------
            free_moving = [p.current_kmh for p in past if p.ratio >= 0.8 and p.current_kmh > 0]
            if usable and reading.ratio >= 0.8:
                free_moving.append(reading.current_speed_kmh)
            limit = probe.speed_limit_kmh * max(0.5, weather_speed)
            if len(free_moving) >= 3:
                state.speed_mean = _clamp(statistics.mean(free_moving) / limit, 0.6, 1.5)
                state.speed_sd = _clamp(statistics.pstdev(free_moving) / limit, 0.05, 0.25)
                reasons.append(f"speeds from {len(free_moving)} free-moving readings")
            elif usable and reading.free_flow_speed_kmh > 0:
                state.speed_mean = _clamp(reading.free_flow_speed_kmh / probe.speed_limit_kmh, 0.6, 1.5)

            # -- congestion: ordinary, or a likely incident ---------------
            anomaly, why = self._classify(probe, reading if usable else None, past)
            if anomaly is not None:
                state.congestion = "anomaly"
                if probe_id not in self.active:
                    self.active[probe_id] = anomaly
                    new_anomalies.append(anomaly)
                    self.history.record_anomaly(probe_id, anomaly.kind, "started", anomaly.reason)
                reasons.append(f"likely {anomaly.kind}: {anomaly.reason}")
            else:
                if probe_id in self.active and self._recovered(probe_id, reading if usable else None, past):
                    old = self.active.pop(probe_id)
                    recovered.append(probe_id)
                    self.history.record_anomaly(probe_id, old.kind, "recovered", why or "speed recovered")
                    reasons.append(f"{old.kind} cleared: {why or 'speed recovered'}")
                elif probe_id in self.active:
                    state.congestion = "anomaly"
                    reasons.append(f"likely {self.active[probe_id].kind} continuing")
                elif ratio is not None and ratio < float(self.anomaly_config["congested_ratio"]):
                    state.congestion = "normal"
                    reasons.append(f"ordinary congestion ({why})" if why else "ordinary congestion")
            # -- arrivals (entry roads only) ------------------------------
            capacity = self.capacity_veh_h(probe, mix)
            prior = self.prior_rate(probe, hour)
            informative = [e for e in past_estimates if e.live_weight >= 0.5 and e.prior_veh_h > 0]
            if len(informative) >= 3:
                state.history_scale = _clamp(
                    statistics.median(e.rate_veh_h / e.prior_veh_h for e in informative), 0.5, 2.0
                )
            prior_scaled = prior * state.history_scale
            if probe.kind == "entry":
                if closure:
                    rate, weight = 0.0, 1.0
                    reasons.append("road reported closed: no arrivals")
                elif state.congestion == "anomaly":
                    # The slowdown is put down to the incident, which is
                    # modelled as an obstruction; counting it as demand too
                    # would count it twice.
                    rate, weight = prior_scaled, 0.0
                    reasons.append(
                        f"slowdown attributed to the incident, not demand: prior {prior_scaled:,.0f} veh/h"
                    )
                elif ratio is not None:
                    x = self.vc_from_ratio(ratio)
                    live_rate = x * capacity
                    weight = confidence * _clamp((0.95 - ratio) / 0.25, 0.0, 1.0)
                    # The prior may not claim more than the live speed allows,
                    # give or take TomTom-style speed noise (about 5%): BPR
                    # cannot tell v/c 0 from 0.5 at speeds that close to free.
                    cap = (self.vc_from_ratio(ratio - 0.05) + 0.1) * capacity if confidence >= 0.5 else float("inf")
                    rate = weight * live_rate + (1 - weight) * min(prior_scaled, cap)
                    reasons.append(
                        f"speed {ratio:.0%} of free flow -> v/c {x:.2f} -> {live_rate:,.0f} veh/h; "
                        f"blended {weight:.0%} live with prior {prior_scaled:,.0f} veh/h"
                    )
                else:
                    rate, weight = prior_scaled, 0.0
                    reasons.append(f"no live data: time-of-day prior {prior_scaled:,.0f} veh/h")
                rates = [e.rate_veh_h for e in past_estimates] + [rate]
                if len(rates) >= 4:
                    mean = statistics.mean(rates)
                    if mean > 0:
                        cv = statistics.pstdev(rates) / mean
                        state.platoon_mean = _clamp(1.0 + 3.0 * cv, 1.0, 3.0)
                    times = [e.ts for e in past_estimates] + [now]
                    slope = _slope(times, rates) * 3600.0
                    state.trend_veh_h_per_h = _clamp(slope, -0.5 * mean, 0.5 * mean) if mean else 0.0
                state.rate_veh_h = rate
                state.prior_veh_h = prior
                state.live_weight = weight
                state.target_veh_h = max(0.0, rate + state.trend_veh_h_per_h * self.interval_s / 7200.0)
                self.history.record_estimate(probe_id, rate, prior, weight, ratio, state.level, ts=now)

            # -- density (warm start) -------------------------------------
            r = ratio if ratio is not None else 0.9
            queued_share = _clamp((0.7 - r) / 0.5, 0.0, 1.0)
            if closure:
                queued_share = 1.0
            moving_density = 0.0
            if probe.kind == "entry" and r > 0:
                speed_kmh = max(5.0, probe.speed_limit_kmh * r)
                moving_density = state.rate_veh_h / speed_kmh / max(1, probe.lanes)
            elif probe.kind == "link":
                base = float(self.base_demand.get(probe.junction_id, {}).get(probe.approach, 0.0))
                moving_density = base * diurnal_multiplier(hour) / max(5.0, probe.speed_limit_kmh * r) / max(1, probe.lanes)
            state.density_veh_km_lane = min(kj, moving_density + kj * queued_share * 0.8)
            state.queued_share = queued_share

            state.explanation = "; ".join(reasons)
            states[probe_id] = state

        if live_count == 0:
            notes.append("no live readings: running on recent history and the time-of-day prior")
        return TrafficState(
            estimated_at=now,
            clock=local.strftime("%H:%M"),
            probes=states,
            mix=mix,
            new_anomalies=new_anomalies,
            recovered=recovered,
            active_anomalies=list(self.active.values()),
            live_probes=live_count,
            notes=notes,
        )

    # -- incident logic ----------------------------------------------------

    def _classify(self, probe: Probe, reading, past) -> tuple[InferredAnomaly | None, str]:
        """(anomaly, reason) -- anomaly is None for ordinary traffic."""
        cfg = self.anomaly_config
        if reading is None:
            return None, ""
        policy = str(cfg["policy"]).lower()
        ratio = reading.ratio
        if reading.closure:
            return self._anomaly(probe, "closure", "all", ratio, f"{reading.provider} reports the road closed"), ""
        congested = ratio < float(cfg["congested_ratio"])
        if not congested or policy == "congestion":
            return None, "within normal range" if not congested else "policy treats congestion as demand"
        ratios = [p.ratio for p in past]
        previous = past[-1].ratio if past and reading.fetched_at - past[-1].ts <= 1500 else None
        kind = "accident" if ratio < float(cfg["accident_ratio"]) else "breakdown"
        lanes = "all" if kind == "accident" else "one"
        if policy == "anomaly":
            return self._anomaly(probe, kind, lanes, ratio, f"speed {ratio:.0%} of free flow (policy: congestion is an incident)"), ""
        if len(ratios) >= 3:
            median = statistics.median(ratios)
            mad = statistics.median(abs(r - median) for r in ratios)
            unusual = ratio < median - max(float(cfg["unusual_mad_factor"]) * mad, float(cfg["incident_drop"]))
            if unusual:
                return self._anomaly(
                    probe, kind, lanes, ratio,
                    f"speed {ratio:.0%} of free flow vs a usual {median:.0%} over the last "
                    f"{self.config['history_window_h']:g} h",
                ), ""
        if previous is not None and previous - ratio >= float(cfg["incident_drop"]):
            return self._anomaly(
                probe, kind, lanes, ratio, f"speed fell from {previous:.0%} to {ratio:.0%} of free flow since the last reading"
            ), ""
        if not ratios and previous is None and ratio < float(cfg["accident_ratio"]):
            return self._anomaly(probe, kind, lanes, ratio, f"speed only {ratio:.0%} of free flow (no history yet to compare)"), ""
        usual = f"usual for here ({statistics.median(ratios):.0%})" if len(ratios) >= 3 else "no sign of an incident"
        return None, usual

    def _recovered(self, probe_id: str, reading, past) -> bool:
        if reading is None:
            return False
        anomaly = self.active[probe_id]
        if anomaly.kind == "closure":
            return not reading.closure
        if reading.ratio >= float(self.anomaly_config["recovery_ratio"]):
            return True
        ratios = [p.ratio for p in past if p.ts < anomaly.since]
        if len(ratios) >= 3:
            median = statistics.median(ratios)
            mad = statistics.median(abs(r - median) for r in ratios)
            return reading.ratio >= median - 1.5 * max(mad, 0.05)
        return False

    def _anomaly(self, probe: Probe, kind: str, lanes: str, ratio, reason: str) -> InferredAnomaly:
        return InferredAnomaly(
            probe_id=probe.probe_id,
            kind=kind,
            lanes=lanes,
            junction_id=probe.junction_id,
            approach=probe.approach,
            edge_id=probe.edge_id,
            to_stop_line_m=probe.to_stop_line_m,
            ratio=ratio,
            reason=reason,
        )

    def force_clear(self, probe_id: str) -> None:
        self.active.pop(probe_id, None)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _slope(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx, my = sum(xs) / n, sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
