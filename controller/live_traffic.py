"""Live traffic in a run: live data at the edges, simulation inside.

How a live run works
--------------------
1. **Start.**  One snapshot is taken from the providers (bounded wait).  The
   estimator turns it, the last few hours of history and the weather into a
   traffic state.
2. **Warm start.**  Every road is filled to the density the state estimates,
   with standing queues where traffic is slow, so the run begins looking
   like the corridor does now rather than empty.
3. **Arrivals.**  Vehicles enter only on the eight boundary roads, at the
   estimated rate, with the estimated vehicle mix, desired-speed spread and
   platooning, and are routed through the corridor by the scenario's
   turning shares.  Inside the corridor everything is simulated and every
   signal is the controller's own.
4. **Every snapshot** (``live_traffic.interval_s``), a new state is
   estimated.  Rates ramp smoothly to the new targets over the next
   interval rather than jumping.
5. **Congestion.**  Ordinary congestion raises arrivals and the controller
   clears it with green time.  A *likely incident* becomes an obstruction at
   the probe's position -- the controller has to work around it -- and is
   removed when live speeds recover (or after ``max_duration_s``).

If no provider answers, the run continues on recent history and then the
time-of-day prior, and says so.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from simulation.anomalies import Anomaly
from simulation.traffic import GeneratedDemand

LOGGER = logging.getLogger(__name__)

ANOMALY_KIND = {"accident": "accident", "breakdown": "breakdown", "closure": "roadwork"}


class LiveTrafficController:
    def __init__(self, application):
        self.app = application
        self.settings = application.settings
        self.config = dict(self.settings.application.get("live_traffic") or {})
        self.anomaly_config = dict(self.config.get("anomalies") or {})
        self.max_anomaly_s = float(self.anomaly_config.get("max_duration_s", 2700))
        self.probes = []
        self.feed = None
        self.history = None
        self.estimator = None
        self.state = None
        self._applied_version = -1
        self._routes: list[dict[str, Any]] = []
        self._flows_by_entry: dict[str, list[tuple[str, float]]] = {}
        self._ramp: dict[str, dict[str, float]] = {}
        self._last_ramp_update = -1e9
        self._anomaly_serial = 0
        self._live_anomalies: dict[str, Anomaly] = {}
        self.snapshots = 0
        self.inferred: list[dict[str, Any]] = []
        self.warm_started = 0

    # -- setup -------------------------------------------------------------

    def prepare(self) -> None:
        from live.estimator import TrafficStateEstimator
        from live.feed import LiveTrafficFeed
        from live.history import TrafficHistory
        from live.probes import build_probes

        network = self.app.adapter.load_network()
        self.probes = build_probes(
            network, self.settings, entry_distance_m=float(self.config.get("entry_probe_distance_m", 300))
        )
        db = self.config.get("history_db", "data/live_traffic.db")
        path = self.settings.root / str(db) if db else None
        self.history = TrafficHistory(path)
        self.history.prune()
        self.feed = LiveTrafficFeed.from_settings(self.settings, self.probes, self.history)
        scenario = self.app.scenario
        estimator_config = dict(self.config.get("estimator") or {})
        estimator_config.setdefault("history_window_h", float(self.config.get("history_window_h", 3)))
        self.estimator = TrafficStateEstimator(
            self.probes,
            self.history,
            base_demand=scenario.demand,
            base_mix=scenario.vehicle_mix,
            interval_s=self.feed.interval_s,
            config=estimator_config,
            anomaly_config=self.anomaly_config,
        )
        started = time.time()
        try:
            snapshot = self.feed.fetch_once()
        except Exception as error:  # noqa: BLE001 - live data is never required
            LOGGER.warning("First live traffic snapshot failed: %s", error)
            snapshot = None
        self._estimate(snapshot)
        self._applied_version = self.feed.version
        self.feed.start()
        self._announce(snapshot, first=True, took_s=time.time() - started)

    def _estimate(self, snapshot) -> None:
        effect = self.app.weather.current().effect if self.app.weather is not None else None
        self.state = self.estimator.estimate(snapshot, weather_effect=effect)
        self.snapshots += 1
        self.app.store.set_live_traffic(self.describe(snapshot))

    # -- demand ------------------------------------------------------------

    def build_demand(self, generator, scenario, demand_file) -> GeneratedDemand:
        """Boundary-only flows, at the estimated rates."""
        import json

        self._routes = generator.boundary_routes(scenario.turning)
        state = self.state
        flows: list[dict[str, Any]] = []
        expected = 0
        for index, route in enumerate(self._routes):
            entry = route["entry"]
            probe = state.probes.get(entry) if state else None
            rate = (probe.rate_veh_h if probe else 0.0) * route["probability"]
            flow_id = f"live_{entry}_{index:02d}"
            flows.append(
                {
                    "id": flow_id,
                    "route": route["edges"],
                    "begin": 0.0,
                    "end": float(scenario.duration_s),
                    "rate_veh_h": round(rate, 3),
                    "speed_mean": probe.speed_mean if probe else 1.0,
                    "speed_sd": probe.speed_sd if probe else 0.1,
                    "platoon_mean": probe.platoon_mean if probe else 1.0,
                    "keep_when_idle": True,
                }
            )
            self._flows_by_entry.setdefault(entry, []).append((flow_id, route["probability"]))
            expected += int(rate * scenario.duration_s / 3600)
        for entry in self._flows_by_entry:
            probe = state.probes.get(entry) if state else None
            rate = probe.rate_veh_h if probe else 0.0
            self._ramp[entry] = {"from": rate, "to": rate, "t0": 0.0}
        demand = GeneratedDemand(
            path=demand_file,
            scenario_id=scenario.id,
            duration_s=float(scenario.duration_s),
            vehicles_expected=expected,
            seed=int(self.app.run_seed or 0),
            flows=flows,
            vehicle_mix=dict(state.mix if state else scenario.vehicle_mix),
            routes=len(self._routes),
            notes=["live traffic: arrivals at the 8 boundary roads only, from live estimates"],
        )
        try:
            demand_file.parent.mkdir(parents=True, exist_ok=True)
            demand_file.write_text(
                json.dumps({**demand.to_dict(), "flows": flows, "live_state": state.to_dict() if state else None},
                           indent=1, default=str),
                encoding="utf-8",
            )
        except OSError:
            pass
        return demand

    def warm_start(self) -> int:
        """Fill every road to the estimated density, queues at the front."""
        engine = getattr(self.app.adapter, "engine", None)
        if engine is None or self.state is None:
            return 0
        network = engine.network
        weights: dict[str, list[tuple[list[str], float]]] = {}
        for route in self._routes:
            entry_probe = self.state.probes.get(route["entry"])
            entry_rate = entry_probe.rate_veh_h if entry_probe else 0.0
            for index, edge in enumerate(route["edges"][:-1]):
                weights.setdefault(edge, []).append((route["edges"][index:], route["probability"] * max(entry_rate, 1.0)))
        # Where a likely incident sits, the queue is behind it, not at the
        # stop line: traffic beyond the obstruction has drained away.
        obstruction: dict[str, float] = {}
        for anomaly in self.state.active_anomalies:
            lanes = network.edges[anomaly.edge_id].lanes
            for lane in (lanes if anomaly.lanes == "all" else lanes[:1]):
                obstruction[lane.lane_id] = max(5.0, lane.length - anomaly.to_stop_line_m)
        placed = 0
        for probe in self.probes:
            state = self.state.probes.get(probe.probe_id)
            if state is None:
                continue
            for lane in network.edges[probe.edge_id].lanes:
                count = int(round(state.density_veh_km_lane * lane.length / 1000.0))
                queued = int(round(count * state.queued_share))
                options = [
                    (route, w) for route, w in weights.get(probe.edge_id, [])
                    if len(route) < 2 or (lane.lane_id, route[1]) in network.links
                ]
                if not options:
                    continue
                front = obstruction.get(lane.lane_id, lane.length) - 1.0
                moving_space = front * 0.9
                for k in range(count):
                    type_id = engine._pick_type(self.state.mix)
                    length = engine.types[type_id].length + engine.types[type_id].min_gap
                    route = _weighted(engine.rng, options)
                    if k < queued:
                        pos, speed = front, 0.0
                        front -= length + 0.5
                        moving_space = front
                    else:
                        slots = max(1, count - queued)
                        pos = moving_space * (1 - (k - queued + 0.5) / slots)
                        speed = lane.speed * max(0.2, state.ratio or 0.9)
                    if pos < length:
                        break
                    if engine.place_vehicle(
                        f"warm_{lane.lane_id}_{k}",
                        route,
                        type_id,
                        lane.lane_id,
                        pos,
                        speed,
                        speed_mean=state.speed_mean,
                        speed_sd=state.speed_sd,
                    ):
                        placed += 1
        self.warm_started = placed
        # Incidents seen in the first snapshot exist from the start.
        self._apply_state(0.0)
        self.app._event(
            f"Live warm start: {placed} vehicles placed on the corridor's roads to match the current traffic",
            level="info",
        )
        return placed

    # -- every cycle ---------------------------------------------------------

    def update(self, sim_time: float) -> None:
        if self.feed is None:
            return
        version = self.feed.version
        if version != self._applied_version:
            self._applied_version = version
            snapshot = self.feed.latest()
            self._estimate(snapshot)
            self._apply_state(sim_time)
            self._announce(snapshot)
        if sim_time - self._last_ramp_update >= 10.0:
            self._last_ramp_update = sim_time
            self._ramp_rates(sim_time)

    def _apply_state(self, sim_time: float) -> None:
        state = self.state
        engine = getattr(self.app.adapter, "engine", None)
        if state is None:
            return
        if engine is not None:
            engine.set_vehicle_mix(state.mix)
        for entry, flows in self._flows_by_entry.items():
            probe = state.probes.get(entry)
            if probe is None:
                continue
            current = self._current_rate(entry, sim_time)
            self._ramp[entry] = {"from": current, "to": probe.target_veh_h, "t0": sim_time}
            if engine is not None:
                for flow_id, _ in flows:
                    engine.update_flow(
                        flow_id,
                        speed_mean=probe.speed_mean,
                        speed_sd=probe.speed_sd,
                        platoon_mean=probe.platoon_mean,
                        mix={},
                    )
        for anomaly in state.new_anomalies:
            self._start_incident(anomaly, sim_time)
        for probe_id in state.recovered:
            self._end_incident(probe_id, sim_time, "live speeds recovered")
        for probe_id, anomaly in list(self._live_anomalies.items()):
            if anomaly.end_s is not None and sim_time >= anomaly.end_s:
                # Ran out its maximum duration with no recovery seen.
                self.estimator.force_clear(probe_id)
                self._live_anomalies.pop(probe_id, None)

    def _current_rate(self, entry: str, sim_time: float) -> float:
        ramp = self._ramp.get(entry)
        if ramp is None:
            return 0.0
        span = max(1.0, self.feed.interval_s if self.feed else 600.0)
        share = min(1.0, max(0.0, (sim_time - ramp["t0"]) / span))
        return ramp["from"] + (ramp["to"] - ramp["from"]) * share

    def _ramp_rates(self, sim_time: float) -> None:
        engine = getattr(self.app.adapter, "engine", None)
        if engine is None:
            return
        for entry, flows in self._flows_by_entry.items():
            rate = self._current_rate(entry, sim_time)
            for flow_id, probability in flows:
                flow = engine.flow(flow_id)
                target = rate * probability
                if flow is not None and abs(flow.rate_veh_h - target) > max(0.5, 0.01 * target):
                    engine.update_flow(flow_id, rate_veh_h=target)

    # -- incidents -------------------------------------------------------------

    def _start_incident(self, inferred, sim_time: float) -> None:
        app = self.app
        if inferred.junction_id in app._incidents and inferred.probe_id not in self._live_anomalies:
            app._event(
                f"Live data suggests a {inferred.kind} on {inferred.junction_id} {inferred.approach}, "
                f"but that junction already has an incident; not modelled twice",
                level="info",
                junction_id=inferred.junction_id,
            )
            return
        self._anomaly_serial += 1
        anomaly = Anomaly(
            anomaly_id=f"L{self._anomaly_serial:03d}",
            kind=ANOMALY_KIND.get(inferred.kind, "breakdown"),
            start_s=sim_time,
            end_s=sim_time + self.max_anomaly_s,
            junction_id=inferred.junction_id,
            approach=inferred.approach,
            detail={
                "lanes": inferred.lanes,
                "note": f"[live-inferred] {inferred.reason}",
                "live": True,
                "probe": inferred.probe_id,
                "to_stop_line_m": inferred.to_stop_line_m,
                "edge": inferred.edge_id,
            },
        )
        self._live_anomalies[inferred.probe_id] = anomaly
        self.inferred.append({**inferred.to_dict(), "sim_time": round(sim_time, 1), "anomaly_id": anomaly.anomaly_id})
        app._start_anomaly(anomaly, sim_time)

    def _end_incident(self, probe_id: str, sim_time: float, why: str) -> None:
        anomaly = self._live_anomalies.pop(probe_id, None)
        if anomaly is None:
            return
        anomaly.end_s = sim_time
        if anomaly.junction_id in self.app._incidents:
            self.app._incident_until[anomaly.junction_id] = sim_time
        self.app._event(
            f"Live-inferred {anomaly.kind} at {anomaly.junction_id} {anomaly.approach} cleared: {why}",
            level="info",
            junction_id=anomaly.junction_id,
        )

    # -- reporting ---------------------------------------------------------------

    def describe(self, snapshot) -> dict[str, Any]:
        state = self.state
        providers = [p.to_dict() for p in snapshot.providers] if snapshot is not None else []
        probes = []
        for probe in self.probes:
            item = state.probes.get(probe.probe_id) if state else None
            probes.append({**probe.to_dict(), **(item.to_dict() if item else {})})
        return {
            "headline": state.headline() if state else "no live data",
            "taken_at": snapshot.taken_at if snapshot is not None else None,
            "providers": providers,
            "probes": probes,
            "mix": dict(state.mix) if state else {},
            "anomalies": [a.to_dict() for a in state.active_anomalies] if state else [],
            "live_probes": state.live_probes if state else 0,
            "total_probes": len(self.probes),
            "next_at": self.feed.next_at if self.feed else None,
            "notes": list(state.notes) if state else [],
        }

    def _announce(self, snapshot, *, first: bool = False, took_s: float | None = None) -> None:
        state = self.state
        providers = ", ".join(
            f"{p.name} {p.state}" + (f" {p.answered}" if p.state == "ok" else "")
            for p in (snapshot.providers if snapshot is not None else [])
        ) or "no providers"
        message = (
            f"Live traffic{' (first snapshot)' if first else ''}: {state.headline()} [{providers}]"
            + (f", {took_s:.1f} s" if took_s is not None else "")
        )
        level = "warning" if state.new_anomalies or state.live_probes == 0 else "info"
        self.app._event(message, level=level, live_traffic=True)
        if self.app.logger is not None:
            self.app.logger.write_record({"type": "live_traffic", **self.describe(snapshot)})

    def summary(self) -> dict[str, Any]:
        state = self.state
        return {
            "snapshots": self.snapshots,
            "warm_start_vehicles": self.warm_started,
            "probes": len(self.probes),
            "last_live_probes": state.live_probes if state else 0,
            "inferred_incidents": list(self.inferred),
            "history": self.history.summary() if self.history else {},
        }

    def stop(self) -> None:
        if self.feed is not None:
            self.feed.stop()
        if self.history is not None:
            self.history.close()


def _weighted(rng, options):
    total = sum(w for _, w in options)
    pick = rng.uniform(0, total)
    for item, weight in options:
        pick -= weight
        if pick <= 0:
            return item
    return options[-1][0]
