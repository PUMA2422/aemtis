"""From camera readings to the controller and the simulation.

The camera pipeline runs on its own thread and hands over one
:class:`~vision.pipeline.CameraReading` per snapshot.  This bridge does two
things with the newest one, on the control loop's thread:

**Decisions.**  Before the agents decide, the reading is blended into the
observation of the approach the camera watches (``vision.blend_weight``:
0 ignores the camera, 1 trusts it completely).  Count, stopped vehicles and
queue length all go in, so the queue score, the spillback check and the
explanation ("source: CAMERA_YOLO") all see the camera.  A reading older
than ``max_reading_age_s`` is not used: a frozen camera must not freeze a
queue.

**Simulation.**  The vehicles the camera sees are put on that approach in
the traffic engine, so the map, the dashboard and the measured waiting
times show them too.  Vehicles are never inserted twice: each snapshot is
compared with the camera vehicles already on the approach, class by class,
and only the difference is added.  A car that stands in view for ten
snapshots is inserted once; when the light turns green and it drives off,
it leaves the simulated approach just as it leaves the real one.  With
``replace_demand`` the scenario's own arrivals on that approach are paused,
so the approach carries the camera's traffic and nothing else; they come
back when the camera is moved or the run ends.
"""

from __future__ import annotations

import logging
import random
import threading
import time
from typing import Any

LOGGER = logging.getLogger(__name__)

#: Detector class -> simulator vehicle type.  Bicycles are not simulated.
SIM_TYPE = {
    "car": "car",
    "motorcycle": "motorcycle",
    "auto_rickshaw": "auto_rickshaw",
    "bus": "bus",
    "truck": "truck",
}

PREFIX = "cam"


class CameraBridge:
    def __init__(self, vision: dict[str, Any] | None):
        vision = vision or {}
        cfg = vision.get("controller") or {}
        capture = vision.get("capture") or {}
        interval = float(capture.get("interval_s", vision.get("process_interval_s", 1.0)))
        self.use_in_decisions = bool(cfg.get("use_in_decisions", True))
        self.blend_weight = max(0.0, min(1.0, float(vision.get("blend_weight", 0.5))))
        self.max_age_s = float(cfg.get("max_reading_age_s", max(5.0, 3 * interval)))
        self.insert_vehicles = bool(cfg.get("insert_vehicles", True))
        self.replace_demand = bool(cfg.get("replace_demand", True))
        self.max_insert = int(cfg.get("max_insert_per_snapshot", 25))

        self._lock = threading.Lock()
        self._reading: Any = None
        self._synced_sequence: int | None = None
        self._rng = random.Random(4242)
        self._serial = 0
        self.inserted = 0
        self.on_approach = 0
        #: flow_id -> rate it had before the camera took the approach over.
        self._paused: dict[str, float] = {}
        self._paused_edge: str | None = None
        self.in_decisions = False

    # -- from the camera thread ------------------------------------------

    def receive(self, reading: Any) -> None:
        with self._lock:
            self._reading = reading

    def latest(self) -> Any:
        """The newest reading, or None if there is none or it is stale."""
        with self._lock:
            reading = self._reading
        if reading is None or time.monotonic() - reading.taken_at > self.max_age_s:
            return None
        return reading

    def reading_age_s(self) -> float | None:
        with self._lock:
            reading = self._reading
        return None if reading is None else time.monotonic() - reading.taken_at

    def forget(self) -> None:
        """The camera was moved: an old reading belongs to another approach."""
        with self._lock:
            self._reading = None
        self._synced_sequence = None

    # -- decisions -------------------------------------------------------

    def apply(self, observations: dict[str, Any], normaliser: Any) -> bool:
        """Blend the newest reading into its approach's observation."""
        self.in_decisions = False
        if not self.use_in_decisions or self.blend_weight <= 0:
            return False
        reading = self.latest()
        if reading is None:
            return False
        observation = observations.get(reading.junction_id)
        if observation is None:
            return False
        normaliser.apply_camera(
            observation,
            reading.approach,
            reading.count,
            reading.confidence,
            blend_weight=self.blend_weight,
            queued=reading.queued,
            queue_length_m=reading.queue_length_m,
        )
        note = (
            f"camera on {reading.approach}: {reading.count} vehicle(s)"
            + (f", {reading.queued} stopped" if reading.queued is not None else "")
            + f", blended at {self.blend_weight:.0%}"
        )
        notes = getattr(observation, "notes", None)
        if isinstance(notes, list):
            notes.append(note)
        self.in_decisions = True
        return True

    # -- simulation ------------------------------------------------------

    def sync(self, adapter: Any, generator: Any, scenario: Any, junction_id: str | None, approach: str) -> int:
        """Keep the simulated approach in step with the camera.  Returns inserts."""
        engine = getattr(adapter, "engine", None)
        if engine is None or generator is None or not junction_id:
            return 0
        incoming = generator._incoming_edge(junction_id, approach)
        reading = self.latest()
        live = reading is not None and reading.junction_id == junction_id
        if self.replace_demand and live:
            self._pause_flows(engine, incoming)
        elif self._paused_edge is not None:
            # No fresh camera reading: the approach must not go empty, so the
            # scenario's arrivals come back until the camera does.
            self.release(engine)

        prefix = f"{PREFIX}_{junction_id}_{approach}_"
        present: dict[str, int] = {}
        for vehicle in list(engine.vehicles.values()):
            if not vehicle.vehicle_id.startswith(prefix):
                continue
            lane = getattr(vehicle, "lane", None)
            if lane is not None and lane.edge_id == incoming:
                present[vehicle.vtype.type_id] = present.get(vehicle.vtype.type_id, 0) + 1
        for vehicle in engine.pending:
            if vehicle.vehicle_id.startswith(prefix):
                present[vehicle.vtype.type_id] = present.get(vehicle.vtype.type_id, 0) + 1
        self.on_approach = sum(present.values())

        if (
            not self.insert_vehicles
            or not live
            or reading.sequence == self._synced_sequence
        ):
            return 0
        self._synced_sequence = reading.sequence

        turning = (getattr(scenario, "turning", None) or {"straight": 1.0})
        added = 0
        for label, seen in sorted(reading.by_class.items()):
            type_id = SIM_TYPE.get(label)
            if type_id is None or type_id not in engine.types:
                continue
            missing = int(seen) - present.get(type_id, 0)
            for _ in range(max(0, missing)):
                if added >= self.max_insert:
                    break
                turn = _weighted(self._rng, turning) or "straight"
                edges = generator._route_edges(junction_id, approach, turn) or generator._route_edges(
                    junction_id, approach, "straight"
                )
                if not edges:
                    continue
                self._serial += 1
                if adapter.inject_vehicle(f"{prefix}{self._serial}", list(edges), type_id):
                    added += 1
        self.inserted += added
        self.on_approach += added
        return added

    def _pause_flows(self, engine: Any, incoming: str) -> None:
        if self._paused_edge not in (None, incoming):
            self.release(engine)
        self._paused_edge = incoming
        for flow in engine.flows:
            if flow.route and flow.route[0] == incoming and flow.rate_veh_h > 0:
                # A live-traffic update may have raised it again: remember
                # the newest rate, and keep it paused.
                self._paused[flow.flow_id] = flow.rate_veh_h
                engine.update_flow(flow.flow_id, rate_veh_h=0.0)

    def release(self, engine: Any) -> None:
        """Give the scenario its arrivals back."""
        if engine is not None:
            for flow_id, rate in self._paused.items():
                engine.update_flow(flow_id, rate_veh_h=rate)
        self._paused.clear()
        self._paused_edge = None

    @property
    def demand_replaced(self) -> bool:
        return bool(self._paused_edge)


def _weighted(rng: random.Random, weights: dict[str, float]) -> str | None:
    items = [(k, float(v)) for k, v in weights.items() if float(v) > 0]
    total = sum(v for _, v in items)
    if total <= 0:
        return None
    pick = rng.uniform(0, total)
    for key, value in items:
        pick -= value
        if pick <= 0:
            return key
    return items[-1][0]


__all__ = ["CameraBridge"]
