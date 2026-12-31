"""The simulator as the application sees it.

:class:`TrafficSimulator` wraps :class:`simulation.engine.Engine` behind the
interface the control loop uses: start, step one control period, read every
junction's approaches, apply a signal state, hold or release a lane, inject
a vehicle, apply weather.  Everything above it -- agents, coordination,
safety, GUI -- works on the plain reading objects defined here, which is
what keeps the policy testable without a simulator.

Lane and edge IDs come from the junction registry, never from string
conventions: on this network the middle junction's NORTH approach *is* the
upstream junction's exit edge (``J5_SOUTH_out_0``), so the configuration is
authoritative.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from controller.settings import JunctionConfig, Settings

LOGGER = logging.getLogger(__name__)

#: Vehicle speed below which a vehicle counts as queued (m/s).  The
#: report's definition (section 3.5): a speed threshold rather than a
#: spatial one counts a 2 m motorcycle and a 10 m bus alike.
QUEUE_SPEED_THRESHOLD = 0.5
#: Speed a vehicle must be under to be considered stopped.
STOPPED_SPEED = 0.5


class SimulatorUnavailable(RuntimeError):
    """Raised when the simulator cannot start (e.g. no network file).

    The application catches this and switches to its offline estimate mode,
    so the dashboard and agents still run.
    """


@dataclass
class LaneReading:
    """Per-lane traffic state at one instant."""

    lane_id: str
    vehicle_count: int = 0
    queued_count: int = 0
    stopped_count: int = 0
    mean_speed: float = 0.0
    occupancy: float = 0.0
    queue_length_m: float = 0.0
    waiting_time_total: float = 0.0
    max_waiting_time: float = 0.0
    length_m: float = 0.0
    #: Vehicles stuck behind an obstruction on this lane.  They cannot
    #: reach the stop line, so they are not in the counts above.
    trapped_count: int = 0
    #: Vehicles by class (car, motorcycle, ...), for the concept-change
    #: indicator.
    class_counts: dict[str, int] = field(default_factory=dict)
    #: Distance from the start of the lane to the back of its rearmost
    #: queued vehicle: near zero, the queue reaches the junction upstream.
    upstream_gap_m: float | None = None
    #: An incident obstructs this lane.
    blocked: bool = False


@dataclass
class ApproachReading:
    """Aggregated state for one approach arm (all its lanes)."""

    direction: str
    lanes: list[LaneReading] = field(default_factory=list)

    @property
    def vehicle_count(self) -> int:
        return sum(lane.vehicle_count for lane in self.lanes)

    @property
    def queued_count(self) -> int:
        return sum(lane.queued_count for lane in self.lanes)

    @property
    def stopped_count(self) -> int:
        return sum(lane.stopped_count for lane in self.lanes)

    @property
    def trapped_count(self) -> int:
        return sum(lane.trapped_count for lane in self.lanes)

    @property
    def queue_length_m(self) -> float:
        return max((lane.queue_length_m for lane in self.lanes), default=0.0)

    @property
    def class_counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for lane in self.lanes:
            for key, value in lane.class_counts.items():
                out[key] = out.get(key, 0) + value
        return out

    @property
    def upstream_gap_m(self) -> float | None:
        gaps = [lane.upstream_gap_m for lane in self.lanes if lane.upstream_gap_m is not None]
        return min(gaps) if gaps else None

    @property
    def length_m(self) -> float:
        return max((lane.length_m for lane in self.lanes), default=0.0)

    @property
    def blocked_lanes(self) -> int:
        return sum(1 for lane in self.lanes if lane.blocked)

    @property
    def lane_count(self) -> int:
        return len(self.lanes)

    @property
    def capacity_m(self) -> float:
        return sum(lane.length_m for lane in self.lanes)

    @property
    def occupancy(self) -> float:
        capacity = self.capacity_m
        if capacity <= 0:
            return 0.0
        return min(1.0, self.queue_length_m / capacity)

    @property
    def congestion(self) -> float:
        lane_capacity = max(sum(lane.length_m / 7.5 for lane in self.lanes), 1.0)
        density = min(1.0, self.vehicle_count / lane_capacity)
        return max(self.occupancy, density)

    @property
    def mean_speed(self) -> float:
        weights = [lane.vehicle_count for lane in self.lanes]
        if sum(weights) == 0:
            return 0.0
        return sum(lane.mean_speed * lane.vehicle_count for lane in self.lanes) / sum(weights)

    @property
    def max_waiting_time(self) -> float:
        return max((lane.max_waiting_time for lane in self.lanes), default=0.0)


@dataclass
class SignalReading:
    """Current signal state for one junction."""

    tls_id: str
    state: str
    phase_index: int
    phase_name: str
    remaining_s: float
    program: str


@dataclass
class SimulationSnapshot:
    """Everything read from the simulator during one control cycle."""

    sim_time: float
    approaches: dict[str, ApproachReading]
    signals: dict[str, SignalReading]
    vehicles_in_network: int
    inserted: int
    arrived: int
    notes: list[str] = field(default_factory=list)

    def approach(self, junction_id: str, direction: str) -> ApproachReading:
        return self.approaches.get(f"{junction_id}.{direction}", ApproachReading(direction))

    def signal(self, junction_id: str) -> SignalReading | None:
        return self.signals.get(junction_id)


class TrafficSimulator:
    """Owns the engine for one run and turns its state into readings."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.engine = None
        self.network = None
        self._started = False
        self._ever_started = False
        self._status = "stopped"
        self._inserted = 0
        self._arrived = 0
        self.seed: int | None = None
        self.demand = None

    # -- lifecycle -----------------------------------------------------------

    @property
    def is_running(self) -> bool:
        return self._started

    @property
    def status(self) -> str:
        return self._status

    @property
    def was_available(self) -> bool:
        return self._ever_started

    @property
    def inserted_count(self) -> int:
        return self._inserted

    @property
    def arrived_count(self) -> int:
        return self._arrived

    def load_network(self):
        """The network, loaded once per simulator."""
        if self.network is None:
            from simulation.network import Network

            path = self.settings.network_file()
            if not path.exists():
                raise SimulatorUnavailable(f"Network file {path} does not exist")
            try:
                self.network = Network.load(path)
            except (OSError, ValueError, KeyError) as error:
                raise SimulatorUnavailable(f"Could not load {path.name}: {error}") from error
        return self.network

    def start(self, demand: Any = None, *, seed: int | None = None) -> None:
        """Build the engine and load the demand.

        ``demand`` is a :class:`simulation.traffic.GeneratedDemand`; with
        none, the network starts empty.  ``seed`` drives every random choice
        in the run (arrival times, vehicle types, driver behaviour).
        """
        from simulation.engine import Engine
        from simulation.traffic import ALL_VEHICLE_TYPES

        network = self.load_network()
        self.seed = int(seed) if seed is not None else random.randrange(1, 2**31)
        dt = float(self.settings.simulation.get("engine_step_s", 0.5))
        mix = getattr(demand, "vehicle_mix", None) if demand is not None else None
        self.engine = Engine(
            network,
            ALL_VEHICLE_TYPES,
            seed=self.seed,
            dt=dt,
            vehicle_mix=mix,
        )
        if demand is not None:
            for flow in demand.flows:
                self.engine.add_flow(
                    flow["id"],
                    flow["route"],
                    flow["begin"],
                    flow["end"],
                    flow["rate_veh_h"],
                    speed_mean=float(flow.get("speed_mean", 1.0)),
                    speed_sd=float(flow.get("speed_sd", 0.1)),
                    platoon_mean=float(flow.get("platoon_mean", 1.0)),
                    mix=flow.get("mix"),
                    keep_when_idle=bool(flow.get("keep_when_idle", False)),
                )
            for vehicle in demand.vehicles:
                self.engine.add_vehicle(vehicle["id"], vehicle["route"], vehicle["type"], vehicle["depart"])
        self.demand = demand
        self._inserted = 0
        self._arrived = 0
        self._started = True
        self._ever_started = True
        self._status = "running"
        LOGGER.info(
            "Traffic engine started: %d flows, seed %d, %.2f s sub-steps",
            len(self.engine.flows),
            self.seed,
            dt,
        )

    def close(self) -> None:
        if self.engine is not None:
            try:
                self.engine.publish_now()  # the map keeps the run's final, all-red state
            except Exception:  # noqa: BLE001 - closing must not fail
                pass
        self._started = False
        self._status = "stopped"

    # -- stepping ------------------------------------------------------------

    def step(self, count: int = 1) -> bool:
        """Advance ``count`` control periods of ``step_length_s`` each."""
        if not self._started or self.engine is None:
            return False
        period = float(self.settings.simulation.get("step_length_s", 1.0))
        engine = self.engine
        try:
            for _ in range(max(1, int(count))):
                target = engine.time + period - 1e-9
                while engine.time < target:
                    engine.step()
        except Exception as error:  # noqa: BLE001 - a crash ends the run, not the app
            LOGGER.exception("Traffic engine failed: %s", error)
            self._started = False
            self._status = "error"
            return False
        self._inserted += engine.departed_step
        self._arrived += engine.arrived_step
        engine.departed_step = 0
        engine.arrived_step = 0
        return True


    # -- reading ---------------------------------------------------------------

    def read(self) -> SimulationSnapshot:
        if not self._started or self.engine is None:
            return SimulationSnapshot(0.0, {}, {}, 0, self._inserted, self._arrived)

        engine = self.engine
        approaches: dict[str, ApproachReading] = {}
        signals: dict[str, SignalReading] = {}
        for junction in self.settings.junctions:
            for direction in junction.directions():
                approaches[f"{junction.id}.{direction}"] = ApproachReading(
                    direction=direction,
                    lanes=[self._read_lane(lane_id) for lane_id in junction.lanes_for(direction)],
                )
            state = engine.signals.get(junction.tls_id, "")
            signals[junction.id] = SignalReading(
                tls_id=junction.tls_id,
                state=state,
                phase_index=-1,
                phase_name=_describe_state(state),
                remaining_s=0.0,
                program="aemtis",
            )
        return SimulationSnapshot(
            sim_time=engine.time,
            approaches=approaches,
            signals=signals,
            vehicles_in_network=len(engine.vehicles),
            inserted=self._inserted,
            arrived=self._arrived,
        )

    def _read_lane(self, lane_id: str) -> LaneReading:
        engine = self.engine
        lane = engine.network.lanes.get(lane_id)
        reading = LaneReading(lane_id=lane_id)
        if lane is None:
            return reading
        vehicles = engine.on_lane.get(lane_id, [])
        block = engine.blocked.get(lane_id)
        reading.blocked = block is not None
        if block is not None:
            # Behind an obstruction a vehicle cannot reach the junction:
            # what a stop-line detector sees is only what is in front of it.
            trapped = [v for v in vehicles if v.pos <= block + 0.5]
            reading.trapped_count = len(trapped)
            vehicles = [v for v in vehicles if v.pos > block + 0.5]
        reading.length_m = lane.length
        reading.vehicle_count = len(vehicles)
        for v in vehicles:
            key = v.vtype.type_id
            reading.class_counts[key] = reading.class_counts.get(key, 0) + 1
        if not vehicles:
            reading.mean_speed = lane.speed
            return reading
        reading.mean_speed = sum(v.speed for v in vehicles) / len(vehicles)
        reading.occupancy = min(1.0, sum(v.length for v in vehicles) / lane.length)
        queued = [v for v in vehicles if v.speed < QUEUE_SPEED_THRESHOLD]
        reading.queued_count = len(queued)
        reading.stopped_count = sum(1 for v in vehicles if v.speed < STOPPED_SPEED)
        reading.waiting_time_total = sum(v.waiting for v in vehicles)
        reading.max_waiting_time = max(v.waiting for v in vehicles)
        reading.queue_length_m = min(lane.length, sum(v.length + 2.5 for v in queued))
        if queued:
            reading.upstream_gap_m = max(0.0, min(v.pos - v.length for v in queued))
        return reading

    # -- actuation ------------------------------------------------------------

    def apply_state(
        self,
        junction: JunctionConfig,
        state: str,
        expected_length: int | None = None,
    ) -> bool:
        """Set a junction's full signal state, after validating it."""
        if not self._started or self.engine is None:
            return False
        network_junction = self.engine.network.junctions.get(junction.tls_id)
        if network_junction is None:
            return False
        length = network_junction.link_count
        if len(state) != length or (expected_length is not None and expected_length != length):
            LOGGER.error(
                "Refusing to apply a %d-character state to %s which has %d links",
                len(state),
                junction.tls_id,
                length,
            )
            return False
        if set(state) - set("GgyrsuO"):
            LOGGER.error("State %r contains an unknown signal character", state)
            return False
        self.engine.set_state(junction.tls_id, state)
        return True


    def hold_lane(self, lane_id: str, position: float | None = None) -> int:
        """Obstruct a lane (an incident), by default just before its stop
        line, or ``position`` metres along it.  Idempotent."""
        if not self._started or self.engine is None:
            return 0
        self.engine.block_lane(lane_id, position)
        return len(self.engine.on_lane.get(lane_id, []))

    def release_lane(self, lane_id: str) -> int:
        if not self._started or self.engine is None:
            return 0
        self.engine.unblock_lane(lane_id)
        return len(self.engine.on_lane.get(lane_id, []))

    def inject_vehicle(
        self,
        vehicle_id: str,
        edges: Iterable[str],
        type_id: str,
        *,
        route_id: str | None = None,
    ) -> bool:
        if not self._started or self.engine is None:
            return False
        return self.engine.add_vehicle(vehicle_id, list(edges), type_id)


    def emergency_vehicles(self) -> list[dict[str, Any]]:
        if not self._started or self.engine is None:
            return []
        found = []
        for vehicle in self.engine.vehicles.values():
            if not vehicle.is_emergency:
                continue
            lane = self.engine.vehicle_lane_id(vehicle)
            found.append(
                {
                    "id": vehicle.vehicle_id,
                    "type": vehicle.vtype.type_id,
                    "road": vehicle.lane.edge_id if vehicle.lane else lane,
                    "lane": lane,
                    "speed": vehicle.speed,
                    "route": list(vehicle.route),
                    "route_index": vehicle.route_index,
                    # Metres still to go on the current lane (or junction path).
                    "remaining_m": max(
                        0.0,
                        (vehicle.lane.length if vehicle.lane is not None else vehicle.path.length) - vehicle.pos,
                    ),
                }
            )
        return found

    def apply_weather(self, effect: Any, vehicle_types: dict[str, dict[str, str]] | None = None) -> int:
        if self.engine is None:
            return 0
        return self.engine.apply_weather(effect)

    def collision_count(self) -> int:
        return self.engine.collisions if self.engine is not None else 0

    def passed_obstruction_count(self) -> int:
        """Vehicles that squeezed past an incident into an open lane."""
        return self.engine.passed_obstruction if self.engine is not None else 0

    def teleport_count(self) -> int:
        return self.engine.teleports if self.engine is not None else 0

    def frame(self):
        """The latest vehicle frame, for the map window."""
        return self.engine.frame() if self.engine is not None else None

    def trip_statistics(self) -> dict[str, float]:
        """Mean trip duration and count, from vehicles that completed."""
        if self.engine is None or not self.engine.trips:
            return {"trips": 0}
        trips = self.engine.trips
        durations = [trip.arrival - trip.depart for trip in trips]
        return {
            "trips": len(trips),
            "mean_trip_s": round(sum(durations) / len(durations), 1),
            "max_trip_s": round(max(durations), 1),
            "mean_wait_s": round(sum(t.wait_s for t in trips) / len(trips), 1),
            "mean_stops": round(sum(t.stops for t in trips) / len(trips), 2),
        }

    def emergency_trips(self) -> list[dict[str, Any]]:
        """Every completed emergency-vehicle trip: travel time and stops."""
        if self.engine is None:
            return []
        return [
            {
                "vehicle_id": t.vehicle_id,
                "type": t.type_id,
                "depart_s": round(t.depart, 1),
                "travel_time_s": round(t.arrival - t.depart, 1),
                "wait_s": round(t.wait_s, 1),
                "stops": t.stops,
                "route": list(t.route),
            }
            for t in self.engine.trips
            if t.type_id.startswith("emergency")
        ]


def _describe_state(state: str) -> str:
    if not state:
        return "unknown"
    if all(char == "r" for char in state):
        return "all red"
    if "y" in state and not any(char in "gG" for char in state):
        return "yellow clearance"
    greens = sum(1 for char in state if char in "gG")
    return f"{greens} green link(s)"


def network_path(settings: Settings) -> Path:
    return settings.network_file()
