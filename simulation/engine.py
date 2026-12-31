"""AEMTIS traffic engine: a microscopic simulation of the Nagpur corridor.

It is deliberately small and readable, and it models exactly what the
controller needs to be tested against:

Vehicles
    Each vehicle has a type (car, motorcycle, auto-rickshaw, bus, truck,
    ambulance, fire engine) with length, minimum gap, maximum speed,
    acceleration, deceleration, reaction time and driver imperfection, plus
    an individual desired-speed factor.

Car following
    The Krauss model (Krauss 1998): each step a vehicle drives at
    the lowest of its desired speed, ``v + a*dt``, and the safe speed
    ``v_l + (g - v_l*tau) / ((v + v_l)/(2b) + tau)`` behind its leader at
    gap ``g`` -- then loses a random fraction of ``sigma*a*dt`` (dawdling).
    The leader can be a vehicle on the same lane, on the path through the
    junction, or on the next lane, or a stop line.

Signals
    Every link (lane -> edge through a junction) has an index into its
    junction's state string, exactly as before: ``G`` go, ``g`` go after
    yielding, ``y`` stop unless too close to stop, ``r`` stop.  A vehicle
    only enters the junction when there is room for it beyond (no blocking
    the box).

Yielding (``g``)
    India drives on the left, so the right turn crosses oncoming traffic.
    A right-turning vehicle waits at the stop line until no oncoming vehicle
    is within four seconds of the junction or crossing it.

Lanes
    A vehicle picks its lane when it enters an edge: one that leads to its
    next edge, not blocked by an incident, and least occupied.  Its path
    through the junction lands it on that lane, so it never needs to change
    lanes mid-link.

Demand
    Arrivals on every flow are a Poisson process at the flow's rate, with
    types drawn from the scenario's vehicle mix, using the run's random
    seed.  A vehicle that cannot enter because the first lane is full waits
    and enters as soon as there is room.

Incidents
    ``hold_lane`` puts a stationary obstruction a few metres before the stop
    line: traffic behind it queues for real, traffic in front clears.

The engine runs in sub-steps (``dt``, 0.5 s by default) inside each
control step (1 s), and publishes a frame of vehicle positions after every
sub-step for the map window.
"""

from __future__ import annotations

import random
import threading
import time as _wallclock
from dataclasses import dataclass
from typing import Any, Iterable

from simulation.network import Lane, Link, Network, Polyline

#: Speed below which a vehicle counts as queued (m/s).
QUEUE_SPEED = 1.4
#: Speed below which a vehicle counts as stopped / waiting (m/s).
WAIT_SPEED = 0.1
#: Seconds after the last frame() call that frames keep being built.
FRAME_INTEREST_S = 5.0
#: A vehicle standing this long (not at a blocked lane) is removed.
TIME_TO_TELEPORT_S = 300.0
#: Turning speed limits through a junction (m/s).
TURN_SPEED = {"l": 6.5, "r": 6.0, "s": 99.0}
#: Gap acceptance for a yielding turn: oncoming vehicles closer than this
#: many seconds to the junction block the turn.
CRITICAL_GAP_S = 4.0
#: The incident obstruction sits this far before the stop line.
BLOCK_SETBACK_M = 12.0
#: Squeezing past an obstruction: a vehicle stopped within this distance of
#: it may move into an open lane of the same road, at most one vehicle per
#: blocked lane every PASS_INTERVAL_S (the slow, give-and-take merge seen
#: around an accident).
PASS_REACH_M = 30.0
PASS_INTERVAL_S = 2.5

OPPOSITE = {"NORTH": "SOUTH", "SOUTH": "NORTH", "EAST": "WEST", "WEST": "EAST"}


@dataclass
class VehicleType:
    type_id: str
    length: float
    min_gap: float
    max_speed: float
    accel: float
    decel: float
    sigma: float
    tau: float = 1.0
    speed_factor: float = 1.0
    vclass: str = "passenger"
    colour: tuple[float, float, float] = (0.8, 0.8, 0.2)
    #: Bounds each vehicle's own length / desired speed is drawn from.
    length_range: tuple[float, float] | None = None
    speed_range: tuple[float, float] | None = None

    @classmethod
    def from_attributes(cls, type_id: str, attrs: dict[str, str]) -> "VehicleType":
        colour = tuple(float(c) for c in str(attrs.get("color", "0.8,0.8,0.2")).split(","))

        def bounds(key: str) -> tuple[float, float] | None:
            raw = attrs.get(key)
            if not raw:
                return None
            low, high = (float(v) for v in str(raw).split(","))
            return (min(low, high), max(low, high))

        return cls(
            type_id=type_id,
            length=float(attrs.get("length", 4.5)),
            min_gap=float(attrs.get("minGap", 2.5)),
            max_speed=float(attrs.get("maxSpeed", 13.9)),
            accel=float(attrs.get("accel", 2.6)),
            decel=float(attrs.get("decel", 4.5)),
            sigma=float(attrs.get("sigma", 0.5)),
            tau=float(attrs.get("tau", 1.0)),
            speed_factor=float(attrs.get("speedFactor", 1.0)),
            length_range=bounds("lengthRange"),
            speed_range=bounds("speedRange"),
            vclass=str(attrs.get("vClass", "passenger")),
            colour=colour,  # type: ignore[arg-type]
        )


# eq=False: a vehicle is itself, not its field values.  Lanes hold lists of
# vehicles and use index()/remove(); identity comparison makes those exact
# and several times faster than comparing every field.
@dataclass(eq=False)
class Vehicle:
    vehicle_id: str
    vtype: VehicleType
    route: list[str]
    #: Index into ``route`` of the edge the vehicle is on (or leaving).
    route_index: int = 0
    lane: Lane | None = None
    #: In a junction: the link and the lane index it will land on.
    link: Link | None = None
    path: Polyline | None = None
    target_lane: int = 0
    #: Distance of the vehicle's *front* along its lane or path.
    pos: float = 0.0
    speed: float = 0.0
    waiting: float = 0.0
    depart_time: float = 0.0
    individual_factor: float = 1.0
    #: Whole-trip totals: seconds spent stopped, and how many times it
    #: came to a stop.
    total_wait: float = 0.0
    stops: int = 0
    #: This vehicle's own length and top desired speed (drawn from its
    #: class's bounds); None: the class value.
    own_length: float | None = None
    own_max_speed: float | None = None

    @property
    def length(self) -> float:
        return self.own_length if self.own_length is not None else self.vtype.length

    @property
    def max_speed(self) -> float:
        return self.own_max_speed if self.own_max_speed is not None else self.vtype.max_speed

    @property
    def is_emergency(self) -> bool:
        return self.vtype.type_id.startswith("emergency")

    def next_edge(self) -> str | None:
        if self.route_index + 1 < len(self.route):
            return self.route[self.route_index + 1]
        return None


@dataclass
class Flow:
    """A stream of vehicles on one route, at an hourly rate, for a period.

    Everything except the route can change mid-run (live demand): the rate,
    the vehicle mix, the desired-speed distribution and how strongly
    arrivals bunch into platoons.
    """

    flow_id: str
    route: list[str]
    begin: float
    end: float
    rate_veh_h: float
    next_at: float | None = None
    #: Desired-speed factor of each vehicle ~ N(mean, sd), clipped to 2 sd.
    speed_mean: float = 1.0
    speed_sd: float = 0.1
    #: Mean vehicles per arrival event.  1.0 is plain Poisson arrivals;
    #: above 1 the same hourly volume arrives in bunches, as it does
    #: downstream of another signal.
    platoon_mean: float = 1.0
    #: Vehicle-type shares for this flow; None uses the engine's mix.
    mix: dict[str, float] | None = None

    def event_rate_per_s(self) -> float:
        return self.rate_veh_h / 3600.0 / max(1.0, self.platoon_mean)


@dataclass
class Frame:
    """What the map draws: one immutable snapshot of positions."""

    sim_time: float
    #: (id, x, y, heading, type_id, speed, length, emergency)
    vehicles: list[tuple[str, float, float, float, str, float, float, bool]]
    signals: dict[str, str]
    blocked: dict[str, float]


@dataclass
class TripRecord:
    vehicle_id: str
    type_id: str
    depart: float
    arrival: float
    route_length: float
    wait_s: float = 0.0
    stops: int = 0
    route: tuple[str, ...] = ()


class Engine:
    """The simulation state and its time step."""

    def __init__(
        self,
        network: Network,
        vehicle_types: dict[str, dict[str, str]],
        *,
        seed: int,
        dt: float = 0.5,
        vehicle_mix: dict[str, float] | None = None,
    ):
        self.network = network
        self.dt = float(dt)
        self.rng = random.Random(seed)
        self.seed = seed
        self.base_types = {
            type_id: VehicleType.from_attributes(type_id, attrs)
            for type_id, attrs in vehicle_types.items()
        }
        #: Live types (weather changes these, never the base).
        self.types = {
            type_id: VehicleType(**vars(vt)) for type_id, vt in self.base_types.items()
        }
        self.vehicle_mix = {
            key: float(value)
            for key, value in (vehicle_mix or {"car": 1.0}).items()
            if key in self.types and float(value) > 0
        } or {"car": 1.0}

        self.time = 0.0
        self.vehicles: dict[str, Vehicle] = {}
        #: lane_id -> vehicles on it, ordered by position (rear-most first).
        self.on_lane: dict[str, list[Vehicle]] = {lane_id: [] for lane_id in network.lanes}
        #: (junction_id, link index) -> vehicles on the link's paths.
        self.on_link: dict[tuple[str, int], list[Vehicle]] = {
            (link.junction_id, link.index): [] for link in network.links.values()
        }
        self.signals: dict[str, str] = {
            junction_id: (junction.program[0]["state"] if junction.program else "r" * junction.link_count)
            for junction_id, junction in network.junctions.items()
        }
        self.blocked: dict[str, float] = {}
        self._last_pass: dict[str, float] = {}
        self.passed_obstruction = 0
        #: Of those, how many had to change their route to get out.
        self.diverted = 0
        self.flows: list[Flow] = []
        self.pending: list[Vehicle] = []
        self._serial = 0

        self.departed_step = 0
        self.arrived_step = 0
        self.inserted_total = 0
        self.arrived_total = 0
        self.teleports = 0
        self.collisions = 0
        self.trips: list[TripRecord] = []
        self._lock = threading.Lock()
        #: Frames are built only while a map has asked for one recently.
        self._frame_wanted_until = 0.0
        self._frame = Frame(0.0, [], dict(self.signals), {})

    # -- demand -------------------------------------------------------------

    def add_flow(
        self,
        flow_id: str,
        route: list[str],
        begin: float,
        end: float,
        rate_veh_h: float,
        *,
        speed_mean: float = 1.0,
        speed_sd: float = 0.1,
        platoon_mean: float = 1.0,
        mix: dict[str, float] | None = None,
        keep_when_idle: bool = False,
    ) -> None:
        """Add a stream of arrivals.

        ``keep_when_idle`` keeps a flow whose rate is zero, so a live feed
        can raise it later.
        """
        if not route or (rate_veh_h <= 0 and not keep_when_idle):
            return
        flow = Flow(
            flow_id,
            list(route),
            float(begin),
            float(end),
            max(0.0, float(rate_veh_h)),
            speed_mean=float(speed_mean),
            speed_sd=max(0.0, float(speed_sd)),
            platoon_mean=max(1.0, float(platoon_mean)),
            mix=dict(mix) if mix else None,
        )
        if flow.rate_veh_h > 0:
            flow.next_at = flow.begin + self.rng.expovariate(flow.event_rate_per_s())
        self.flows.append(flow)

    def update_flow(
        self,
        flow_id: str,
        *,
        rate_veh_h: float | None = None,
        speed_mean: float | None = None,
        speed_sd: float | None = None,
        platoon_mean: float | None = None,
        mix: dict[str, float] | None = None,
    ) -> bool:
        """Change a flow mid-run.  Arrivals are memoryless, so a new rate
        simply reschedules the next arrival from now."""
        for flow in self.flows:
            if flow.flow_id != flow_id:
                continue
            if speed_mean is not None:
                flow.speed_mean = float(speed_mean)
            if speed_sd is not None:
                flow.speed_sd = max(0.0, float(speed_sd))
            if platoon_mean is not None:
                flow.platoon_mean = max(1.0, float(platoon_mean))
            if mix is not None:
                flow.mix = dict(mix) if mix else None
            if rate_veh_h is not None:
                rate = max(0.0, float(rate_veh_h))
                changed = abs(rate - flow.rate_veh_h) > 1e-6
                flow.rate_veh_h = rate
                if rate <= 0:
                    flow.next_at = None
                elif changed or flow.next_at is None:
                    start = max(self.time, flow.begin)
                    flow.next_at = start + self.rng.expovariate(flow.event_rate_per_s())
            return True
        return False

    def flow(self, flow_id: str) -> Flow | None:
        for flow in self.flows:
            if flow.flow_id == flow_id:
                return flow
        return None

    def set_vehicle_mix(self, mix: dict[str, float]) -> None:
        cleaned = {k: float(v) for k, v in mix.items() if k in self.types and float(v) > 0}
        if cleaned:
            self.vehicle_mix = cleaned

    def add_vehicle(
        self,
        vehicle_id: str,
        route: Iterable[str],
        type_id: str,
        depart: float | None = None,
        *,
        speed_mean: float = 1.0,
        speed_sd: float = 0.1,
    ) -> bool:
        route = [edge for edge in route if edge]
        if not route or any(edge not in self.network.edges for edge in route):
            return False
        if vehicle_id in self.vehicles or any(v.vehicle_id == vehicle_id for v in self.pending):
            return False
        vtype = self.types.get(type_id) or self.types.get("car") or next(iter(self.types.values()))
        vehicle = Vehicle(
            vehicle_id=vehicle_id,
            vtype=vtype,
            route=list(route),
            depart_time=self.time if depart is None else float(depart),
            individual_factor=self._speed_factor(speed_mean, speed_sd),
        )
        self._individualise(vehicle)
        self.pending.append(vehicle)
        return True

    def _individualise(self, vehicle: Vehicle) -> None:
        """Draw the vehicle's own length and desired speed from its class bounds."""
        vtype = vehicle.vtype
        if vtype.length_range is not None:
            vehicle.own_length = self.rng.uniform(*vtype.length_range)
        if vtype.speed_range is not None:
            vehicle.own_max_speed = self.rng.uniform(*vtype.speed_range)

    def _speed_factor(self, mean: float, sd: float) -> float:
        """An individual desired-speed factor: N(mean, sd) clipped to 2 sd.
        With the defaults (1.0, 0.1) this is 0.8-1.2, as it always was."""
        low, high = mean - 2 * sd, mean + 2 * sd
        return max(low, min(high, self.rng.gauss(mean, sd)))

    def place_vehicle(
        self,
        vehicle_id: str,
        route: list[str],
        type_id: str,
        lane_id: str,
        pos: float,
        speed: float,
        *,
        speed_mean: float = 1.0,
        speed_sd: float = 0.1,
    ) -> bool:
        """Put a vehicle directly on a lane, already driving (warm start).

        Refused if the lane is not on the route's first edge, does not lead
        to the route's next edge, or the spot overlaps another vehicle.
        """
        lane = self.network.lanes.get(lane_id)
        if lane is None or not route or lane.edge_id != route[0] or vehicle_id in self.vehicles:
            return False
        if len(route) > 1 and (lane_id, route[1]) not in self.network.links:
            return False
        vtype = self.types.get(type_id) or self.types.get("car") or next(iter(self.types.values()))
        vehicle = Vehicle(
            vehicle_id=vehicle_id,
            vtype=vtype,
            route=list(route),
            lane=lane,
            speed=max(0.0, float(speed)),
            depart_time=self.time,
            individual_factor=self._speed_factor(speed_mean, speed_sd),
        )
        self._individualise(vehicle)
        length = vehicle.length
        pos = max(length, min(lane.length - 0.5, float(pos)))
        queue = self.on_lane[lane_id]
        for other in queue:
            if not (pos <= other.pos - other.length - vtype.min_gap * 0.5
                    or pos - length >= other.pos + other.vtype.min_gap * 0.5):
                return False
        vehicle.pos = pos
        index = 0
        while index < len(queue) and queue[index].pos < pos:
            index += 1
        queue.insert(index, vehicle)
        self.vehicles[vehicle_id] = vehicle
        self.inserted_total += 1
        self.departed_step += 1
        return True

    def _spawn_from_flows(self) -> None:
        for flow in self.flows:
            while flow.next_at is not None and flow.next_at <= self.time + 1e-9:
                if flow.next_at >= flow.end:
                    flow.next_at = None
                    break
                size = 1
                if flow.platoon_mean > 1.0:
                    # Geometric platoon size with the requested mean.
                    size = 1 + int(self.rng.expovariate(1.0 / (flow.platoon_mean - 1.0)))
                for _ in range(size):
                    self._serial += 1
                    type_id = self._pick_type(flow.mix)
                    self.add_vehicle(
                        f"{flow.flow_id}.{self._serial}",
                        flow.route,
                        type_id,
                        flow.next_at,
                        speed_mean=flow.speed_mean,
                        speed_sd=flow.speed_sd,
                    )
                flow.next_at += self.rng.expovariate(flow.event_rate_per_s())

    def _pick_type(self, mix: dict[str, float] | None = None) -> str:
        weights = {
            k: v for k, v in (mix or self.vehicle_mix).items() if k in self.types and v > 0
        } or self.vehicle_mix
        total = sum(weights.values())
        pick = self.rng.uniform(0, total)
        for type_id, weight in weights.items():
            pick -= weight
            if pick <= 0:
                return type_id
        return next(iter(weights))

    def _insert_pending(self) -> None:
        if not self.pending:
            return
        waiting: list[Vehicle] = []
        for vehicle in self.pending:
            if vehicle.depart_time > self.time + 1e-9 or not self._try_insert(vehicle):
                waiting.append(vehicle)
        self.pending = waiting

    def _try_insert(self, vehicle: Vehicle) -> bool:
        edge = vehicle.route[0]
        lanes = self._candidate_lanes(edge, vehicle.next_edge(), shuffle=True)
        for lane in lanes:
            queue = self.on_lane[lane.lane_id]
            rear = queue[0] if queue else None
            room = (rear.pos - rear.length) if rear else lane.length
            if room < vehicle.length + vehicle.vtype.min_gap:
                continue
            vehicle.lane = lane
            vehicle.pos = vehicle.length
            limit = self._desired_speed(vehicle, lane.speed)
            if rear is not None:
                gap = rear.pos - rear.length - vehicle.pos - vehicle.vtype.min_gap
                limit = min(limit, self._safe_speed(vehicle, rear.speed, max(0.0, gap)))
            vehicle.speed = max(0.0, limit)
            queue.insert(0, vehicle)
            self.vehicles[vehicle.vehicle_id] = vehicle
            self.departed_step += 1
            self.inserted_total += 1
            return True
        return False

    def _candidate_lanes(
        self, edge_id: str, next_edge: str | None, *, shuffle: bool = False
    ) -> list[Lane]:
        """Usable lanes, best first: reachable, unblocked, least occupied."""
        lanes = self.network.lanes_to(edge_id, next_edge) or list(self.network.edges[edge_id].lanes)
        open_lanes = [lane for lane in lanes if lane.lane_id not in self.blocked] or lanes
        return sorted(
            open_lanes,
            key=lambda lane: (
                len(self.on_lane[lane.lane_id]),
                self.rng.random() if shuffle else lane.index,
            ),
        )

    # -- control --------------------------------------------------------------

    def set_state(self, junction_id: str, state: str) -> None:
        self.signals[junction_id] = state

    def block_lane(self, lane_id: str, position: float | None = None) -> None:
        """Obstruct a lane at ``position`` metres along it (default: just
        before the stop line)."""
        lane = self.network.lanes.get(lane_id)
        if lane is not None:
            where = lane.length - BLOCK_SETBACK_M if position is None else float(position)
            self.blocked[lane_id] = max(1.0, min(lane.length - 1.0, where))

    def unblock_lane(self, lane_id: str) -> None:
        self.blocked.pop(lane_id, None)

    # -- the step -------------------------------------------------------------

    def step(self) -> None:
        """Advance one sub-step of ``dt`` seconds."""
        dt = self.dt
        self.time += dt
        self._spawn_from_flows()
        self._insert_pending()

        # Decide every speed from the same instant, then move everyone.
        decisions: list[tuple[Vehicle, float]] = []
        for vehicle in list(self.vehicles.values()):
            decisions.append((vehicle, self._next_speed(vehicle)))

        for vehicle, speed in decisions:
            if speed < WAIT_SPEED:
                if vehicle.speed >= WAIT_SPEED:
                    vehicle.stops += 1
                vehicle.total_wait += dt
            vehicle.speed = speed
            vehicle.waiting = vehicle.waiting + dt if speed < WAIT_SPEED else 0.0
            self._advance(vehicle, speed * dt)

        self._pass_obstructions()
        self._teleport_stuck()
        self._publish()

    def _desired_speed(self, vehicle: Vehicle, road_speed: float) -> float:
        vt = vehicle.vtype
        return min(vehicle.max_speed, road_speed * vt.speed_factor * vehicle.individual_factor)

    @staticmethod
    def _safe_speed(vehicle: Vehicle, leader_speed: float, gap: float) -> float:
        vt = vehicle.vtype
        b = max(0.5, vt.decel)
        tau = max(0.2, vt.tau)
        gap = max(0.0, gap)
        return leader_speed + (gap - leader_speed * tau) / ((vehicle.speed + leader_speed) / (2 * b) + tau)

    def _next_speed(self, vehicle: Vehicle) -> float:
        vt = vehicle.vtype
        if vehicle.lane is not None:
            limit = vehicle.lane.speed
        else:
            limit = min(
                self.network.edges[vehicle.link.to_edge].speed,
                TURN_SPEED.get(vehicle.link.direction, 99.0),
            )
        desired = self._desired_speed(vehicle, limit)
        speed = min(desired, vehicle.speed + vt.accel * self.dt)

        for leader_speed, gap in self._constraints(vehicle):
            speed = min(speed, self._safe_speed(vehicle, leader_speed, gap))

        if speed > 0 and vt.sigma > 0:
            speed -= vt.sigma * vt.accel * self.dt * self.rng.random()
        # Never brake harder than physically possible (emergency decel 2x).
        speed = max(speed, vehicle.speed - 2.0 * vt.decel * self.dt)
        return max(0.0, speed)

    # -- what lies ahead --------------------------------------------------

    def _constraints(self, vehicle: Vehicle) -> list[tuple[float, float]]:
        """(leader speed, gap) pairs the vehicle must be able to stop for."""
        out: list[tuple[float, float]] = []
        gap_margin = vehicle.vtype.min_gap

        if vehicle.lane is None:
            # In the junction: anyone merging into the same lane who is
            # closer to it -- on this path or another -- then the rear of
            # the target lane.
            path_length = vehicle.path.length
            remaining = path_length - vehicle.pos
            for other, other_remaining in self._merging(vehicle.link.to_edge, vehicle.target_lane):
                if other is vehicle or not self._ahead_at_merge(other, other_remaining, vehicle, remaining):
                    continue
                out.append((other.speed, remaining - other_remaining - other.length - gap_margin))
            target = self.network.edges[vehicle.link.to_edge].lanes[vehicle.target_lane]
            rear = self._rear(target.lane_id)
            if rear is not None:
                out.append((rear.speed, path_length - vehicle.pos + rear.pos - rear.length - gap_margin))
            return out

        lane = vehicle.lane
        queue = self.on_lane[lane.lane_id]
        index = queue.index(vehicle)
        if index + 1 < len(queue):
            leader = queue[index + 1]
            out.append((leader.speed, leader.pos - leader.length - vehicle.pos - gap_margin))

        block = self.blocked.get(lane.lane_id)
        if block is not None and vehicle.pos <= block + 0.5:
            out.append((0.0, block - vehicle.pos - 0.5))

        if index + 1 < len(queue):
            return out  # the vehicle ahead on this lane shields everything further

        to_stop = lane.length - vehicle.pos
        next_edge = vehicle.next_edge()
        if next_edge is None:
            return out  # leaves the network at the end of this lane

        link = self.network.links.get((lane.lane_id, next_edge))
        if link is None:
            out.append((0.0, to_stop - 0.3))
            return out

        if to_stop > 120.0:
            return out

        if not self._may_enter(vehicle, link, to_stop):
            out.append((0.0, to_stop - 0.3))
            return out

        # Allowed through: follow whatever is ahead in the junction -- on
        # this path or merging from another -- and beyond.
        target_index = self._choose_target(vehicle, link)
        remaining = to_stop + link.paths[target_index].length
        for other, other_remaining in self._merging(link.to_edge, target_index):
            if other_remaining < remaining:
                out.append((other.speed, remaining - other_remaining - other.length - gap_margin))
        target = self.network.edges[link.to_edge].lanes[target_index]
        rear = self._rear(target.lane_id)
        if rear is not None:
            out.append(
                (rear.speed, to_stop + link.paths[target_index].length + rear.pos - rear.length - gap_margin)
            )
        return out

    def _merging(self, to_edge: str, target_lane: int):
        """Vehicles in any junction path that will land on this lane, with
        their remaining distance to it."""
        for vehicles in self.on_link.values():
            for other in vehicles:
                if other.link.to_edge == to_edge and other.target_lane == target_lane:
                    yield other, other.path.length - other.pos

    @staticmethod
    def _ahead_at_merge(other: Vehicle, other_remaining: float, vehicle: Vehicle, remaining: float) -> bool:
        if abs(other_remaining - remaining) > 1e-6:
            return other_remaining < remaining
        return other.vehicle_id < vehicle.vehicle_id  # a stable tie-break

    # -- squeezing past an obstruction ----------------------------------------

    def _pass_obstructions(self) -> None:
        """Let vehicles stuck behind a blocked lane merge into an open one.

        Only the vehicle nearest the obstruction tries, only when it is
        (almost) stopped, and only into a gap that is safe for both it and
        whoever is behind in the target lane.  If its next road cannot be
        reached from the open lane it is rerouted to its destination when
        possible; otherwise it waits.
        """
        for lane_id, block in list(self.blocked.items()):
            if self.time - self._last_pass.get(lane_id, -1e9) < PASS_INTERVAL_S:
                continue
            queue = self.on_lane.get(lane_id) or []
            behind = [v for v in queue if v.pos <= block + 0.5]
            if not behind:
                continue
            vehicle = behind[-1]
            if vehicle.speed > 1.0 or block - vehicle.pos > PASS_REACH_M:
                continue
            lane = vehicle.lane
            edge = self.network.edges[lane.edge_id]
            for other in sorted(edge.lanes, key=lambda candidate: abs(candidate.index - lane.index)):
                if other.lane_id == lane_id or other.lane_id in self.blocked or abs(other.index - lane.index) != 1:
                    continue
                route = self._route_from(vehicle, other)
                if route is None or not self._gap_for(vehicle, other):
                    continue
                queue.remove(vehicle)
                target = self.on_lane[other.lane_id]
                index = 0
                while index < len(target) and target[index].pos < vehicle.pos:
                    index += 1
                target.insert(index, vehicle)
                vehicle.lane = other
                vehicle.route = route
                vehicle.waiting = 0.0
                self._last_pass[lane_id] = self.time
                self.passed_obstruction += 1
                break

    def _gap_for(self, vehicle: Vehicle, lane: Lane) -> bool:
        need = vehicle.vtype.min_gap
        for other in self.on_lane[lane.lane_id]:
            if other.pos >= vehicle.pos:
                if other.pos - other.length - vehicle.pos < need:
                    return False
            else:
                # A zipper merge: the vehicle behind gives way, braking
                # moderately (well within its comfortable deceleration).
                if vehicle.pos - vehicle.length - other.pos < other.vtype.min_gap + 0.6 * other.speed:
                    return False
        return True

    def _route_from(self, vehicle: Vehicle, lane: Lane) -> list[str] | None:
        """The vehicle's route if it continues from ``lane``; rerouted to the
        same destination when its next road is not reachable from there."""
        route = vehicle.route
        nxt = vehicle.next_edge()
        if nxt is None or (lane.lane_id, nxt) in self.network.links:
            return route
        destination = route[-1]
        here = route[: vehicle.route_index + 1]
        starts = [to_edge for (from_lane, to_edge) in self.network.links if from_lane == lane.lane_id]
        best: list[str] | None = None
        for start in starts:
            path = self._shortest_edges(start, destination)
            if path is not None and (best is None or len(path) < len(best)):
                best = path
        if best is None:
            # The destination is out of reach from the open lane (a turn
            # only the blocked lane serves): the driver diverts and leaves
            # by the nearest way out, as drivers do around an accident.
            for start in sorted(starts):
                path = self._shortest_edges(start, None)
                if path is not None and (best is None or len(path) < len(best)):
                    best = path
            if best is not None:
                self.diverted += 1
        return here + best if best is not None else None

    def _shortest_edges(self, start: str, destination: str | None) -> list[str] | None:
        """Fewest edges from ``start`` to ``destination``, or to any edge
        leaving the network when ``destination`` is None."""
        from collections import deque

        successors: dict[str, set[str]] = getattr(self, "_successors", {})
        if not successors:
            for (from_lane, to_edge) in self.network.links:
                successors.setdefault(self.network.lanes[from_lane].edge_id, set()).add(to_edge)
            self._successors = successors
        previous = {start: None}
        todo = deque([start])
        while todo:
            edge = todo.popleft()
            if edge == destination or (destination is None and not successors.get(edge)):
                path = []
                while edge is not None:
                    path.append(edge)
                    edge = previous[edge]
                return path[::-1]
            for nxt in sorted(successors.get(edge, ())):
                if nxt not in previous:
                    previous[nxt] = edge
                    todo.append(nxt)
        return None

    def _rear(self, lane_id: str) -> Vehicle | None:
        queue = self.on_lane.get(lane_id)
        return queue[0] if queue else None

    def _signal(self, link: Link) -> str:
        state = self.signals.get(link.junction_id, "")
        return state[link.index] if 0 <= link.index < len(state) else "r"

    def _may_enter(self, vehicle: Vehicle, link: Link, to_stop: float) -> bool:
        colour = self._signal(link)
        if colour in "rs":
            return False
        if colour == "y":
            # Stop if it can do so comfortably; otherwise clear the junction.
            stopping = vehicle.speed * vehicle.speed / (2 * max(0.5, vehicle.vtype.decel))
            if to_stop > stopping + 0.5:
                return False
        if colour == "g" and to_stop < 25.0 and not self._gap_accepted(link):
            return False
        return self._room_beyond(vehicle, link)

    def _room_beyond(self, vehicle: Vehicle, link: Link) -> bool:
        """No blocking the box: enter only if the exit lane has room."""
        needed = vehicle.length + vehicle.vtype.min_gap
        for target in self.network.edges[link.to_edge].lanes:
            queue = self.on_lane[target.lane_id]
            space = (queue[0].pos - queue[0].length) if queue else target.length
            for item in self.on_link.values():
                for other in item:
                    if other.link.to_edge == link.to_edge and other.target_lane == target.index:
                        space -= other.length + other.vtype.min_gap
            if space >= needed or space >= target.length * 0.9:
                return True
        return False

    def _gap_accepted(self, link: Link) -> bool:
        """A yielding (``g``) turn: is the oncoming stream clear?"""
        junction = self.network.junctions[link.junction_id]
        opposing = OPPOSITE.get(link.approach)
        if not opposing:
            return True
        for other_link in self.network.links_by_junction[link.junction_id]:
            if other_link.approach != opposing or other_link.direction == "r":
                continue
            # Someone already crossing from the opposing side.
            if self.on_link[(other_link.junction_id, other_link.index)]:
                return False
        for lane_id, approach in junction.lane_approach.items():
            if approach != opposing:
                continue
            lane = self.network.lanes[lane_id]
            queue = self.on_lane[lane_id]
            if not queue:
                continue
            front = queue[-1]
            next_edge = front.next_edge()
            front_link = self.network.links.get((lane_id, next_edge)) if next_edge else None
            if front_link is None or front_link.direction == "r":
                continue
            if self._signal(front_link) not in "Gg":
                continue
            distance = lane.length - front.pos
            if distance / max(front.speed, 0.5) < CRITICAL_GAP_S and front.speed > 0.5:
                return False
            if distance < 3.0:
                return False
        return True

    def _choose_target(self, vehicle: Vehicle, link: Link) -> int:
        """The lane of the next edge to land on: one that leads onwards."""
        if vehicle.link is link:
            return vehicle.target_lane
        onward = vehicle.route[vehicle.route_index + 2] if vehicle.route_index + 2 < len(vehicle.route) else None
        lanes = self._candidate_lanes(link.to_edge, onward)
        if not lanes:
            return link.to_lane_index
        return lanes[0].index

    # -- moving -----------------------------------------------------------

    def _advance(self, vehicle: Vehicle, distance: float) -> None:
        if distance <= 0:
            return
        vehicle.pos += distance

        while True:
            if vehicle.lane is not None:
                lane = vehicle.lane
                if vehicle.pos <= lane.length:
                    self._resort(lane.lane_id, vehicle)
                    return
                overflow = vehicle.pos - lane.length
                next_edge = vehicle.next_edge()
                self.on_lane[lane.lane_id].remove(vehicle)
                if next_edge is None:
                    self._arrive(vehicle)
                    return
                link = self.network.links.get((lane.lane_id, next_edge))
                if link is None:
                    # Should not happen: lanes are chosen to reach the next
                    # edge.  Put the vehicle back at the stop line.
                    vehicle.pos = lane.length
                    self.on_lane[lane.lane_id].append(vehicle)
                    vehicle.speed = 0.0
                    return
                vehicle.target_lane = self._choose_target(vehicle, link)
                vehicle.link = link
                vehicle.path = link.paths[vehicle.target_lane]
                vehicle.lane = None
                vehicle.pos = overflow
                self.on_link[(link.junction_id, link.index)].append(vehicle)
                continue

            # In the junction.
            if vehicle.pos <= vehicle.path.length:
                return
            overflow = vehicle.pos - vehicle.path.length
            link = vehicle.link
            target = self.network.edges[link.to_edge].lanes[vehicle.target_lane]
            queue = self.on_lane[target.lane_id]
            rear = queue[0] if queue else None
            if rear is not None:
                room = rear.pos - rear.length - 0.1
                if room <= 0.01:
                    # The last vehicle's tail is still at the lane start:
                    # wait at the end of the junction path, never overlap.
                    vehicle.pos = vehicle.path.length
                    vehicle.speed = 0.0
                    return
                overflow = min(overflow, room)
            self.on_link[(link.junction_id, link.index)].remove(vehicle)
            vehicle.route_index += 1
            vehicle.link = None
            vehicle.path = None
            vehicle.lane = target
            vehicle.pos = max(overflow, 0.01)
            queue.insert(0, vehicle)
            self._resort(target.lane_id, vehicle)
            # A vehicle landing on its final lane may pass the end at once.
            if vehicle.pos > target.length:
                continue
            return

    def _resort(self, lane_id: str, vehicle: Vehicle) -> None:
        queue = self.on_lane[lane_id]
        index = queue.index(vehicle)
        while index + 1 < len(queue) and queue[index + 1].pos < vehicle.pos:
            # Overtaking on a single lane cannot happen in this model; if a
            # rounding error lets it, hold the follower behind its leader.
            leader = queue[index + 1]
            vehicle.pos = max(0.0, leader.pos - leader.length - 0.1)
            vehicle.speed = min(vehicle.speed, leader.speed)
            self.collisions += 1
            break

    def _arrive(self, vehicle: Vehicle) -> None:
        self.vehicles.pop(vehicle.vehicle_id, None)
        self.arrived_step += 1
        self.arrived_total += 1
        length = sum(self.network.lanes_to(edge, None)[0].length for edge in vehicle.route)
        self.trips.append(
            TripRecord(vehicle.vehicle_id, vehicle.vtype.type_id, vehicle.depart_time, self.time, length,
                       wait_s=vehicle.total_wait, stops=vehicle.stops, route=tuple(vehicle.route))
        )
        if len(self.trips) > 20000:
            del self.trips[:10000]

    def _teleport_stuck(self) -> None:
        for vehicle in list(self.vehicles.values()):
            if vehicle.waiting <= TIME_TO_TELEPORT_S:
                continue
            if vehicle.lane is not None and vehicle.lane.lane_id in self.blocked:
                continue  # stuck behind an incident is the point of the incident
            if vehicle.lane is not None:
                self.on_lane[vehicle.lane.lane_id].remove(vehicle)
            elif vehicle.link is not None:
                self.on_link[(vehicle.link.junction_id, vehicle.link.index)].remove(vehicle)
            self.vehicles.pop(vehicle.vehicle_id, None)
            self.teleports += 1


    # -- weather ------------------------------------------------------------

    def apply_weather(self, effect: Any) -> int:
        updated = 0
        for type_id, base in self.base_types.items():
            live = self.types[type_id]
            live.speed_factor = base.speed_factor * float(effect.speed_factor)
            live.accel = base.accel * float(effect.accel_factor)
            live.decel = base.decel * float(effect.decel_factor)
            live.tau = base.tau * float(effect.tau_factor)
            live.sigma = min(1.0, base.sigma + float(effect.sigma_add))
            live.min_gap = base.min_gap * float(effect.min_gap_factor)
            updated += 1
        return updated

    # -- views ----------------------------------------------------------------

    def vehicle_lane_id(self, vehicle: Vehicle) -> str:
        if vehicle.lane is not None:
            return vehicle.lane.lane_id
        if vehicle.link is not None:
            return f":{vehicle.link.junction_id}_{vehicle.link.index}"
        return ""

    def position(self, vehicle: Vehicle) -> tuple[float, float, float]:
        shape = vehicle.lane.shape if vehicle.lane is not None else vehicle.path
        x, y, heading = shape.at(vehicle.pos - vehicle.length / 2)
        return x, y, heading

    def publish_now(self) -> None:
        """Publish a frame of the current state even if no map asked lately
        (the final frame of a run, with its all-red signals)."""
        self._frame_wanted_until = max(self._frame_wanted_until, _wallclock.monotonic() + 1.0)
        self._publish()

    def _publish(self) -> None:
        # Frames are for the map window.  Nobody has asked for one in the
        # last few seconds (headless runs, evaluations): skip the work.
        if _wallclock.monotonic() > self._frame_wanted_until:
            return
        items = []
        for vehicle in self.vehicles.values():
            x, y, heading = self.position(vehicle)
            items.append(
                (
                    vehicle.vehicle_id,
                    x,
                    y,
                    heading,
                    vehicle.vtype.type_id,
                    vehicle.speed,
                    vehicle.length,
                    vehicle.is_emergency,
                )
            )
        frame = Frame(self.time, items, dict(self.signals), dict(self.blocked))
        with self._lock:
            self._frame = frame

    def frame(self) -> Frame:
        with self._lock:
            self._frame_wanted_until = _wallclock.monotonic() + FRAME_INTEREST_S
            return self._frame
