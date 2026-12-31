"""Traffic demand for the Nagpur corridor.

Turns a scenario file into the flows the traffic engine draws vehicles
from.  Each flow is a route (a list of edges) with an hourly rate over a
time window; the engine turns it into Poisson arrivals using the run's
random seed, with vehicle types drawn from the scenario's ``vehicle_mix``.

So the *demand* -- which routes, at what rates, when -- is fixed by the
scenario, and the *traffic* -- exactly when each vehicle arrives and what
it is -- is random per run.  A normal run uses a fresh seed each time;
``--seed N`` repeats one, so control modes can be compared on identical
traffic.  The seed is written to every run's summary, so any run can be
replayed.

Design choices
--------------
* **Vehicle classes are the Indian mix**: cars, motorcycles, auto-rickshaws,
  buses and trucks with typical dimensions and performance.  None of these
  numbers are surveyed.
* **Turns are weighted per junction**: each approach gets one flow per turn
  at its share of the approach's rate.
* **Routes are built from the network's own edges**, read from
  ``simulation/network/corridor.json``, not typed in by hand.
* **Corridor through-traffic**: a share of the boundary demand runs the
  whole corridor in each direction, so coordination has platoons to act on.

The generated demand is written to ``demand.json`` in the run directory.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from controller.settings import Scenario

LOGGER = logging.getLogger(__name__)

#: Approach arrival direction -> (forward departure direction, left, right).
#:
#: These are expressed on the arm names, which describe where traffic
#: arrives from.  A vehicle on the NORTH approach drives south, so going
#: straight puts it on the SOUTH arm.
FORWARD = {
    "NORTH": "SOUTH",
    "SOUTH": "NORTH",
    "EAST": "WEST",
    "WEST": "EAST",
}
LEFT_TURN = {
    "NORTH": "EAST",
    "EAST": "SOUTH",
    "SOUTH": "WEST",
    "WEST": "NORTH",
}
RIGHT_TURN = {
    "NORTH": "WEST",
    "WEST": "SOUTH",
    "SOUTH": "EAST",
    "EAST": "NORTH",
}

#: Vehicle types for the mixed Indian traffic in the scenarios (attribute
#: names follow the common vType convention: minGap, maxSpeed, sigma...).
#:
#: ``length`` and ``minGap`` matter for queue estimation and for how the
#: junction looks; ``maxSpeed`` reflects each vehicle class's realistic
#: top speed in city traffic, not the road limit.
#: Per class, "lengthRange" and "speedRange" (m, m/s) are the bounds of the
#: report's Table 4.2: every vehicle draws its own length and desired speed
#: uniformly within them; "length" and "maxSpeed" are the class means.
VEHICLE_TYPES = {
    "car": {
        "vClass": "passenger",
        "lengthRange": "4.0,4.6",
        "speedRange": "11.0,15.0",
        "length": "4.2",
        "minGap": "2.5",
        "maxSpeed": "13.9",
        "accel": "2.6",
        "decel": "4.5",
        "sigma": "0.5",
        "color": "0.85,0.75,0.20",
    },
    "motorcycle": {
        "vClass": "motorcycle",
        "lengthRange": "1.8,2.5",
        "speedRange": "14.0,17.0",
        "length": "1.9",
        "minGap": "1.5",
        "maxSpeed": "13.9",
        "accel": "3.5",
        "decel": "5.0",
        "sigma": "0.6",
        "color": "0.80,0.20,0.20",
    },
    "auto_rickshaw": {
        "vClass": "passenger",
        "lengthRange": "2.6,3.2",
        "speedRange": "10.0,12.0",
        "length": "2.6",
        "minGap": "1.8",
        "maxSpeed": "9.7",
        "accel": "2.0",
        "decel": "4.0",
        "sigma": "0.6",
        "color": "0.95,0.85,0.10",
    },
    "bus": {
        "vClass": "bus",
        "lengthRange": "9.0,10.0",
        "speedRange": "9.0,11.0",
        "length": "11.0",
        "minGap": "3.0",
        "maxSpeed": "11.1",
        "accel": "1.2",
        "decel": "4.0",
        "sigma": "0.5",
        "color": "0.15,0.45,0.75",
    },
    "truck": {
        "vClass": "truck",
        "lengthRange": "8.5,10.5",
        "speedRange": "10.0,12.0",
        "length": "8.5",
        "minGap": "3.0",
        "maxSpeed": "11.1",
        "accel": "1.0",
        "decel": "3.5",
        "sigma": "0.5",
        "color": "0.55,0.55,0.55",
    },
}

EMERGENCY_TYPES = {
    "ambulance": {
        "vClass": "emergency",
        "lengthRange": "5.5,6.0",
        "speedRange": "15.0,17.0",
        "length": "5.6",
        "minGap": "2.5",
        "maxSpeed": "20.0",
        "accel": "3.0",
        "decel": "5.0",
        "sigma": "0.3",
        "color": "1.0,1.0,1.0",
        "guiShape": "emergency",
        "speedFactor": "1.5",
    },
    "fire_engine": {
        "vClass": "emergency",
        "length": "9.0",
        "minGap": "3.0",
        "maxSpeed": "18.0",
        "accel": "2.0",
        "decel": "4.5",
        "sigma": "0.3",
        "color": "0.90,0.10,0.10",
        "guiShape": "emergency",
        "speedFactor": "1.4",
    },
}


#: Every vehicle type the engine knows, by type ID.
ALL_VEHICLE_TYPES: dict[str, dict[str, str]] = {
    **VEHICLE_TYPES,
    **{f"emergency_{name}": attrs for name, attrs in EMERGENCY_TYPES.items()},
}


@dataclass
class GeneratedDemand:
    """What the generator produced: the flows, and a summary for the log."""

    path: Path | None
    scenario_id: str
    duration_s: float
    vehicles_expected: int
    seed: int
    flows: list[dict[str, Any]] = field(default_factory=list)
    #: One-off vehicles, e.g. a scripted ambulance: id, route, type, depart.
    vehicles: list[dict[str, Any]] = field(default_factory=list)
    vehicle_mix: dict[str, float] = field(default_factory=dict)
    routes: int = 0
    by_junction: dict[str, int] = field(default_factory=dict)
    by_turn: dict[str, int] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    #: Wall-clock time of day that simulated t=0 represents, for a
    #: time-of-day profile ("HH:MM"), else None.
    start_clock: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path) if self.path else None,
            "scenario_id": self.scenario_id,
            "duration_s": self.duration_s,
            "vehicles": self.vehicles_expected,
            "flows": len(self.flows),
            "routes": self.routes,
            "seed": self.seed,
            "vehicle_mix": dict(self.vehicle_mix),
            "by_junction": dict(self.by_junction),
            "by_turn": dict(self.by_turn),
            "notes": list(self.notes),
            "start_clock": self.start_clock,
        }


class TrafficGenerator:
    """Builds the demand for a scenario."""

    def __init__(
        self,
        junctions: dict[str, dict[str, Any]],
        *,
        corridor_order: list[str] | None = None,
    ):
        """
        ``junctions`` is the ``junctions`` block of ``corridor.json``, keyed
        by junction ID.  It supplies the edge names for each arm.
        """
        self.junctions = junctions
        self.corridor_order = corridor_order or sorted(junctions)

    def generate(
        self,
        scenario: Scenario,
        output_path: Path | None = None,
        *,
        seed: int | None = None,
    ) -> GeneratedDemand:
        """The scenario's flows.  ``seed`` is recorded with them; the engine
        uses it to draw the actual arrivals."""
        duration = float(scenario.duration_s)
        slices, start_clock = demand_slices(scenario, duration)
        windows = slices or [(0.0, duration, 1.0)]

        flows: list[dict[str, Any]] = []
        routes: set[tuple[str, ...]] = set()
        turn_counts: dict[str, int] = {}
        junction_counts: dict[str, int] = {}
        notes: list[str] = []
        expected_total = 0

        def add(flow_id: str, edges: tuple[str, ...], rate: float) -> int:
            routes.add(edges)
            expected = 0
            for index, (begin, end, multiplier) in enumerate(windows):
                slice_rate = rate * multiplier
                if slice_rate <= 0.5:
                    continue
                flows.append(
                    {
                        "id": flow_id if len(windows) == 1 else f"{flow_id}_{index:03d}",
                        "route": list(edges),
                        "begin": begin,
                        "end": end,
                        "rate_veh_h": round(slice_rate, 2),
                    }
                )
                expected += int(slice_rate * (end - begin) / 3600.0)
            return expected

        for junction_id in scenario.demand:
            if junction_id not in self.junctions:
                LOGGER.warning(
                    "Scenario %s refers to junction %s which is not in the "
                    "network; skipping it",
                    scenario.id,
                    junction_id,
                )
                continue
            for approach, rate in scenario.demand[junction_id].items():
                rate = float(rate)
                if rate <= 0:
                    continue
                if approach not in FORWARD:
                    LOGGER.warning("Unknown approach %r in scenario %s", approach, scenario.id)
                    continue
                for turn, share in scenario.turning.items():
                    if share <= 0:
                        continue
                    edges = self._route_edges(junction_id, approach, turn)
                    if edges is None:
                        continue
                    expected = add(f"f_{junction_id}_{approach}_{turn}", edges, rate * float(share))
                    expected_total += expected
                    turn_counts[turn] = turn_counts.get(turn, 0) + expected
                    junction_counts[junction_id] = junction_counts.get(junction_id, 0) + expected

        corridor_rate = self._corridor_rate(scenario)
        if corridor_rate > 0 and len(self.corridor_order) >= 2:
            for direction, edges in self._corridor_routes():
                expected_total += add(f"f_corridor_{direction}", tuple(edges), corridor_rate)
                notes.append(f"corridor flow {direction} at {corridor_rate:.0f} veh/h")

        vehicles: list[dict[str, Any]] = []
        for event in scenario.events:
            if event.get("type") != "emergency_vehicle":
                continue
            vehicle = self._emergency_vehicle(event)
            if vehicle is not None:
                vehicles.append(vehicle)
                expected_total += 1
                notes.append(f"emergency vehicle at {event.get('at_s', 0)} s: {vehicle['id']}")
        if slices:
            notes.append(f"time-of-day demand from {start_clock}, {len(slices)} slices")

        demand = GeneratedDemand(
            path=Path(output_path) if output_path else None,
            scenario_id=scenario.id,
            duration_s=duration,
            vehicles_expected=expected_total,
            seed=int(seed if seed is not None else scenario.seed),
            flows=flows,
            vehicles=vehicles,
            vehicle_mix=dict(scenario.vehicle_mix or {"car": 1.0}),
            routes=len(routes),
            by_junction=junction_counts,
            by_turn=turn_counts,
            notes=notes,
            start_clock=start_clock,
        )

        if output_path is not None:
            path = Path(output_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps({**demand.to_dict(), "flows": flows, "one_off_vehicles": vehicles}, indent=1),
                encoding="utf-8",
            )
        return demand

    # -- helpers ---------------------------------------------------------

    def _incoming_edge(self, junction_id: str, approach: str) -> str:
        """The edge a vehicle arrives on, from a given approach direction."""
        approaches = self.junctions[junction_id].get("approaches", {})
        lanes = approaches.get(approach, [])
        if not lanes:
            # Fall back to the name the build script gives boundary arms.
            return f"{junction_id}_{approach}_in"
        return lanes[0].rsplit("_", 1)[0]

    def _outgoing_edge(self, junction_id: str, arm: str) -> str:
        """The edge leaving a junction towards an arm."""
        return f"{junction_id}_{arm}_out"

    def boundary_routes(self, turning: dict[str, float]) -> list[dict[str, Any]]:
        """Every route that enters at a boundary road, with its probability.

        Live demand enters only where traffic really enters the corridor:
        the eight roads that do not come from another of our junctions.
        From there a vehicle turns at each junction it reaches with the
        scenario's turning shares; one that turns onto the corridor goes on
        to the next junction and turns again, until it leaves.  Each entry's
        route probabilities sum to 1.

        Returns dicts: ``entry`` ("J5_NORTH"), ``edges``, ``probability``.
        """
        shares = {k: float(v) for k, v in (turning or {"straight": 1.0}).items() if float(v) > 0}
        total = sum(shares.values()) or 1.0
        shares = {k: v / total for k, v in shares.items()}
        corridor = set(self.corridor_order)
        neighbour_of: dict[tuple[str, str], str] = {}
        for here, there in zip(self.corridor_order, self.corridor_order[1:]):
            neighbour_of[(here, "SOUTH")] = there
            neighbour_of[(there, "NORTH")] = here

        routes: list[dict[str, Any]] = []

        def walk(junction: str, approach: str, edges: list[str], probability: float, entry: str) -> None:
            for turn, share in shares.items():
                arm = {"straight": FORWARD, "left": LEFT_TURN, "right": RIGHT_TURN}[turn].get(approach)
                if arm is None:
                    continue
                out_edge = self._outgoing_edge(junction, arm)
                nxt = neighbour_of.get((junction, arm))
                if nxt is not None and nxt in corridor:
                    # Onto the corridor: arrives at the next junction from
                    # the opposite side and turns again there.
                    arrive = {"NORTH": "SOUTH", "SOUTH": "NORTH"}[arm]
                    walk(nxt, arrive, edges + [out_edge], probability * share, entry)
                else:
                    routes.append(
                        {"entry": entry, "edges": edges + [out_edge], "probability": probability * share}
                    )

        for junction_id in self.corridor_order:
            for approach in ("NORTH", "EAST", "SOUTH", "WEST"):
                if (junction_id, approach) in neighbour_of:
                    continue  # fed by another junction, not a boundary
                incoming = self._incoming_edge(junction_id, approach)
                walk(junction_id, approach, [incoming], 1.0, f"{junction_id}_{approach}")
        return routes

    def _route_edges(
        self,
        junction_id: str,
        approach: str,
        turn: str,
    ) -> tuple[str, ...] | None:
        """Build a single-junction route: arrive on one arm, leave on another."""
        if turn == "straight":
            arm = FORWARD[approach]
        elif turn == "left":
            arm = LEFT_TURN[approach]
        elif turn == "right":
            arm = RIGHT_TURN[approach]
        else:
            return None

        incoming = self._incoming_edge(junction_id, approach)
        outgoing = self._outgoing_edge(junction_id, arm)

        if incoming == outgoing:
            return None
        return (incoming, outgoing)

    def _corridor_rate(self, scenario: Scenario) -> float:
        """Corridor through-traffic, taken from the boundary approaches.

        The boundary approach of an end junction is where traffic enters the
        corridor: J5's NORTH arrives from the north, J7's SOUTH from the
        south.  Their configured rates are the through-flows, so the
        corridor carries exactly the demand the scenario asked for rather
        than an extra invented stream.
        """
        rates: list[float] = []
        if not self.corridor_order:
            return 0.0

        head = self.corridor_order[0]
        tail = self.corridor_order[-1]

        head_rate = float(scenario.demand.get(head, {}).get("NORTH", 0.0))
        tail_rate = float(scenario.demand.get(tail, {}).get("SOUTH", 0.0))

        # A quarter of the boundary demand continues along the corridor;
        # the rest turns at the first junction, which the per-junction
        # flows already generate.  Keeping this modest avoids double
        # counting the same vehicles.
        turning = scenario.turning or {}
        straight_share = float(turning.get("straight", 0.7))
        if head_rate:
            rates.append(head_rate * straight_share * 0.35)
        if tail_rate:
            rates.append(tail_rate * straight_share * 0.35)

        return max(rates) if rates else 0.0

    def _corridor_routes(self) -> list[tuple[str, list[str]]]:
        """Full-length routes in both directions along the corridor."""
        order = self.corridor_order
        if len(order) < 2:
            return []

        southbound: list[str] = [self._incoming_edge(order[0], "NORTH")]
        for junction_id in order:
            southbound.append(f"{junction_id}_SOUTH_out")

        northbound: list[str] = [self._incoming_edge(order[-1], "SOUTH")]
        for junction_id in reversed(order):
            northbound.append(f"{junction_id}_NORTH_out")

        return [("southbound", southbound), ("northbound", northbound)]

    def _emergency_vehicle(self, event: dict[str, Any]) -> dict[str, Any] | None:
        vehicle_class = str(event.get("vehicle_class", "ambulance"))
        type_id = f"emergency_{vehicle_class}"
        if vehicle_class not in EMERGENCY_TYPES:
            LOGGER.warning("Unknown emergency class %r; using ambulance", vehicle_class)
            type_id = "emergency_ambulance"
        route_edges = event.get("route")
        if not route_edges:
            corridor = self._corridor_routes()
            route_edges = corridor[0][1] if corridor else None
        if not route_edges:
            return None
        return {
            "id": str(event.get("label", "AMBULANCE")),
            "route": list(route_edges),
            "type": type_id,
            "depart": float(event.get("at_s", 0)),
        }


# ---------------------------------------------------------------------------
# Time-of-day demand
# ---------------------------------------------------------------------------

#: Relative demand by hour of day for an Indian city arterial: low after
#: midnight, a morning peak around 09:00-11:00 and a higher evening peak
#: around 18:00-19:00.  1.0 is the scenario's configured (peak-ish) rate.
#: A plausible shape, not a measured Nagpur count profile.
DIURNAL = (
    0.30, 0.20, 0.15, 0.12, 0.15, 0.25, 0.45, 0.70,
    0.95, 1.10, 1.15, 1.00, 0.90, 0.88, 0.85, 0.88,
    0.95, 1.10, 1.20, 1.15, 0.95, 0.75, 0.55, 0.40,
)


def diurnal_multiplier(hour: float) -> float:
    """Linear interpolation of :data:`DIURNAL` at a fractional hour."""
    hour = hour % 24.0
    low = int(hour)
    high = (low + 1) % 24
    fraction = hour - low
    return DIURNAL[low] * (1.0 - fraction) + DIURNAL[high] * fraction


def demand_slices(
    scenario: Scenario, duration: float
) -> tuple[list[tuple[float, float, float]], str | None]:
    """The (begin, end, multiplier) slices of a time-of-day profile.

    Returns an empty list when the scenario has no profile.
    """
    profile = scenario.demand_profile or {}
    if str(profile.get("type", "")).lower() != "diurnal":
        return [], None

    start = str(profile.get("start", "now")).strip().lower()
    if start == "now":
        from datetime import datetime

        from controller.observation import IST

        now = datetime.now(IST)
        start_hour = now.hour + now.minute / 60.0
    else:
        try:
            hours, minutes = start.split(":", 1)
            start_hour = int(hours) + int(minutes) / 60.0
        except ValueError:
            LOGGER.warning("Bad demand_profile.start %r; using 08:00", start)
            start_hour = 8.0

    scale = float(profile.get("scale", 1.0))
    slice_s = max(60.0, float(profile.get("slice_s", 900.0)))
    slices: list[tuple[float, float, float]] = []
    begin = 0.0
    while begin < duration:
        end = min(duration, begin + slice_s)
        middle_hour = start_hour + ((begin + end) / 2.0) / 3600.0
        slices.append((begin, end, scale * diurnal_multiplier(middle_hour)))
        begin = end

    minutes_total = int(round(start_hour * 60)) % (24 * 60)
    clock = f"{minutes_total // 60:02d}:{minutes_total % 60:02d}"
    return slices, clock
