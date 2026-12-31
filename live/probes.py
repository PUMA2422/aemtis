"""Where on the corridor live traffic is read.

Two kinds of probe:

``entry``  one per road that brings traffic *into* the corridor (8 here),
           placed ``entry_distance_m`` before the junction it feeds.  Far
           enough upstream that it measures traffic arriving, not the queue
           at our stop line, which in reality is caused by the real signals.
           These set the simulation's arrival rates.

``link``   one per direction on each road *between* two junctions (4 here),
           at its midpoint.  Inside the corridor the simulation owns the
           traffic, so link probes never steer arrivals.  They are used to
           warm-start the run (how full the link is right now), to spot a
           likely incident on the link, and to compare the simulation with
           reality.

Every probe knows its direction of travel, so an answer from a provider can
be checked against it: on a divided road, the nearest segment is sometimes
the opposite carriageway.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Probe:
    probe_id: str
    kind: str  # "entry" | "link"
    edge_id: str
    #: The junction this road delivers traffic to, and on which approach.
    junction_id: str
    approach: str
    latitude: float
    longitude: float
    #: Direction of travel, degrees clockwise from north.
    bearing_deg: float
    #: Distance from the probe to the stop line, along the road.
    to_stop_line_m: float
    lanes: int
    #: Length of the simulated lanes of this edge.
    lane_length_m: float
    speed_limit_kmh: float
    #: How many stages the junction this road feeds cycles through; each
    #: approach has its own stage, so it is green for about 1/stages of
    #: the time.
    junction_stages: int = 2

    def to_dict(self) -> dict[str, Any]:
        return {
            "probe_id": self.probe_id,
            "kind": self.kind,
            "edge_id": self.edge_id,
            "junction_id": self.junction_id,
            "approach": self.approach,
            "latitude": round(self.latitude, 6),
            "longitude": round(self.longitude, 6),
            "bearing_deg": round(self.bearing_deg, 1),
            "to_stop_line_m": round(self.to_stop_line_m, 1),
        }


def build_probes(network, settings, *, entry_distance_m: float = 300.0) -> list[Probe]:
    """The probe set for this network, derived from its own geometry."""
    lane_owner = {
        lane: (junction.id, direction)
        for junction in settings.junctions
        for direction in junction.directions()
        for lane in junction.lanes_for(direction)
    }
    # One stage per approach under the anticlockwise controller; two
    # (north-south, east-west) under the pressure policy.
    split = str((getattr(settings, "control", {}) or {}).get("policy", "anticlockwise")) != "pressure"
    stages = {
        junction.id: max(1, len(junction.directions())) if split else 2 for junction in settings.junctions
    }
    probes: list[Probe] = []
    for edge_id, edge in network.edges.items():
        if edge.to_node not in network.junctions:
            continue  # leaves the corridor
        owner = lane_owner.get(edge.lanes[0].lane_id)
        if owner is None:
            continue
        junction_id, approach = owner
        line = edge.centreline
        if edge.from_node in network.junctions:
            kind = "link"
            distance_from_start = line.length / 2.0
        else:
            kind = "entry"
            distance_from_start = max(20.0, line.length - entry_distance_m)
        x, y, heading = line.at(distance_from_start)
        latitude, longitude = network.projection.to_latlon(x, y)
        bearing = (90.0 - math.degrees(heading)) % 360.0
        probes.append(
            Probe(
                probe_id=f"{junction_id}_{approach}" if kind == "entry" else f"link_{edge_id}",
                kind=kind,
                edge_id=edge_id,
                junction_id=junction_id,
                approach=approach,
                latitude=latitude,
                longitude=longitude,
                bearing_deg=bearing,
                to_stop_line_m=max(0.0, line.length - distance_from_start - network.junctions[junction_id].radius),
                lanes=len(edge.lanes),
                lane_length_m=edge.lanes[0].length,
                speed_limit_kmh=edge.speed * 3.6,
                junction_stages=stages.get(junction_id, 2),
            )
        )
    return sorted(probes, key=lambda probe: (probe.kind, probe.probe_id))


def bearing_between(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Initial bearing from point a to point b, (lat, lon) in degrees."""
    lat1, lon1 = map(math.radians, a)
    lat2, lon2 = map(math.radians, b)
    dlon = lon2 - lon1
    x = math.sin(dlon) * math.cos(lat2)
    y = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(dlon)
    return (math.degrees(math.atan2(x, y)) + 360.0) % 360.0


def angle_between(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def metres_between(a: tuple[float, float], b: tuple[float, float]) -> float:
    lat = math.radians((a[0] + b[0]) / 2)
    dx = (b[1] - a[1]) * 111320.0 * math.cos(lat)
    dy = (b[0] - a[0]) * 110574.0
    return math.hypot(dx, dy)


def shift_left(probe: Probe, metres: float) -> Probe:
    """The same probe moved ``metres`` to the left of its direction of travel.

    India drives on the left, so on a divided road a probe's own carriageway
    lies to its left; moving the query point there makes a provider snap to
    the right side of the road.
    """
    if not metres:
        return probe
    from dataclasses import replace

    bearing = math.radians(probe.bearing_deg - 90.0)
    dlat = metres * math.cos(bearing) / 110574.0
    dlon = metres * math.sin(bearing) / (111320.0 * math.cos(math.radians(probe.latitude)))
    return replace(probe, latitude=probe.latitude + dlat, longitude=probe.longitude + dlon)


def _point_segment_metres(p: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
    lat0 = math.radians(p[0])
    def xy(q):
        return ((q[1] - p[1]) * 111320.0 * math.cos(lat0), (q[0] - p[0]) * 110574.0)
    ax, ay = xy(a)
    bx, by = xy(b)
    dx, dy = bx - ax, by - ay
    length2 = dx * dx + dy * dy
    t = 0.0 if length2 <= 0 else max(0.0, min(1.0, -(ax * dx + ay * dy) / length2))
    return math.hypot(ax + t * dx, ay + t * dy)


def direction_matches(
    probe: Probe, shape: list[tuple[float, float]], tolerance_deg: float = 60.0
) -> tuple[bool | None, float | None]:
    """Does a provider's segment run the probe's way, near the probe?

    Returns (matches, distance_m).  ``matches`` is None when the shape is
    too short to tell.
    """
    if len(shape) < 2:
        return None, None
    best_index, best_distance = 0, float("inf")
    for index in range(len(shape) - 1):
        distance = _point_segment_metres((probe.latitude, probe.longitude), shape[index], shape[index + 1])
        if distance < best_distance:
            best_index, best_distance = index, distance
    bearing = bearing_between(shape[best_index], shape[best_index + 1])
    return angle_between(bearing, probe.bearing_deg) <= tolerance_deg, best_distance
