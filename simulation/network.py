"""The corridor road network, loaded from ``simulation/network/corridor.json``.

The file is self-contained: junction centres (the OSM nodes of the three
squares), the directed road edges with their centrelines in WGS84, lane
counts, the signal-controlled links of each junction with their link
indices, and each junction's default signal plan.  The side arms follow
the real OpenStreetMap street polylines (``meta.arm_sources``).

This module turns that into geometry the engine can drive on:

* positions in local metres (x east, y north) around the corridor centre,
  by an equirectangular projection -- accurate to centimetres over 2 km;
* one polyline per lane, offset from the road centreline.  India drives on
  the left, so a lane sits to the *left* of its direction of travel, and
  lane 0 is the kerb lane;
* lanes trimmed back from each junction centre to the stop line;
* a curved path through the junction for every link, from the end of the
  incoming lane to the start of each lane of the outgoing edge.

Lane IDs are ``<edge>_<index>``, the IDs the junction registry, the
observation layer and the logs already use.
"""

from __future__ import annotations

import bisect
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

Point = tuple[float, float]


class Projection:
    """WGS84 <-> local metres around an origin."""

    def __init__(self, latitude: float, longitude: float):
        self.latitude = float(latitude)
        self.longitude = float(longitude)
        self.mx = 111320.0 * math.cos(math.radians(self.latitude))
        self.my = 110574.0

    def to_xy(self, latitude: float, longitude: float) -> Point:
        return ((longitude - self.longitude) * self.mx, (latitude - self.latitude) * self.my)

    def to_latlon(self, x: float, y: float) -> tuple[float, float]:
        return (self.latitude + y / self.my, self.longitude + x / self.mx)


class Polyline:
    """A polyline with arc-length lookup."""

    def __init__(self, points: list[Point]):
        cleaned: list[Point] = []
        for point in points:
            if not cleaned or math.dist(cleaned[-1], point) > 1e-6:
                cleaned.append((float(point[0]), float(point[1])))
        if len(cleaned) < 2:
            raise ValueError("a polyline needs two distinct points")
        self.points = cleaned
        self.cumulative = [0.0]
        for a, b in zip(cleaned, cleaned[1:]):
            self.cumulative.append(self.cumulative[-1] + math.dist(a, b))

    @property
    def length(self) -> float:
        return self.cumulative[-1]

    def at(self, distance: float) -> tuple[float, float, float]:
        """(x, y, heading_radians) at a distance along the line."""
        distance = max(0.0, min(self.length, distance))
        index = bisect.bisect_right(self.cumulative, distance) - 1
        index = max(0, min(index, len(self.points) - 2))
        a, b = self.points[index], self.points[index + 1]
        segment = self.cumulative[index + 1] - self.cumulative[index]
        ratio = 0.0 if segment <= 0 else (distance - self.cumulative[index]) / segment
        x = a[0] + (b[0] - a[0]) * ratio
        y = a[1] + (b[1] - a[1]) * ratio
        return x, y, math.atan2(b[1] - a[1], b[0] - a[0])

    def direction_at_start(self) -> Point:
        a, b = self.points[0], self.points[1]
        d = math.dist(a, b)
        return ((b[0] - a[0]) / d, (b[1] - a[1]) / d)

    def direction_at_end(self) -> Point:
        a, b = self.points[-2], self.points[-1]
        d = math.dist(a, b)
        return ((b[0] - a[0]) / d, (b[1] - a[1]) / d)

    def trimmed(self, start: float, end: float) -> "Polyline":
        """The part between ``start`` and ``length - end`` metres."""
        start = max(0.0, start)
        stop = max(start + 1.0, self.length - max(0.0, end))
        points = [self.at(start)[:2]]
        for point, distance in zip(self.points, self.cumulative):
            if start < distance < stop:
                points.append(point)
        points.append(self.at(stop)[:2])
        return Polyline(points)

    def offset_left(self, distance: float) -> "Polyline":
        """Shift every vertex ``distance`` metres to the left of travel."""
        out: list[Point] = []
        n = len(self.points)
        for i, point in enumerate(self.points):
            normals = []
            if i > 0:
                a, b = self.points[i - 1], point
                d = math.dist(a, b)
                normals.append((-(b[1] - a[1]) / d, (b[0] - a[0]) / d))
            if i < n - 1:
                a, b = point, self.points[i + 1]
                d = math.dist(a, b)
                normals.append((-(b[1] - a[1]) / d, (b[0] - a[0]) / d))
            nx = sum(v[0] for v in normals)
            ny = sum(v[1] for v in normals)
            norm = math.hypot(nx, ny) or 1.0
            nx, ny = nx / norm, ny / norm
            # Keep the lane width constant through a bend.
            scale = 1.0
            if len(normals) == 2:
                cosine = normals[0][0] * nx + normals[0][1] * ny
                scale = 1.0 / max(0.5, cosine)
            out.append((point[0] + nx * distance * scale, point[1] + ny * distance * scale))
        return Polyline(out)


def bezier(p0: Point, p1: Point, p2: Point, p3: Point, samples: int = 14) -> Polyline:
    points = []
    for k in range(samples + 1):
        t = k / samples
        u = 1 - t
        points.append(
            (
                u ** 3 * p0[0] + 3 * u * u * t * p1[0] + 3 * u * t * t * p2[0] + t ** 3 * p3[0],
                u ** 3 * p0[1] + 3 * u * u * t * p1[1] + 3 * u * t * t * p2[1] + t ** 3 * p3[1],
            )
        )
    return Polyline(points)


@dataclass
class Lane:
    lane_id: str
    edge_id: str
    index: int
    shape: Polyline
    speed: float

    @property
    def length(self) -> float:
        return self.shape.length


@dataclass
class Edge:
    edge_id: str
    from_node: str
    to_node: str
    speed: float
    name: str
    lanes: list[Lane] = field(default_factory=list)
    centreline: Polyline | None = None


@dataclass
class Link:
    """One signal-controlled movement: a lane onto an edge, through a junction."""

    junction_id: str
    index: int
    from_lane: str
    to_edge: str
    to_lane_index: int
    direction: str  # s, l, r
    approach: str
    #: Path through the junction to each lane of ``to_edge``.
    paths: dict[int, Polyline] = field(default_factory=dict)


@dataclass
class Junction:
    junction_id: str
    display_name: str
    centre: Point
    radius: float
    link_count: int
    program: list[dict[str, Any]]
    #: Lane ID -> approach direction, for the lanes that enter this junction.
    lane_approach: dict[str, str] = field(default_factory=dict)


def _trim_to_junctions(line: Polyline, start_junction, end_junction, step: float = 0.25) -> Polyline:
    """Cut a lane where it enters each junction's radius, measured from the
    junction centre -- not along the lane, which may bend near the junction.
    """
    start = 0.0
    end = line.length
    if start_junction is not None:
        while start < end - 1.0 and math.dist(line.at(start)[:2], start_junction.centre) < start_junction.radius:
            start += step
    if end_junction is not None:
        while end > start + 1.0 and math.dist(line.at(end)[:2], end_junction.centre) < end_junction.radius:
            end -= step
    return line.trimmed(start, line.length - end)


class Network:
    """Everything the engine and the map need to know about the roads."""

    def __init__(self, raw: dict[str, Any], path: Path | None = None):
        self.raw = raw
        self.path = path
        meta = raw.get("meta", {})
        origin = meta.get("origin") or self._centre_of(raw)
        self.projection = Projection(origin[0], origin[1])
        self.lane_width = float(meta.get("lane_width_m", 3.2))
        self.lefthand = bool(meta.get("lefthand", True))

        self.junctions: dict[str, Junction] = {}
        self.edges: dict[str, Edge] = {}
        self.lanes: dict[str, Lane] = {}
        #: (from_lane, to_edge) -> Link
        self.links: dict[tuple[str, str], Link] = {}
        self.links_by_junction: dict[str, list[Link]] = {}
        #: edge -> junction it ends at (None at the network boundary)
        self.edge_end_junction: dict[str, str | None] = {}
        self.boundary_nodes: dict[str, Point] = {}

        self._build()

    # -- loading ---------------------------------------------------------

    @classmethod
    def load(cls, path: Path) -> "Network":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(raw, Path(path))

    @staticmethod
    def _centre_of(raw: dict[str, Any]) -> tuple[float, float]:
        points = [
            (float(j["latitude"]), float(j["longitude"]))
            for j in raw.get("junctions", {}).values()
        ]
        return (
            sum(p[0] for p in points) / len(points),
            sum(p[1] for p in points) / len(points),
        )

    def _build(self) -> None:
        raw = self.raw
        project = self.projection.to_xy

        for junction_id, section in raw.get("junctions", {}).items():
            phases = (section.get("program") or {}).get("phases") or []
            self.junctions[junction_id] = Junction(
                junction_id=junction_id,
                display_name=str(section.get("display_name", junction_id)),
                centre=project(float(section["latitude"]), float(section["longitude"])),
                radius=float(section.get("radius_m", 14.0)),
                link_count=len(phases[0]["state"]) if phases else len(section.get("links", {})),
                program=list(phases),
            )
            for approach, lanes in (section.get("approaches") or {}).items():
                for lane_id in lanes:
                    self.junctions[junction_id].lane_approach[lane_id] = approach

        for node_id, (lat, lon) in (raw.get("boundary_nodes") or {}).items():
            self.boundary_nodes[node_id] = project(lat, lon)

        for edge_id, section in raw.get("edges", {}).items():
            centre = Polyline([project(lat, lon) for lat, lon in section["centreline"]])
            from_node, to_node = section["from"], section["to"]
            edge = Edge(
                edge_id=edge_id,
                from_node=from_node,
                to_node=to_node,
                speed=float(section.get("speed", 11.11)),
                name=str(section.get("name", "")),
                centreline=centre,
            )
            count = int(section.get("lanes", 1))
            for index in range(count):
                # Lane 0 is the kerb lane: furthest from the centre line.
                offset = (count - index - 0.5) * self.lane_width
                if not self.lefthand:
                    offset = -offset
                shape = _trim_to_junctions(
                    centre.offset_left(offset),
                    self.junctions.get(from_node),
                    self.junctions.get(to_node),
                )
                lane = Lane(f"{edge_id}_{index}", edge_id, index, shape, edge.speed)
                edge.lanes.append(lane)
                self.lanes[lane.lane_id] = lane
            self.edges[edge_id] = edge
            self.edge_end_junction[edge_id] = to_node if to_node in self.junctions else None

        for junction_id, section in raw.get("junctions", {}).items():
            junction = self.junctions[junction_id]
            items: list[Link] = []
            for item in (section.get("links") or {}).values():
                from_lane = f"{item['from_edge']}_{item['from_lane']}"
                link = Link(
                    junction_id=junction_id,
                    index=int(item["index"]),
                    from_lane=from_lane,
                    to_edge=str(item["to_edge"]),
                    to_lane_index=int(item.get("to_lane", 0)),
                    direction=str(item.get("direction", "s")),
                    approach=junction.lane_approach.get(from_lane, ""),
                )
                start_lane = self.lanes[from_lane]
                p0 = start_lane.shape.points[-1]
                d0 = start_lane.shape.direction_at_end()
                for target in self.edges[link.to_edge].lanes:
                    p3 = target.shape.points[0]
                    d3 = target.shape.direction_at_start()
                    reach = 0.42 * math.dist(p0, p3)
                    link.paths[target.index] = bezier(
                        p0,
                        (p0[0] + d0[0] * reach, p0[1] + d0[1] * reach),
                        (p3[0] - d3[0] * reach, p3[1] - d3[1] * reach),
                        p3,
                    )
                self.links[(from_lane, link.to_edge)] = link
                items.append(link)
            self.links_by_junction[junction_id] = sorted(items, key=lambda l: l.index)

    # -- queries ---------------------------------------------------------

    def lanes_to(self, edge_id: str, next_edge: str | None) -> list[Lane]:
        """Lanes of ``edge_id`` from which ``next_edge`` can be reached."""
        lanes = self.edges[edge_id].lanes
        if next_edge is None:
            return list(lanes)
        return [lane for lane in lanes if (lane.lane_id, next_edge) in self.links]

    def bounds(self, margin: float = 60.0) -> tuple[float, float, float, float]:
        xs: list[float] = []
        ys: list[float] = []
        for edge in self.edges.values():
            for x, y in edge.centreline.points:
                xs.append(x)
                ys.append(y)
        return (min(xs) - margin, min(ys) - margin, max(xs) + margin, max(ys) + margin)

    def corridor_order(self) -> list[str]:
        corridor = self.raw.get("corridor", {})
        fed = {n for section in corridor.values() for n in (section.get("feeds") or {})}
        heads = [j for j in corridor if j not in fed]
        if not heads:
            return sorted(corridor)
        order = [heads[0]]
        while True:
            feeds = corridor.get(order[-1], {}).get("feeds") or {}
            if not feeds:
                break
            nxt = next(iter(feeds))
            if nxt in order or nxt not in corridor:
                break
            order.append(nxt)
        return order
