"""Congestion measures from one camera's detections.

A detector gives boxes.  The controller needs more than a box count:

==================  =========================================================
Measure             Used for
==================  =========================================================
count, by class     the queue estimate, and the vehicle-mix monitor
PCU total           a lorry is not a scooter: passenger-car units (IRC:106)
queued              vehicles stopped (< 0.5 m/s, the controller's queue rule)
queue_length_m      how far back the queue reaches -- spillback is a queue
                    within 7.5 m of the upstream junction
spacing_m           distance between consecutive vehicles along the road
density_veh_km      vehicles per km of the road the camera can see
occupancy           share of the region of interest covered by vehicles
==================  =========================================================

Distances need the camera to be calibrated: four points on the road whose
positions in metres are known (lane-marking ends, a measured stop line).
From them a perspective transform (homography) maps any pixel on the road
surface to metres.  Each vehicle is placed at the bottom-centre of its box,
where it touches the road.  Without a calibration every distance is
reported as ``None`` and the count is used on its own, as before.

"Stopped" needs two frames: a small tracker follows each vehicle between
frames and measures how far it moved.  On a single image nothing is known
about motion, so ``queued`` is ``None``.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None

#: Passenger-car units for urban roads, IRC:106-1990 (the values for a
#: class making up under 10 % of traffic).  Override in
#: ``vision.pcu`` if your guide uses Indo-HCM (2017) or local values.
DEFAULT_PCU = {
    "motorcycle": 0.5,
    "car": 1.0,
    "auto_rickshaw": 1.2,
    "bus": 2.2,
    "truck": 2.2,
    "bicycle": 0.4,
}

#: The controller counts a vehicle as queued below this speed
#: (simulation/simulator.py QUEUE_SPEED_THRESHOLD).
QUEUE_SPEED_MPS = 0.5


def normalise_label(label: str) -> str:
    """``Auto-Rickshaw`` / ``auto rickshaw`` -> ``auto_rickshaw``."""
    return str(label).strip().lower().replace("-", "_").replace(" ", "_")


# ---------------------------------------------------------------------------
# Calibration: pixels on the road -> metres
# ---------------------------------------------------------------------------


def _homography(src: Sequence[Sequence[float]], dst: Sequence[Sequence[float]]) -> list[list[float]]:
    """The 3x3 perspective transform taking four ``src`` points to ``dst``."""
    rows, rhs = [], []
    for (x, y), (u, v) in zip(src, dst):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        rhs.append(u)
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        rhs.append(v)
    h = np.linalg.solve(np.array(rows, dtype=float), np.array(rhs, dtype=float))
    return [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]]


@dataclass
class GroundCalibration:
    """Maps a road-surface pixel to (across_m, along_m).

    ``along_m`` is the distance back from the stop line, which is what a
    queue length is measured in.  Points are given in pixels of an image
    ``image_size`` wide and high, and rescaled if the stream's resolution
    differs.
    """

    image_size: tuple[int, int]
    image_points: list[tuple[float, float]]
    road_points_m: list[tuple[float, float]]
    _matrix: list[list[float]] | None = field(default=None, repr=False)

    @classmethod
    def from_settings(cls, raw: dict[str, Any] | None) -> "GroundCalibration | None":
        if not raw or np is None:
            return None
        try:
            size = tuple(int(v) for v in raw["image_size"])
            pixels = [tuple(float(v) for v in p) for p in raw["image_points_px"]]
            metres = [tuple(float(v) for v in p) for p in raw["road_points_m"]]
        except (KeyError, TypeError, ValueError):
            return None
        if len(size) != 2 or len(pixels) != 4 or len(metres) != 4:
            return None
        calibration = cls(size, pixels, metres)  # type: ignore[arg-type]
        try:
            calibration._matrix = _homography(pixels, metres)
        except Exception:  # noqa: BLE001 - three collinear points, say
            return None
        return calibration

    def to_road(self, x: float, y: float, frame_w: int, frame_h: int) -> tuple[float, float]:
        sx = self.image_size[0] / max(1, frame_w)
        sy = self.image_size[1] / max(1, frame_h)
        x, y = x * sx, y * sy
        m = self._matrix
        w = m[2][0] * x + m[2][1] * y + m[2][2]
        if abs(w) < 1e-9:
            return (math.nan, math.nan)
        return (float((m[0][0] * x + m[0][1] * y + m[0][2]) / w), float((m[1][0] * x + m[1][1] * y + m[1][2]) / w))

    def visible_length_m(self) -> float:
        along = [p[1] for p in self.road_points_m]
        return max(along) - min(along)


# ---------------------------------------------------------------------------
# Tracking: which box in this frame is which box in the last one
# ---------------------------------------------------------------------------


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


@dataclass
class _Track:
    track_id: int
    box: tuple[int, int, int, int]
    history: list[tuple[float, float, float]]  # (time, x, y): metres or pixels
    missed: int = 0


class SimpleTracker:
    """Greedy IoU matching between consecutive frames.

    Good enough to tell a stopped vehicle from a moving one at two frames a
    second; it is not a re-identification tracker and makes no such claim.
    """

    def __init__(self, min_iou: float = 0.2, max_missed: int = 3, window_s: float = 2.0):
        self.min_iou = min_iou
        self.max_missed = max_missed
        self.window_s = window_s
        self._tracks: list[_Track] = []
        self._next_id = 1

    @property
    def issued(self) -> int:
        return self._next_id - 1

    def update(self, boxes: list[tuple[int, int, int, int]], points: list[tuple[float, float]],
               now: float) -> list[_Track]:
        """Match boxes to tracks; returns the track for each box, in order."""
        pairs = sorted(
            ((_iou(t.box, b), ti, bi) for ti, t in enumerate(self._tracks) for bi, b in enumerate(boxes)),
            reverse=True,
        )
        used_t: set[int] = set()
        matched: dict[int, _Track] = {}
        for score, ti, bi in pairs:
            if score < self.min_iou:
                break
            if ti in used_t or bi in matched:
                continue
            used_t.add(ti)
            matched[bi] = self._tracks[ti]

        out: list[_Track] = []
        for bi, (box, point) in enumerate(zip(boxes, points)):
            track = matched.get(bi)
            if track is None:
                track = _Track(self._next_id, box, [])
                self._next_id += 1
                self._tracks.append(track)
            track.box = box
            track.missed = 0
            track.history.append((now, point[0], point[1]))
            track.history = [h for h in track.history if now - h[0] <= self.window_s]
            out.append(track)

        seen = {id(t) for t in out}
        for track in self._tracks:
            if id(track) not in seen:
                track.missed += 1
        self._tracks = [t for t in self._tracks if t.missed <= self.max_missed]
        return out

    @staticmethod
    def speed(track: _Track) -> float | None:
        """Units per second over the track's recent history; None if too short."""
        if len(track.history) < 2:
            return None
        (t0, x0, y0), (t1, x1, y1) = track.history[0], track.history[-1]
        if t1 - t0 < 0.3:
            return None
        return math.hypot(x1 - x0, y1 - y0) / (t1 - t0)


# ---------------------------------------------------------------------------
# The measures
# ---------------------------------------------------------------------------


@dataclass
class CongestionMetrics:
    count: int = 0
    by_class: dict[str, int] = field(default_factory=dict)
    pcu: float = 0.0
    #: Vehicles judged stopped; None on a single image (no motion known).
    queued: int | None = None
    #: How far back from the stop line the queue reaches (calibrated only).
    queue_length_m: float | None = None
    #: Distance between consecutive vehicles along the road, nearest first.
    spacing_m: list[float] = field(default_factory=list)
    mean_spacing_m: float | None = None
    min_spacing_m: float | None = None
    density_veh_km: float | None = None
    #: Share of the region of interest covered by vehicle boxes (0..1).
    occupancy: float = 0.0
    calibrated: bool = False
    #: Per-vehicle detail: label, distance from stop line, speed, stopped.
    vehicles: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self, with_vehicles: bool = False) -> dict[str, Any]:
        out = {
            "count": self.count,
            "by_class": dict(self.by_class),
            "pcu": round(self.pcu, 1),
            "queued": self.queued,
            "queue_length_m": None if self.queue_length_m is None else round(self.queue_length_m, 1),
            "mean_spacing_m": None if self.mean_spacing_m is None else round(self.mean_spacing_m, 1),
            "min_spacing_m": None if self.min_spacing_m is None else round(self.min_spacing_m, 1),
            "density_veh_km": None if self.density_veh_km is None else round(self.density_veh_km),
            "occupancy": round(self.occupancy, 3),
            "calibrated": self.calibrated,
        }
        if with_vehicles:
            out["spacing_m"] = [round(s, 1) for s in self.spacing_m]
            out["vehicles"] = self.vehicles
        return out

    def summary(self) -> str:
        parts = [f"{self.count} veh", f"{self.pcu:.1f} PCU"]
        if self.queued is not None:
            parts.append(f"{self.queued} stopped")
        if self.queue_length_m is not None:
            parts.append(f"queue {self.queue_length_m:.0f} m")
        if self.mean_spacing_m is not None:
            parts.append(f"spacing {self.mean_spacing_m:.1f} m")
        parts.append(f"occupancy {self.occupancy:.0%}")
        return " · ".join(parts)


class CongestionEstimator:
    """Turns each frame's detections into :class:`CongestionMetrics`.

    Keep one per camera: the tracker remembers the previous frames.
    """

    def __init__(self, config: dict[str, Any] | None = None):
        config = config or {}
        self.calibration = GroundCalibration.from_settings(config.get("calibration"))
        self.pcu = {**DEFAULT_PCU, **{normalise_label(k): float(v) for k, v in (config.get("pcu") or {}).items()}}
        #: Consecutive vehicles further apart than this are not one queue.
        self.queue_spacing_m = float(config.get("queue_max_spacing_m", 12.0))
        #: Uncalibrated stop test: moved less than this many box heights a second.
        self.still_box_heights_s = float(config.get("still_box_heights_per_s", 0.15))
        self.tracker = SimpleTracker()

    @property
    def unique_vehicles(self) -> int:
        """Distinct vehicles the tracker has followed since the start.

        A vehicle that stays in view keeps its number, so it is counted
        once however many frames it appears in.  One that moves further
        than its own length between two frames cannot be matched and is
        counted again, so keep the capture interval short for moving
        traffic.
        """
        return self.tracker.issued

    def measure(self, detections: Iterable[Any], frame_w: int, frame_h: int,
                roi_box: tuple[int, int, int, int] | None = None,
                now: float | None = None, track: bool = True) -> CongestionMetrics:
        detections = list(detections)
        metrics = CongestionMetrics(count=len(detections), calibrated=self.calibration is not None)

        for d in detections:
            label = normalise_label(d.label)
            metrics.by_class[label] = metrics.by_class.get(label, 0) + 1
            metrics.pcu += self.pcu.get(label, 1.0)

        metrics.occupancy = _occupancy([d.box for d in detections], roi_box or (0, 0, frame_w, frame_h))
        if not detections:
            if track:
                self.tracker.update([], [], now if now is not None else time.monotonic())
            metrics.queued = 0 if track else None
            if self.calibration is not None:
                metrics.queue_length_m = 0.0
                metrics.density_veh_km = 0.0
            return metrics

        # Where each vehicle touches the road.
        feet = [((d.box[0] + d.box[2]) / 2.0, float(d.box[3])) for d in detections]
        if self.calibration is not None:
            ground = [self.calibration.to_road(x, y, frame_w, frame_h) for x, y in feet]
        else:
            ground = None

        speeds: list[float | None] = [None] * len(detections)
        ids: list[int | None] = [None] * len(detections)
        if track:
            # Track in metres when calibrated, else in box heights so that a
            # near (big) and a far (small) vehicle are judged alike.
            if ground is not None:
                points = ground
            else:
                points = [(x / max(1, d.box[3] - d.box[1]), y / max(1, d.box[3] - d.box[1]))
                          for (x, y), d in zip(feet, detections)]
            tracks = self.tracker.update([tuple(d.box) for d in detections], points,
                                         now if now is not None else time.monotonic())
            speeds = [SimpleTracker.speed(t) for t in tracks]
            ids = [t.track_id for t in tracks]
            limit = QUEUE_SPEED_MPS if ground is not None else self.still_box_heights_s
            stopped = [s is not None and s < limit for s in speeds]
            known = sum(s is not None for s in speeds)
            metrics.queued = sum(stopped) if known else None
        else:
            stopped = [True] * len(detections)  # a single image: assume a standing queue

        for i, d in enumerate(detections):
            entry: dict[str, Any] = {"label": normalise_label(d.label), "confidence": round(d.confidence, 2)}
            if ids[i] is not None:
                entry["id"] = ids[i]
            if ground is not None:
                entry["along_m"] = round(ground[i][1], 1)
                entry["across_m"] = round(ground[i][0], 1)
            if speeds[i] is not None:
                entry["speed"] = round(speeds[i], 2)
                entry["speed_unit"] = "m/s" if ground is not None else "box-heights/s"
            metrics.vehicles.append(entry)

        if ground is not None:
            order = sorted(range(len(detections)), key=lambda i: ground[i][1])
            along = [ground[i][1] for i in order]
            metrics.spacing_m = [b - a for a, b in zip(along, along[1:])]
            if metrics.spacing_m:
                metrics.mean_spacing_m = sum(metrics.spacing_m) / len(metrics.spacing_m)
                metrics.min_spacing_m = min(metrics.spacing_m)
            visible = self.calibration.visible_length_m()
            if visible > 0:
                metrics.density_veh_km = len(detections) / (visible / 1000.0)
            # The queue: from the vehicle nearest the stop line, back through
            # every stopped vehicle that is within queue spacing of the one
            # ahead of it.  Moving vehicles beyond the queue do not extend it.
            tail = None
            previous = 0.0
            for i in order:
                if ground[i][1] - previous > self.queue_spacing_m:
                    break
                if not stopped[i] and speeds[i] is not None:
                    previous = ground[i][1]
                    continue
                tail = ground[i][1]
                previous = ground[i][1]
            metrics.queue_length_m = max(0.0, tail) if tail is not None else 0.0
        return metrics


def _occupancy(boxes: list[Sequence[int]], roi: tuple[int, int, int, int]) -> float:
    left, top, width, height = roi
    if width <= 0 or height <= 0:
        return 0.0
    if np is None:
        covered = sum(max(0, min(b[2], left + width) - max(b[0], left)) *
                      max(0, min(b[3], top + height) - max(b[1], top)) for b in boxes)
        return min(1.0, covered / float(width * height))
    mask = np.zeros((height, width), dtype=bool)
    for b in boxes:
        x1, y1 = max(0, int(b[0]) - left), max(0, int(b[1]) - top)
        x2, y2 = min(width, int(b[2]) - left), min(height, int(b[3]) - top)
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = True
    return float(mask.mean())


__all__ = [
    "CongestionEstimator",
    "CongestionMetrics",
    "DEFAULT_PCU",
    "GroundCalibration",
    "SimpleTracker",
    "normalise_label",
]
