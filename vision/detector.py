"""Vehicle detection, with a no-model fallback.

The project's brief for this stage was explicit: do not train a model, and
do not make the demonstration depend on one.  So this module offers three
tiers, in order of preference:

1. **YOLO** via ``ultralytics``, if it is installed and a model file is
   present.  Nothing is downloaded at runtime; a missing model means tier 2.
2. **OpenCV background subtraction**, which needs no model at all and
   counts moving blobs in a region of interest.  It cannot tell a car from
   a lorry, and the module says so in the confidence it reports.
3. **No detector**, which is the honest state when neither is available.

The callers treat every tier the same way: a count, a confidence and a
label.  A junction never depends on the camera, because the camera is
always allowed to fail.

Why not train
-------------
A model trained on Indian mixed traffic from a fixed ceiling camera would
need a labelled dataset this project does not have.  Claiming camera
accuracy without that data would be overreach.  The background
subtraction tier is coarse, and it is labelled as coarse.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from controller.observation import IST

LOGGER = logging.getLogger(__name__)

try:  # Optional, and large.  Absence is expected.
    from ultralytics import YOLO  # type: ignore

    ULTRALYTICS_AVAILABLE = True
except ImportError:  # pragma: no cover
    YOLO = None
    ULTRALYTICS_AVAILABLE = False

try:  # OpenCV is optional too.
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    OPENCV_AVAILABLE = True
except ImportError:  # pragma: no cover
    cv2 = None
    np = None
    OPENCV_AVAILABLE = False


DEFAULT_VEHICLE_CLASSES = (
    "car",
    "motorcycle",
    "bus",
    "truck",
    "bicycle",
    "auto_rickshaw",
)


def _norm(label: str) -> str:
    """``Auto-Rickshaw`` / ``auto rickshaw`` -> ``auto_rickshaw``."""
    return str(label).strip().lower().replace("-", "_").replace(" ", "_")


#: Two boxes overlapping more than this (IoU) are one vehicle.
MERGE_IOU = 0.5
#: A box this much inside a larger one is a fragment of it ...
FRAGMENT_SHARE = 0.65
#: ... unless it is a two-wheeler, which really can stand inside a car's box.
TWO_WHEELERS = ("motorcycle", "bicycle")


def _area(b: tuple[int, int, int, int]) -> float:
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def _overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return float(ix * iy)


def _merge(candidates: list["Detection"]) -> list["Detection"]:
    """Class-agnostic non-maximum suppression, then fragment removal."""
    kept: list[Detection] = []
    for det in sorted(candidates, key=lambda d: d.confidence, reverse=True):
        duplicate = False
        for other in kept:
            inter = _overlap(det.box, other.box)
            union = _area(det.box) + _area(other.box) - inter
            if union > 0 and inter / union > MERGE_IOU:
                duplicate = True
                break
        if not duplicate:
            kept.append(det)

    # A box mostly inside a larger one is either a fragment of it (part of
    # one vehicle) or the larger box is a "ghost" drawn round a vehicle and
    # empty road.  Whichever of the two the model is less sure of goes.
    # Two-wheelers are exempt as the inner box: a scooter really can stand
    # inside a car's box.
    dropped: set[int] = set()
    for i, inner in enumerate(kept):
        area = _area(inner.box)
        if area <= 0:
            continue
        for j, outer in enumerate(kept):
            if i == j or i in dropped or j in dropped or _area(outer.box) <= area:
                continue
            if _overlap(inner.box, outer.box) / area <= FRAGMENT_SHARE:
                continue
            if inner.label in TWO_WHEELERS:
                continue
            dropped.add(i if inner.confidence < outer.confidence else j)
    return [det for k, det in enumerate(kept) if k not in dropped]


@dataclass(frozen=True)
class RegionOfInterest:
    """A rectangle in frame fractions, outside which detections are ignored.

    Storing fractions rather than pixels means the ROI survives a change of
    stream resolution, which happens whenever the ESP32-CAM is reconfigured.
    """

    x: float = 0.0
    y: float = 0.0
    width: float = 1.0
    height: float = 1.0

    def pixel_box(self, frame_width: int, frame_height: int) -> tuple[int, int, int, int]:
        left = int(round(self.x * frame_width))
        top = int(round(self.y * frame_height))
        width = int(round(self.width * frame_width))
        height = int(round(self.height * frame_height))
        return (
            max(0, left),
            max(0, top),
            max(1, min(width, frame_width - left)),
            max(1, min(height, frame_height - top)),
        )

    @classmethod
    def from_settings(cls, raw: dict[str, Any] | None) -> "RegionOfInterest":
        raw = raw or {}
        return cls(
            x=float(raw.get("x", 0.0)),
            y=float(raw.get("y", 0.0)),
            width=float(raw.get("width", 1.0)),
            height=float(raw.get("height", 1.0)),
        )


@dataclass
class Detection:
    """One detected vehicle."""

    label: str
    confidence: float
    box: tuple[int, int, int, int]  # x1, y1, x2, y2 in frame pixels


@dataclass
class DetectionResult:
    """The outcome of running the detector on one frame."""

    detections: list[Detection] = field(default_factory=list)
    backend: str = "none"
    #: Mean confidence of the detections, or None when there are none.
    confidence: float | None = None
    roi: RegionOfInterest = field(default_factory=RegionOfInterest)
    detail: str = ""
    processed_at: datetime = field(default_factory=lambda: datetime.now(IST))
    #: Congestion measures (vision.metrics.CongestionMetrics), set by the pipeline.
    metrics: Any = None

    def count(self) -> int:
        return len(self.detections)

    def counts_by_class(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for detection in self.detections:
            counts[detection.label] = counts.get(detection.label, 0) + 1
        return counts

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count(),
            "by_class": self.counts_by_class(),
            "backend": self.backend,
            "confidence": self.confidence,
            "detail": self.detail,
            "processed_at": self.processed_at.isoformat(),
            "metrics": self.metrics.to_dict() if self.metrics is not None else None,
        }


class VehicleDetector:
    """Runs whichever detection backend is available.

    Construction never fails.  :attr:`backend` says what is actually in
    use, and the GUI displays that rather than a generic "AI detection".
    """

    def __init__(
        self,
        model_path: str = "models/yolo11n.pt",
        confidence_threshold: float = 0.35,
        vehicle_classes: tuple[str, ...] | None = DEFAULT_VEHICLE_CLASSES,
        roi: RegionOfInterest | None = None,
        project_root: Path | None = None,
        image_size: int = 640,
        tiles: int = 2,
        tile_overlap: float = 0.25,
    ):
        self.confidence_threshold = float(confidence_threshold)
        self.vehicle_classes = tuple(_norm(c) for c in (vehicle_classes or DEFAULT_VEHICLE_CLASSES))
        self.image_size = int(image_size)
        #: Grid of overlapping tiles also searched (2 = 2x2); 0 or 1 = off.
        self.tiles = max(0, int(tiles))
        self.tile_overlap = min(0.5, max(0.1, float(tile_overlap)))
        self._class_ids: list[int] | None = None
        self.roi = roi or RegionOfInterest()
        self.project_root = project_root or Path.cwd()

        self._model = None
        self._backend = "none"
        self._detail = ""
        self._background = None

        self._load(model_path)

    # -- setup -----------------------------------------------------------

    def _load(self, model_path: str) -> None:
        path = Path(model_path)
        if not path.is_absolute():
            path = self.project_root / path

        if ULTRALYTICS_AVAILABLE and path.exists():
            try:
                self._model = YOLO(str(path))
                self._backend = "yolo"
                names = getattr(self._model, "names", {}) or {}
                # Ask the model only for vehicle classes: faster, and nothing
                # else can reach the count.
                self._class_ids = [i for i, n in names.items() if _norm(n) in self.vehicle_classes] or None
                kept = sorted({_norm(names[i]) for i in self._class_ids or []})
                self._detail = f"YOLO model {path.name} ({', '.join(kept) or 'all classes'})"
                LOGGER.info("Vehicle detector using YOLO (%s)", path.name)
                return
            except Exception as error:  # noqa: BLE001 - bad model file
                LOGGER.warning("Could not load the YOLO model: %s", error)
                self._detail = f"YOLO failed to load: {error}"
        elif ULTRALYTICS_AVAILABLE:
            self._detail = f"YOLO model file {path} is missing"

        if OPENCV_AVAILABLE:
            self._backend = "background_subtraction"
            if not self._detail:
                self._detail = "counting moving blobs (no model)"
            LOGGER.info(
                "Vehicle detector using background subtraction; "
                "counts are coarse estimates"
            )
            return

        self._backend = "none"
        self._detail = "neither ultralytics nor OpenCV is installed"
        LOGGER.info("No vehicle detector available; camera counts disabled")

    @property
    def available(self) -> bool:
        return self._backend != "none"

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def detail(self) -> str:
        return self._detail

    # -- detection -------------------------------------------------------

    def detect(self, frame: Any) -> DetectionResult:
        """Run detection on one frame.  Never raises."""
        if frame is None:
            return DetectionResult(
                backend=self._backend,
                roi=self.roi,
                detail="no frame",
            )

        image = getattr(frame, "image", frame)
        height, width = image.shape[:2]
        left, top, roi_width, roi_height = self.roi.pixel_box(width, height)

        if self._backend == "yolo":
            return self._detect_yolo(image, (left, top, roi_width, roi_height))
        if self._backend == "background_subtraction":
            return self._detect_blobs(
                image, (left, top, roi_width, roi_height)
            )
        return DetectionResult(
            backend="none", roi=self.roi, detail=self._detail
        )

    def _tiles(self, width: int, height: int) -> list[tuple[int, int, int, int]]:
        """Overlapping tiles (x, y, w, h) covering the frame, grid x grid."""
        grid = self.tiles
        if grid <= 1:
            return []
        overlap = self.tile_overlap
        tw = int(round(width / (grid - (grid - 1) * overlap)))
        th = int(round(height / (grid - (grid - 1) * overlap)))
        xs = [round(i * (width - tw) / (grid - 1)) for i in range(grid)]
        ys = [round(i * (height - th) / (grid - 1)) for i in range(grid)]
        return [(int(x), int(y), tw, th) for y in ys for x in xs]

    def _detect_yolo(
        self,
        image: Any,
        box: tuple[int, int, int, int],
    ) -> DetectionResult:
        """YOLO on the whole frame, plus on overlapping tiles when enabled.

        Small or distant vehicles are only a few pixels at the model's input
        size; a tile is magnified before the model sees it, so it finds
        them.  The whole-frame pass keeps large vehicles a tile would cut.
        Every pass is merged class-agnostically: one van seen as ``car``
        and as ``truck`` is one vehicle, not two.
        """
        left, top, roi_width, roi_height = box
        height, width = image.shape[:2]
        windows = [(0, 0, width, height)] + self._tiles(width, height)
        crops = [image[y:y + h, x:x + w] for x, y, w, h in windows]
        try:
            results = self._model.predict(
                crops,
                conf=self.confidence_threshold,
                classes=self._class_ids,
                imgsz=self.image_size,
                agnostic_nms=True,
                verbose=False,
            )
        except Exception as error:  # noqa: BLE001 - inference failure
            return DetectionResult(
                backend="yolo",
                roi=self.roi,
                detail=f"inference failed: {error}",
            )

        candidates: list[Detection] = []
        margin = 3
        for (wx, wy, ww, wh), result in zip(windows, results):
            names = getattr(result, "names", {})
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            is_tile = (ww, wh) != (width, height)
            for item in boxes:
                try:
                    class_id = int(item.cls[0])
                    label = _norm(names.get(class_id, class_id))
                    confidence = float(item.conf[0])
                    x1, y1, x2, y2 = (
                        float(value) for value in item.xyxy[0].tolist()
                    )
                except Exception:  # noqa: BLE001 - unexpected tensor shape
                    continue
                if label not in self.vehicle_classes:
                    continue
                if is_tile and (
                    (x1 <= margin and wx > 0)
                    or (y1 <= margin and wy > 0)
                    or (x2 >= ww - margin and wx + ww < width)
                    or (y2 >= wh - margin and wy + wh < height)
                ):
                    # Cut by an inner tile edge: part of a vehicle that the
                    # neighbouring tile or the whole frame sees in full.
                    continue
                candidates.append(
                    Detection(
                        label=label,
                        confidence=confidence,
                        box=(int(x1 + wx), int(y1 + wy), int(x2 + wx), int(y2 + wy)),
                    )
                )

        detections = []
        for detection in _merge(candidates):
            x1, y1, x2, y2 = detection.box
            centre_x = (x1 + x2) / 2
            centre_y = (y1 + y2) / 2
            if (
                left <= centre_x <= left + roi_width
                and top <= centre_y <= top + roi_height
            ):
                detections.append(detection)

        confidence = (
            sum(item.confidence for item in detections) / len(detections)
            if detections
            else None
        )
        return DetectionResult(
            detections=detections,
            backend="yolo",
            confidence=confidence,
            roi=self.roi,
            detail=f"{len(detections)} vehicle(s) in the region of interest",
        )

    def _detect_blobs(
        self,
        image: Any,
        box: tuple[int, int, int, int],
    ) -> DetectionResult:
        """Count moving regions, with no model.

        This is deliberately conservative.  A parked queue has no motion,
        so a stationary camera view of queued traffic under-counts; the
        result is reported with a low confidence and the caller blends it
        with the simulator count rather than replacing it.
        """
        left, top, roi_width, roi_height = box
        try:
            grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            grey = cv2.GaussianBlur(grey, (5, 5), 0)
            region = grey[top : top + roi_height, left : left + roi_width]

            if self._background is None or self._background.shape != region.shape:
                self._background = region.astype("float32")
                return DetectionResult(
                    backend="background_subtraction",
                    roi=self.roi,
                    detail="learning the background",
                )

            cv2.accumulateWeighted(region, self._background, 0.05)
            difference = cv2.absdiff(
                region, cv2.convertScaleAbs(self._background)
            )

            threshold = cv2.threshold(
                difference, 25, 255, cv2.THRESH_BINARY
            )[1]
            threshold = cv2.dilate(threshold, None, iterations=2)
            contours, _ = cv2.findContours(
                threshold.copy(),
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE,
            )
        except Exception as error:  # noqa: BLE001 - frame shape surprises
            return DetectionResult(
                backend="background_subtraction",
                roi=self.roi,
                detail=f"background subtraction failed: {error}",
            )

        detections: list[Detection] = []
        # A moving vehicle at this distance covers a noticeable area; the
        # minimum rejects lamp flicker and pedestrians at the frame edge.
        minimum_area = max(220, int(0.0009 * roi_width * roi_height))

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < minimum_area:
                continue
            x, y, width, height = cv2.boundingRect(contour)
            aspect = width / max(1, height)
            if not 0.35 <= aspect <= 4.0:
                continue
            detections.append(
                Detection(
                    label="vehicle",
                    confidence=0.35,
                    box=(left + x, top + y, left + x + width, top + y + height),
                )
            )

        return DetectionResult(
            detections=detections,
            backend="background_subtraction",
            confidence=0.35 if detections else None,
            roi=self.roi,
            detail=(
                f"{len(detections)} moving region(s); "
                f"coarse estimate, not a vehicle count"
            ),
        )


class NullDetector:
    """A detector that always reports nothing, for ``vision.enabled: false``."""

    backend = "none"
    available = False
    detail = "vision disabled in configuration"
    roi = RegionOfInterest()

    def detect(self, frame: Any) -> DetectionResult:
        return DetectionResult(backend="none", detail=self.detail)
