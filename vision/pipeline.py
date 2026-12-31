"""The camera pipeline: stream, detect, attribute to one junction.

The pipeline is the piece an operator actually sees, and the piece that has
to behave well when nothing is plugged in.  Its contract:

* It runs on its own thread, so a stalled stream or a slow model never
  stalls the control loop.
* It attributes detections to exactly one junction -- the one currently
  selected -- and never to more than one.
* Assigning the camera to a different junction changes only the
  attribution.  It does not move the camera, and it does not reset
  anything.
* When the camera is unavailable, :meth:`CameraPipeline.status` says so and
  the junctions all keep using simulator observations.

The pipeline does not decide traffic.  It produces counts; the agents
decide what to do with them.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable

from controller.observation import IST
from controller.state_store import CameraStatus
from vision.camera_stream import CameraConfig, CameraStream, OPENCV_AVAILABLE
from vision.capture import FrameTransform, SnapshotSource, snapshot_url_for
from vision.detector import (
    DetectionResult,
    NullDetector,
    RegionOfInterest,
    VehicleDetector,
)
from vision.metrics import CongestionEstimator

LOGGER = logging.getLogger(__name__)

@dataclass(frozen=True)
class CameraReading:
    """What one snapshot says about the approach the camera watches."""

    junction_id: str
    approach: str
    count: int
    by_class: dict[str, int]
    confidence: float
    #: Vehicles seen stopped; None until two snapshots show motion.
    queued: int | None
    #: How far back the queue reaches; None without a calibration.
    queue_length_m: float | None
    #: Snapshot number, so a consumer can tell a new reading from an old one.
    sequence: int
    #: time.monotonic() when the frame was taken.
    taken_at: float


#: How a reading reaches the controller, injected by the app.
ObservationSink = Callable[[CameraReading], None]


@dataclass
class CameraAssignment:
    """Which junction the camera's detections are credited to."""

    junction_id: str | None = None
    assigned_at: datetime | None = None
    #: Sequence number at the moment of assignment, so the GUI can tell how
    #: many detections have been attributed since.
    detections_since: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "junction_id": self.junction_id,
            "assigned_at": (
                self.assigned_at.isoformat() if self.assigned_at else None
            ),
            "detections_since": self.detections_since,
        }


class CameraPipeline:
    """Runs the stream and the detector, and publishes counts."""

    def __init__(
        self,
        vision_config: dict[str, Any],
        *,
        project_root: Any = None,
        sink: ObservationSink | None = None,
    ):
        self.config = vision_config or {}
        self.enabled = bool(self.config.get("enabled", True))
        self.sink = sink

        self.camera_config = CameraConfig.from_settings(self.config)
        self.roi = RegionOfInterest.from_settings(self.config.get("roi"))

        capture = self.config.get("capture") or {}
        self.transform = FrameTransform.from_settings(capture)
        #: Seconds between detection snapshots.
        self.interval_s = max(
            0.2, float(capture.get("interval_s", self.config.get("process_interval_s", 1.0)))
        )
        self.capture_mode = str(capture.get("mode", "stream")).lower()
        if self.capture_mode == "snapshot":
            url = str(capture.get("snapshot_url") or snapshot_url_for(self.camera_config.stream_url))
            self._stream: CameraStream | SnapshotSource = SnapshotSource(
                url, self.interval_s, self.transform,
                frame_timeout_s=self.camera_config.frame_timeout_s,
            )
        else:
            self.capture_mode = "stream"
            self._stream = CameraStream(self.camera_config, self.transform)
        if self.enabled:
            self._detector: VehicleDetector | NullDetector = VehicleDetector(
                model_path=str(
                    self.config.get("model_path", "models/yolo11n.pt")
                ),
                confidence_threshold=float(
                    self.config.get("confidence_threshold", 0.35)
                ),
                vehicle_classes=tuple(
                    self.config.get("vehicle_classes", ())
                )
                or None,
                roi=self.roi,
                project_root=project_root,
                image_size=int(self.config.get("image_size", 640)),
                tiles=int(self.config.get("tiles", 2)),
                tile_overlap=float(self.config.get("tile_overlap", 0.25)),
            )
        else:
            self._detector = NullDetector()

        self.estimator = CongestionEstimator(self.config)

        self.assignment = CameraAssignment(
            junction_id=self.config.get("active_camera_junction") or None
        )

        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._last_result: DetectionResult | None = None
        self._processed = 0
        self._attributed = 0
        self._detail = "not started"
        self._started = False
        self._last_sequence = -1
        #: The newest snapshot with its detections drawn on, as JPEG bytes.
        self._annotated: bytes | None = None
        self._annotated_at: datetime | None = None
        self._last_detect_ms: float | None = None

    # -- properties ------------------------------------------------------

    @property
    def detector_backend(self) -> str:
        return getattr(self._detector, "backend", "none")

    @property
    def detector_detail(self) -> str:
        return getattr(self._detector, "detail", "")

    @property
    def available(self) -> bool:
        return self._stream.available and getattr(self._detector, "available", False)


    # -- lifecycle -------------------------------------------------------

    def start(self, junction_ids: list[str]) -> CameraStatus:
        """Start streaming.  Returns a status that is honest about failure."""
        if not self.enabled:
            self._detail = "vision disabled in configuration"
            return self.status()

        if self.assignment.junction_id is None and junction_ids:
            # Default to the first configured junction rather than none, so
            # a camera that is attached has somewhere to send its counts.
            self.assignment.junction_id = junction_ids[0]

        self._stream.start()
        self._started = True

        # Start the worker even when the board is not there yet: the reader
        # keeps retrying, and a camera plugged in mid-run must be detected
        # on, not just streamed.
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run,
            name="camera-pipeline",
            daemon=True,
        )
        self._thread.start()
        return self.status()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._stream.stop()
        self._started = False

    # -- assignment ------------------------------------------------------

    def assign(self, junction_id: str | None) -> CameraAssignment:
        """Point the stream at a junction.  Logical only, never physical.

        Returns the new assignment so the caller can log it.  Assigning the
        camera to the junction it already serves is a no-op.
        """
        with self._lock:
            if junction_id == self.assignment.junction_id:
                return self.assignment
            previous = self.assignment.junction_id
            self.assignment = CameraAssignment(
                junction_id=junction_id,
                assigned_at=datetime.now(IST),
            )
            self._detail = (
                f"assigned to {junction_id or 'nothing'} "
                f"(was {previous or 'nothing'})"
            )
        LOGGER.info(
            "Camera assignment changed: %s -> %s (the physical camera does "
            "not move)",
            previous,
            junction_id,
        )
        return self.assignment

    # -- status ----------------------------------------------------------

    def status(self) -> CameraStatus:
        with self._lock:
            last = self._last_result
            attributed = self._attributed
            processed = self._processed

        stream_status = self._stream.current_status()

        available = (
            self.enabled
            and stream_status.available
            and getattr(self._detector, "available", False)
            and self.assignment.junction_id is not None
        )

        if not self.enabled:
            detail = "vision disabled in configuration"
        elif not stream_status.available:
            detail = stream_status.detail
        elif not getattr(self._detector, "available", False):
            detail = self.detector_detail
        elif self.assignment.junction_id is None:
            detail = "camera is not assigned to any junction"
        else:
            detail = (
                f"{self.detector_backend} -> {self.assignment.junction_id}"
                f"; {attributed} observation(s) applied"
            )

        return CameraStatus(
            available=available,
            assigned_junction=self.assignment.junction_id,
            stream_url=self.camera_config.stream_url,
            frames=processed,
            last_frame_at=stream_status.last_frame_at,
            last_detections=(
                last.counts_by_class() if last else {}
            ),
            confidence=last.confidence if last else None,
            metrics=(last.metrics.to_dict() if last and last.metrics is not None else {}),
            detail=detail,
        )


    # -- for the live view -------------------------------------------------

    def latest_frame(self):
        """The newest frame from the camera (shaped, and raw), or None."""
        return self._stream.latest()

    def annotated_jpeg(self) -> tuple[bytes | None, datetime | None]:
        with self._lock:
            return self._annotated, self._annotated_at

    def describe(self) -> dict[str, Any]:
        """Settings and counters for the live view's status panel."""
        with self._lock:
            last = self._last_result
            processed = self._processed
            attributed = self._attributed
            detect_ms = self._last_detect_ms
        frame = self._stream.latest()
        return {
            "mode": self.capture_mode,
            "interval_s": self.interval_s,
            "transform": self.transform.describe(),
            "stream_url": self.camera_config.stream_url,
            "frame_size": [frame.width, frame.height] if frame else None,
            "raw_size": ([int(frame.raw.shape[1]), int(frame.raw.shape[0])]
                         if frame is not None and getattr(frame, "raw", None) is not None else None),
            "detector": self.detector_detail,
            "detect_ms": None if detect_ms is None else round(detect_ms),
            "snapshots": processed,
            "readings_sent": attributed,
            "unique_vehicles": self.estimator.unique_vehicles,
            "junction": self.assignment.junction_id,
            "approach": str(self.config.get("camera_approach", "NORTH")).upper(),
            "metrics": last.metrics.to_dict(with_vehicles=True) if last is not None and last.metrics is not None else {},
        }

    # -- worker ----------------------------------------------------------

    def _run(self) -> None:
        """Take a snapshot every ``interval_s`` and detect on it."""
        while not self._stop.is_set():
            started = time.monotonic()
            frame = self._stream.latest()
            if frame is None or frame.sequence == self._last_sequence:
                self._stop.wait(0.1 if frame is None else 0.05)
                continue
            self._last_sequence = frame.sequence

            result = self._detector.detect(frame)
            image = getattr(frame, "image", None)
            if image is not None and result.backend != "none":
                height, width = image.shape[:2]
                result.metrics = self.estimator.measure(
                    result.detections, width, height,
                    roi_box=self.roi.pixel_box(width, height),
                    # Blob boxes jump frame to frame: too coarse to track.
                    track=result.backend == "yolo",
                )
            annotated = self._draw(image, result)

            with self._lock:
                self._last_result = result
                self._processed += 1
                self._last_detect_ms = (time.monotonic() - started) * 1000
                if annotated is not None:
                    self._annotated, self._annotated_at = annotated, datetime.now(IST)
                junction_id = self.assignment.junction_id

            # An empty frame is news only from a model that sees parked
            # vehicles too; blob counting cannot see a standing queue.
            if junction_id is not None and (result.count() > 0 or result.backend == "yolo"):
                self._publish(junction_id, result, frame.sequence, started)

            self._stop.wait(max(0.0, self.interval_s - (time.monotonic() - started)))

    def _draw(self, image: Any, result: DetectionResult) -> bytes | None:
        if image is None or not OPENCV_AVAILABLE:
            return None
        try:
            import cv2  # type: ignore

            from vision.annotate import draw

            height, width = image.shape[:2]
            junction = self.assignment.junction_id or "-"
            approach = str(self.config.get("camera_approach", "NORTH")).upper()
            picture = draw(
                image, result.detections, result.metrics,
                roi_box=self.roi.pixel_box(width, height),
                calibration=self.estimator.calibration,
                title=f"{junction} {approach}",
            )
            ok, data = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 85])
            return data.tobytes() if ok else None
        except Exception as error:  # noqa: BLE001 - drawing must not stop detection
            LOGGER.debug("Could not draw detections: %s", error)
            return None

    def _publish(self, junction_id: str, result: DetectionResult, sequence: int = 0,
                 taken_at: float | None = None) -> None:
        """Send the count to the junction the camera is assigned to.

        The whole count is attributed to a single approach: the one the
        camera is pointed at.  With one camera there is no way to tell
        which approach a vehicle is on, so claiming otherwise would be
        inventing information.  The configured approach is recorded in the
        vision configuration as ``camera_approach``.
        """
        approach = str(self.config.get("camera_approach", "NORTH")).upper()
        confidence = result.confidence or 0.0

        if self.sink is None:
            return

        try:
            metrics = result.metrics
            self.sink(
                CameraReading(
                    junction_id=junction_id,
                    approach=approach,
                    count=result.count(),
                    by_class=(dict(metrics.by_class) if metrics is not None else result.counts_by_class()),
                    confidence=confidence,
                    queued=metrics.queued if metrics is not None else None,
                    queue_length_m=metrics.queue_length_m if metrics is not None else None,
                    sequence=sequence,
                    taken_at=taken_at if taken_at is not None else time.monotonic(),
                )
            )
            with self._lock:
                self._attributed += 1
        except Exception as error:  # noqa: BLE001 - a sink bug must not kill us
            LOGGER.debug("Could not apply a camera observation: %s", error)


def describe_vision(vision_config: dict[str, Any]) -> dict[str, Any]:
    """Report what the vision stack can actually do on this machine.

    Used by ``python main.py --check`` so nobody has to guess whether a missing feed is a bug or an absent
    dependency.
    """
    return {
        "enabled": bool(vision_config.get("enabled", True)),
        "opencv": OPENCV_AVAILABLE,
        "ultralytics": _ultralytics_available(),
        "stream_url": vision_config.get("stream_url", ""),
        "note": (
            "Without a camera the junctions all use simulated observations; "
            "nothing is disabled or degraded in the control loop."
        ),
    }


def _ultralytics_available() -> bool:
    from vision import detector

    return detector.ULTRALYTICS_AVAILABLE
