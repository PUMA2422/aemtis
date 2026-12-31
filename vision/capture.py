"""Fixed frame geometry, and snapshot polling of the ESP32-CAM.

Every frame the host uses -- for detection, for the live view -- first goes
through one :class:`FrameTransform`, so the detector always sees the same
picture whatever the board sends:

1. **rotate**  0, 90, 180 or 270 degrees clockwise (a camera mounted on its
   side or upside down);
2. **flip**    mirror left-right and/or top-bottom;
3. **crop**    a pixel rectangle ``[x, y, width, height]`` of the rotated
   image -- the part of the view that is the road;
4. **resize**  to a fixed ``[width, height]``, so the region of interest,
   the calibration and the detector input do not change if the board's
   resolution does.

Two ways to get frames (``vision.capture.mode``):

``stream``    (default) keep the MJPEG stream open; the live view runs at the
              camera's frame rate and detection takes the newest frame every
              ``interval_s``.  The ESP32's web server serves one client at a
              time, so this is the only way to have both a live view and
              detection.
``snapshot``  fetch ``/snapshot`` every ``interval_s`` and nothing else: the
              least Wi-Fi traffic, but the live view only changes once per
              interval.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from urllib.parse import urlparse, urlunparse
from urllib.request import Request, urlopen

from controller.observation import IST
from controller.state_store import CameraStatus

LOGGER = logging.getLogger(__name__)

try:
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    OPENCV_AVAILABLE = True
except ImportError:  # pragma: no cover
    cv2 = None
    np = None
    OPENCV_AVAILABLE = False


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FrameTransform:
    rotate: int = 0
    flip_horizontal: bool = False
    flip_vertical: bool = False
    #: [x, y, width, height] in pixels of the rotated, flipped image.
    crop: tuple[int, int, int, int] | None = None
    #: [width, height] of the output.
    resize: tuple[int, int] | None = None

    @classmethod
    def from_settings(cls, raw: dict[str, Any] | None) -> "FrameTransform":
        raw = raw or {}
        rotate = int(raw.get("rotate", 0)) % 360
        if rotate not in (0, 90, 180, 270):
            LOGGER.warning("vision.capture.rotate must be 0, 90, 180 or 270; got %s, using 0", rotate)
            rotate = 0
        crop = raw.get("crop")
        resize = raw.get("resize")
        return cls(
            rotate=rotate,
            flip_horizontal=bool(raw.get("flip_horizontal", False)),
            flip_vertical=bool(raw.get("flip_vertical", False)),
            crop=tuple(int(v) for v in crop) if crop and len(crop) == 4 else None,  # type: ignore[arg-type]
            resize=tuple(int(v) for v in resize) if resize and len(resize) == 2 else None,  # type: ignore[arg-type]
        )

    @property
    def identity(self) -> bool:
        return not (self.rotate or self.flip_horizontal or self.flip_vertical or self.crop or self.resize)

    def apply(self, image: Any) -> Any:
        if image is None or self.identity or cv2 is None:
            return image
        if self.rotate == 90:
            image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        elif self.rotate == 180:
            image = cv2.rotate(image, cv2.ROTATE_180)
        elif self.rotate == 270:
            image = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
        if self.flip_horizontal and self.flip_vertical:
            image = cv2.flip(image, -1)
        elif self.flip_horizontal:
            image = cv2.flip(image, 1)
        elif self.flip_vertical:
            image = cv2.flip(image, 0)
        if self.crop is not None:
            h, w = image.shape[:2]
            x, y, cw, ch = self.crop
            x0, y0 = max(0, min(w - 1, x)), max(0, min(h - 1, y))
            x1, y1 = max(x0 + 1, min(w, x + cw)), max(y0 + 1, min(h, y + ch))
            image = image[y0:y1, x0:x1]
        if self.resize is not None:
            image = cv2.resize(image, self.resize, interpolation=cv2.INTER_AREA)
        return image

    def describe(self) -> str:
        if self.identity:
            return "as received"
        parts = []
        if self.rotate:
            parts.append(f"rotate {self.rotate}°")
        if self.flip_horizontal:
            parts.append("mirror")
        if self.flip_vertical:
            parts.append("flip")
        if self.crop:
            parts.append("crop {}x{} at ({},{})".format(self.crop[2], self.crop[3], self.crop[0], self.crop[1]))
        if self.resize:
            parts.append(f"resize {self.resize[0]}x{self.resize[1]}")
        return ", ".join(parts)


def snapshot_url_for(stream_url: str) -> str:
    """``http://h:81/stream`` -> ``http://h:81/snapshot`` (the sketch serves both)."""
    parsed = urlparse(stream_url)
    path = parsed.path.rsplit("/", 1)[0] + "/snapshot"
    return urlunparse(parsed._replace(path=path, query=""))


# ---------------------------------------------------------------------------
# Snapshot polling
# ---------------------------------------------------------------------------


@dataclass
class Frame:
    """One frame: ``image`` after the transform, ``raw`` as the board sent it."""

    image: Any
    raw: Any
    captured_at: datetime
    width: int
    height: int
    sequence: int

    @property
    def age_s(self) -> float:
        return (datetime.now(IST) - self.captured_at).total_seconds()


class SnapshotSource:
    """Fetches one JPEG every ``interval_s``.  Same interface as CameraStream."""

    def __init__(self, url: str, interval_s: float, transform: FrameTransform,
                 timeout_s: float = 3.0, frame_timeout_s: float = 3.0):
        self.url = url
        self.interval_s = max(0.1, float(interval_s))
        self.transform = transform
        self.timeout_s = timeout_s
        self.frame_timeout_s = frame_timeout_s
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._latest: Frame | None = None
        self._sequence = 0
        self._available = False
        self._detail = "camera not started"
        self._failures = 0

    @property
    def configured(self) -> bool:
        return bool(self.url)

    @property
    def available(self) -> bool:
        return self._available

    def start(self) -> CameraStatus:
        if not self.configured:
            self._detail = "no snapshot URL configured; camera disabled"
            return self.current_status()
        if not OPENCV_AVAILABLE:
            self._detail = "OpenCV is not installed; every junction uses simulated observations"
            return self.current_status()
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._detail = f"fetching {self.url}"
            self._thread = threading.Thread(target=self._run, name="camera-snapshot", daemon=True)
            self._thread.start()
            deadline = time.monotonic() + self.timeout_s + 0.5
            while time.monotonic() < deadline and not self._available and self._detail.startswith("fetching"):
                time.sleep(0.05)
        return self.current_status()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.timeout_s + 1.0)
            self._thread = None
        self._available = False

    def latest(self) -> Frame | None:
        with self._lock:
            frame = self._latest
        if frame is None or frame.age_s > max(self.frame_timeout_s, self.interval_s) * 3:
            return None
        return frame

    def current_status(self) -> CameraStatus:
        with self._lock:
            frame = self._latest
            frames = self._sequence
        return CameraStatus(
            available=self._available,
            frames=frames,
            last_frame_at=frame.captured_at if frame else None,
            detail=self._detail,
        )

    def _run(self) -> None:
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                request = Request(self.url, headers={"User-Agent": "AEMTIS"})
                with urlopen(request, timeout=self.timeout_s) as response:  # noqa: S310 - local camera URL
                    data = response.read()
                raw = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
                if raw is None:
                    raise ValueError("not a JPEG")
                image = self.transform.apply(raw)
                with self._lock:
                    self._sequence += 1
                    h, w = image.shape[:2]
                    self._latest = Frame(image, raw, datetime.now(IST), int(w), int(h), self._sequence)
                self._available = True
                self._failures = 0
                self._detail = "snapshots"
            except Exception as error:  # noqa: BLE001 - absent board, Wi-Fi drop, bad frame
                self._failures += 1
                if self._failures >= 3:
                    self._available = False
                self._detail = f"snapshot failed ({self._failures}x): {error}"
            self._stop.wait(max(0.0, self.interval_s - (time.monotonic() - started)))


__all__ = ["Frame", "FrameTransform", "SnapshotSource", "snapshot_url_for"]
