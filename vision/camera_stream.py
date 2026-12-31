"""ESP32-CAM stream reader.

The camera is optional and, on this machine, absent.  Every failure mode
here -- no OpenCV, no camera, wrong URL, a stream that stops mid-run --
produces a :class:`CameraStatus` that says so, and returns ``None`` frames.
Nothing raises, and nothing blocks the control loop.

Two reasons this is a separate module rather than part of the detector:

1. The stream protocol (MJPEG over HTTP) and the detection model are
   independently replaceable, and the specification asks for the stream
   method to be documented and stable.
2. A stalled stream must be detectable on its own.  If reading and
   detecting were one object, a hang in one would look like a hang in the
   other.
"""

from __future__ import annotations

import logging
import socket
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from urllib.parse import urlparse

from controller.observation import IST
from controller.state_store import CameraStatus
from vision.capture import Frame, FrameTransform

LOGGER = logging.getLogger(__name__)

try:  # OpenCV is optional.
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    OPENCV_AVAILABLE = True
except ImportError:  # pragma: no cover - the normal case without hardware
    cv2 = None
    np = None
    OPENCV_AVAILABLE = False

#: How long to wait for an ESP32-CAM to accept a TCP connection before
#: concluding it is not there.  The board answers within a frame or two when
#: it is powered and on the network.
_HOST_TIMEOUT_S = 2.0


@dataclass
class CameraConfig:
    stream_url: str = ""
    frame_timeout_s: float = 3.0
    process_interval_s: float = 0.5
    #: Some ESP32-CAM firmwares need a warm-up request before the stream
    #: produces frames; this is the delay after opening before the first read.
    warmup_s: float = 0.5
    width: int = 640
    height: int = 480
    #: Seconds between attempts to reopen a stream that is not up.  Zero
    #: disables the retry, leaving the camera unavailable for the run.
    reconnect_interval_s: float = 10.0
    #: Consecutive failed reads before an open stream is treated as lost
    #: and reopened.  A powered board that drops off the network looks
    #: like this: the capture stays "open" but returns nothing.
    max_consecutive_failures: int = 40

    @classmethod
    def from_settings(cls, vision: dict[str, Any]) -> "CameraConfig":
        return cls(
            stream_url=str(vision.get("stream_url", "")),
            frame_timeout_s=float(vision.get("frame_timeout_s", 3.0)),
            process_interval_s=float(vision.get("process_interval_s", 0.5)),
            warmup_s=float(vision.get("warmup_s", 0.5)),
            width=int(vision.get("frame_width", 640)),
            height=int(vision.get("frame_height", 480)),
            reconnect_interval_s=float(
                vision.get("reconnect_interval_s", 10.0)
            ),
            max_consecutive_failures=int(
                vision.get("max_consecutive_failures", 40)
            ),
        )


class CameraStream:
    """Reads frames from an MJPEG stream in a background thread.

    The thread exists so a slow or dead stream cannot stall the control
    loop.  :meth:`latest` returns the most recent frame, or ``None``.
    """

    def __init__(self, config: CameraConfig, transform: FrameTransform | None = None):
        self.config = config
        self.transform = transform or FrameTransform()
        self._capture: Any = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._latest: Frame | None = None
        self._sequence = 0
        self._frames = 0
        self._failures = 0
        self._available = False
        self._detail = "camera not started"
        self._last_error: str | None = None

    # -- configuration checks -------------------------------------------

    @property
    def configured(self) -> bool:
        return bool(self.config.stream_url)

    @property
    def available(self) -> bool:
        return self._available

    # -- lifecycle -------------------------------------------------------

    def start(self) -> CameraStatus:
        """Open the stream if possible.  Returns the current status."""
        if not self.configured:
            return self._status(
                available=False,
                detail="no stream URL configured; camera disabled",
            )

        if not OPENCV_AVAILABLE:
            return self._status(
                available=False,
                detail=(
                    "OpenCV is not installed, so the stream cannot be read; "
                    "every junction uses simulated observations"
                ),
            )

        if self._thread is not None and self._thread.is_alive():
            return self._status(available=self._available)

        self._stop.clear()
        # The probe and the open both happen on the reader thread, so say
        # what is being attempted rather than leaving the pre-start "not
        # started" detail in place.
        self._detail = f"connecting to {self.config.stream_url}"
        self._thread = threading.Thread(
            target=self._reader,
            name="camera-stream",
            daemon=True,
        )
        self._thread.start()

        # Wait out one probe so the first status is honest: either the
        # stream is up, or it is reported as absent, before the run starts.
        deadline = time.monotonic() + _HOST_TIMEOUT_S + 1.0
        while time.monotonic() < deadline:
            if self._available or self._detail != f"connecting to {self.config.stream_url}":
                break
            time.sleep(0.1)

        return self.current_status()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        capture = self._capture
        self._capture = None
        if capture is not None:
            try:
                capture.release()
            except Exception:  # noqa: BLE001
                pass
        self._available = False

    # -- reading ---------------------------------------------------------

    def latest(self) -> Frame | None:
        """The most recent frame, or ``None`` if there is not a usable one."""
        with self._lock:
            frame = self._latest
        if frame is None:
            return None
        if frame.age_s > self.config.frame_timeout_s * 3:
            # A frame this old is not evidence of anything current.
            return None
        return frame

    def current_status(self) -> CameraStatus:
        with self._lock:
            frame = self._latest
            frames = self._frames

        return CameraStatus(
            available=self._available,
            frames=frames,
            last_frame_at=frame.captured_at if frame else None,
            detail=self._detail,
        )

    # -- worker ----------------------------------------------------------

    def _reader(self) -> None:
        """Keep a stream open for the life of the run, reopening it if lost.

        The loop never exits on failure.  A camera that is absent at
        start-up, or that drops off the Wi-Fi mid-run, is a state to
        report; it is not a reason to stop trying, because the point of the
        retry is that the operator can plug the board in while the run
        continues.
        """
        while not self._stop.is_set():
            if not self._host_reachable():
                self._wait_before_retry()
                continue

            if not self._open():
                self._wait_before_retry()
                continue

            self._pump()

            if self._stop.is_set():
                return
            self._wait_before_retry()

    def _host_reachable(self) -> bool:
        """Check the TCP endpoint before handing the URL to OpenCV.

        This is not a networking nicety.  ``cv2.VideoCapture`` on an
        unreachable host writes its failure to the process's stderr from
        inside FFmpeg, which no Python logger can suppress -- every attempt
        would print a ``[tcp ...] Connection failed`` line no matter how
        the application configures logging.  Probing the socket first means
        OpenCV is only ever asked to open something that answers.

        A probe cannot tell an MJPEG stream from any other open port, so it
        is only a filter, not a guarantee: the open can still fail, and
        that path is reported as before.
        """
        parsed = urlparse(self.config.stream_url)
        host = parsed.hostname
        if not host:
            self._status(
                available=False,
                detail=f"stream URL {self.config.stream_url!r} has no host",
            )
            return False
        port = parsed.port or (443 if parsed.scheme == "https" else 80)

        try:
            with socket.create_connection((host, port), timeout=_HOST_TIMEOUT_S):
                pass
        except OSError:
            self._status(
                available=False,
                detail=(
                    f"{host}:{port} is not reachable; the camera is absent "
                    f"or not on the network, so simulated observations are used"
                ),
            )
            return False
        return True

    def _open(self) -> bool:
        url = self.config.stream_url
        try:
            capture = cv2.VideoCapture(url)
        except Exception as error:  # noqa: BLE001 - any backend failure
            self._status(available=False, detail=f"stream error: {error}")
            return False

        if not capture.isOpened():
            self._status(
                available=False,
                detail=f"could not open {url}; no frames will be used",
            )
            try:
                capture.release()
            except Exception:  # noqa: BLE001
                pass
            return False

        self._capture = capture
        self._status(available=True, detail="stream open")
        time.sleep(self.config.warmup_s)
        return True

    def _pump(self) -> None:
        """Read frames until the stream fails or the run stops."""
        capture = self._capture
        if capture is None:
            return

        failures = 0
        try:
            while not self._stop.is_set():
                ok, image = capture.read()
                if not ok or image is None:
                    failures += 1
                    self._failures += 1
                    if failures >= self.config.max_consecutive_failures:
                        self._status(
                            available=False,
                            detail=(
                                f"stream stopped delivering frames after "
                                f"{failures} reads; reconnecting"
                            ),
                        )
                        return
                    self._status(
                        available=self._available,
                        detail=(
                            f"stream open but no frames "
                            f"({failures} failed reads)"
                        ),
                    )
                    time.sleep(self.config.process_interval_s)
                    continue

                failures = 0
                self._sequence += 1
                shaped = self.transform.apply(image)
                height, width = shaped.shape[:2]
                frame = Frame(
                    image=shaped,
                    raw=image,
                    captured_at=datetime.now(IST),
                    width=int(width),
                    height=int(height),
                    sequence=self._sequence,
                )
                with self._lock:
                    self._latest = frame
                    self._frames += 1
                self._available = True
                self._detail = "streaming"
                # No sleep: read() blocks until the board sends the next
                # frame.  Sleeping here would let frames queue up inside
                # OpenCV, and "latest" would drift seconds behind.
        except Exception as error:  # noqa: BLE001 - keep the app alive
            self._status(available=False, detail=f"stream stopped: {error}")
        finally:
            self._release()

    def _release(self) -> None:
        capture = self._capture
        self._capture = None
        if capture is None:
            return
        try:
            capture.release()
        except Exception:  # noqa: BLE001
            pass

    def _wait_before_retry(self) -> None:
        delay = self.config.reconnect_interval_s
        if delay <= 0:
            # Retrying is disabled: park until stopped, rather than spin.
            self._stop.wait()
            return
        self._stop.wait(delay)

    def _status(self, available: bool, detail: str) -> CameraStatus:
        self._available = available
        self._detail = detail
        return self.current_status()


def probe_stream(url: str, timeout_s: float = 3.0) -> dict[str, Any]:
    """Check whether a stream is reachable, without keeping it open.

    Used by the GUI's camera panel so an operator can test a URL before
    relying on it, and by the runbook to verify a wired-up ESP32-CAM.
    """
    if not url:
        return {"available": False, "detail": "no URL given"}
    if not OPENCV_AVAILABLE:
        return {"available": False, "detail": "OpenCV is not installed"}

    capture = None
    try:
        capture = cv2.VideoCapture(url)
        if not capture.isOpened():
            return {"available": False, "detail": "could not open the stream"}
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            ok, frame = capture.read()
            if ok and frame is not None:
                height, width = frame.shape[:2]
                return {
                    "available": True,
                    "width": int(width),
                    "height": int(height),
                    "detail": "frame received",
                }
            time.sleep(0.1)
        return {"available": False, "detail": "no frame within the timeout"}
    except Exception as error:  # noqa: BLE001
        return {"available": False, "detail": str(error)}
    finally:
        if capture is not None:
            try:
                capture.release()
            except Exception:  # noqa: BLE001
                pass
