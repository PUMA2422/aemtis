"""Pretend to be the ESP32-CAM, serving a photo, a folder of photos or a video.

The application cannot tell it from the real board: it serves the same
three endpoints as firmware/esp32_cam_stream (MJPEG ``/stream``, one JPEG at
``/snapshot``, JSON ``/status``).  Use it to try the whole camera path --
capture, detection, the camera page, the controller -- with no hardware.

Usage:
    python scripts/fake_esp32_cam.py road.jpg
    python scripts/fake_esp32_cam.py traffic.mp4 --fps 10
    python scripts/fake_esp32_cam.py photos/ --every 5      # next photo every 5 s

Then point the application at it, in config/application.yaml:
    vision:
      stream_url: "http://127.0.0.1:8081/stream"

Ctrl-C stops it.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

try:
    import cv2  # type: ignore
except ImportError:
    print("OpenCV is not installed:  pip install ultralytics  (brings OpenCV with it)")
    raise SystemExit(1)

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class Source:
    """Produces the current frame as JPEG bytes."""

    def __init__(self, path: Path, fps: float, every: float, width: int | None):
        self.fps = fps
        self.every = every
        self.width = width
        self.lock = threading.Lock()
        self.jpeg: bytes = b""
        self.frames = 0
        self.started = time.monotonic()
        if path.is_dir():
            self.images = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_TYPES)
            if not self.images:
                raise SystemExit(f"no images in {path}")
            self.video = None
        elif path.suffix.lower() in IMAGE_TYPES:
            self.images = [path]
            self.video = None
        else:
            self.images = []
            self.video = cv2.VideoCapture(str(path))
            if not self.video.isOpened():
                raise SystemExit(f"cannot open {path}")
        threading.Thread(target=self._run, daemon=True).start()

    def _encode(self, image) -> None:
        if self.width and image.shape[1] != self.width:
            h = int(image.shape[0] * self.width / image.shape[1])
            image = cv2.resize(image, (self.width, h), interpolation=cv2.INTER_AREA)
        ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if ok:
            with self.lock:
                self.jpeg = data.tobytes()
                self.frames += 1

    def _run(self) -> None:
        index = -1
        while True:
            if self.video is not None:
                ok, image = self.video.read()
                if not ok:
                    self.video.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                self._encode(image)
                time.sleep(1.0 / self.fps)
            else:
                wanted = int((time.monotonic() - self.started) / self.every) % len(self.images)
                if wanted != index:
                    index = wanted
                    image = cv2.imread(str(self.images[index]))
                    if image is not None:
                        self._encode(image)
                time.sleep(0.1)

    def current(self) -> bytes:
        with self.lock:
            return self.jpeg


def make_handler(source: Source):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):  # noqa: N802
            path = self.path.split("?", 1)[0]
            try:
                if path == "/snapshot":
                    body = source.current()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif path == "/stream":
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.end_headers()
                    while True:
                        body = source.current()
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(body))
                        self.wfile.write(body + b"\r\n")
                        time.sleep(1.0 / source.fps)
                elif path in ("/status", "/"):
                    body = json.dumps({
                        "firmware": "fake-esp32-cam", "camera_ready": True,
                        "frames_served": source.frames, "uptime_s": round(time.monotonic() - source.started),
                    }).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", help="an image, a folder of images, or a video")
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--fps", type=float, default=10.0, help="stream frame rate")
    parser.add_argument("--every", type=float, default=5.0, help="seconds per photo, for a folder")
    parser.add_argument("--width", type=int, default=None,
                        help="resize frames to this width (the board sends 640)")
    args = parser.parse_args()

    source = Source(Path(args.source), args.fps, args.every, args.width)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(source))
    server.daemon_threads = True
    print(f"Fake ESP32-CAM on http://127.0.0.1:{args.port}/stream  (snapshot: /snapshot)")
    print('Set vision.stream_url to that address.  Ctrl-C stops.')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
