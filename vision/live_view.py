"""A local web page for the camera: live stream, detections, numbers.

Served on ``http://127.0.0.1:<port>/`` (``vision.view``) while a run with the
camera is going.  It binds to the loopback address only, so nothing on the
network can open it.

=====================  ===================================================
``/``                  the page
``/live.mjpg``         the camera as the detector sees it (rotated,
                       cropped, resized), at up to ``fps`` frames a second
``/raw.mjpg``          the camera exactly as the board sends it -- use it to
                       choose the crop rectangle
``/detections.mjpg``   each detection snapshot with its boxes drawn
``/detections.jpg``    the newest detection snapshot
``/status.json``       everything on the page, as JSON
=====================  ===================================================

The ESP32-CAM serves one client at a time, so the browser never talks to
the board: this page re-serves the frames the application already has.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

LOGGER = logging.getLogger(__name__)

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None

BOUNDARY = "aemtisframe"


class LiveView:
    def __init__(self, pipeline: Any, *, port: int = 8765, fps: float = 10.0,
                 extra: Callable[[], dict[str, Any]] | None = None):
        self.pipeline = pipeline
        self.port = int(port)
        self.fps = max(1.0, float(fps))
        self.extra = extra
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.error: str | None = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/"

    @property
    def running(self) -> bool:
        return self._server is not None

    def start(self) -> bool:
        if self._server is not None:
            return True
        view = self

        class Handler(_Handler):
            owner = view

        for port in (self.port, self.port + 1, self.port + 2):
            try:
                self._server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
                self.port = port
                break
            except OSError as error:
                self.error = f"port {port}: {error}"
        if self._server is None:
            LOGGER.warning("Camera view could not start (%s)", self.error)
            return False
        self._server.daemon_threads = True
        self._stop.clear()
        self._thread = threading.Thread(target=self._server.serve_forever, name="camera-view", daemon=True)
        self._thread.start()
        LOGGER.info("Camera view at %s", self.url)
        return True

    def stop(self) -> None:
        self._stop.set()
        server, self._server = self._server, None
        if server is not None:
            server.shutdown()
            server.server_close()

    # -- data for the handler --------------------------------------------

    def status(self) -> dict[str, Any]:
        out = {"camera": self.pipeline.describe()}
        status = self.pipeline.status()
        out["camera"]["available"] = status.available
        out["camera"]["detail"] = status.detail
        out["camera"]["last_frame_at"] = status.last_frame_at.isoformat() if status.last_frame_at else None
        if self.extra is not None:
            try:
                out["controller"] = self.extra()
            except Exception as error:  # noqa: BLE001
                out["controller"] = {"error": str(error)}
        return out

    def frame_jpeg(self, raw: bool) -> tuple[int, bytes | None]:
        frame = self.pipeline.latest_frame()
        if frame is None or cv2 is None:
            return -1, None
        image = getattr(frame, "raw", None) if raw else frame.image
        if image is None:
            image = frame.image
        ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return frame.sequence, (data.tobytes() if ok else None)


class _Handler(BaseHTTPRequestHandler):
    owner: LiveView
    protocol_version = "HTTP/1.1"

    def log_message(self, *args: Any) -> None:  # quiet
        pass

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        try:
            if path in ("/", "/index.html"):
                self._send(200, "text/html; charset=utf-8", PAGE.encode("utf-8"))
            elif path == "/status.json":
                body = json.dumps(self.owner.status(), default=str).encode("utf-8")
                self._send(200, "application/json", body)
            elif path == "/detections.jpg":
                data, _ = self.owner.pipeline.annotated_jpeg()
                if data is None:
                    self._send(503, "text/plain", b"no detection snapshot yet")
                else:
                    self._send(200, "image/jpeg", data)
            elif path in ("/live.mjpg", "/raw.mjpg"):
                self._stream(lambda: self.owner.frame_jpeg(raw=path == "/raw.mjpg"))
            elif path == "/detections.mjpg":
                def annotated() -> tuple[Any, bytes | None]:
                    data, at = self.owner.pipeline.annotated_jpeg()
                    return at, data
                self._stream(annotated)
            else:
                self._send(404, "text/plain", b"not found")
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def _send(self, code: int, kind: str, body: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _stream(self, source: Callable[[], tuple[Any, bytes | None]]) -> None:
        self.send_response(200)
        self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={BOUNDARY}")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        last = None
        pause = 1.0 / self.owner.fps
        while not self.owner._stop.is_set():
            key, data = source()
            if data is not None and key != last:
                last = key
                self.wfile.write(
                    f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\nContent-Length: {len(data)}\r\n\r\n".encode("ascii")
                )
                self.wfile.write(data)
                self.wfile.write(b"\r\n")
                self.wfile.flush()
            time.sleep(pause)


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AEMTIS camera</title>
<style>
:root { --bg:#0f1420; --panel:#171e2c; --line:#263147; --text:#e6ebf5; --dim:#8b97ad;
        --accent:#4f8df7; --green:#3fbf7f; --amber:#f0b43c; --red:#ef5b5b; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--text); font:14px/1.45 "Segoe UI",system-ui,sans-serif; }
header { display:flex; align-items:center; gap:14px; padding:14px 20px; border-bottom:1px solid var(--line); flex-wrap:wrap; }
header h1 { font-size:17px; margin:0; font-weight:600; }
.pill { padding:3px 10px; border-radius:999px; font-size:12px; background:var(--line); color:var(--dim); }
.pill.on { background:rgba(63,191,127,.18); color:var(--green); }
.pill.off { background:rgba(239,91,91,.16); color:var(--red); }
main { display:grid; grid-template-columns:repeat(auto-fit,minmax(420px,1fr)); gap:16px; padding:16px 20px; }
.card { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:12px 14px; min-width:0; }
.card h2 { font-size:13px; text-transform:uppercase; letter-spacing:.06em; color:var(--dim); margin:0 0 10px; font-weight:600;
           display:flex; justify-content:space-between; align-items:center; }
.card img { width:100%; border-radius:6px; background:#000; display:block; min-height:120px; }
.toggle button { background:var(--line); color:var(--text); border:0; padding:3px 10px; border-radius:6px; cursor:pointer; font-size:12px; }
.toggle button.sel { background:var(--accent); }
.grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(130px,1fr)); gap:8px; }
.stat { background:#121826; border:1px solid var(--line); border-radius:8px; padding:8px 10px; }
.stat b { display:block; font-size:20px; font-weight:600; font-variant-numeric:tabular-nums; }
.stat span { color:var(--dim); font-size:12px; }
table { width:100%; border-collapse:collapse; font-size:13px; font-variant-numeric:tabular-nums; }
td, th { padding:5px 6px; border-bottom:1px solid var(--line); text-align:left; }
th { color:var(--dim); font-weight:500; }
.kv td:first-child { color:var(--dim); width:40%; }
.wide { grid-column:1/-1; }
small { color:var(--dim); }
@media (max-width:520px) { main { grid-template-columns:1fr; padding:12px; } }
</style></head>
<body>
<header>
  <h1>AEMTIS camera</h1>
  <span id="state" class="pill">connecting…</span>
  <span id="where" class="pill"></span>
  <small id="detail"></small>
</header>
<main>
  <section class="card">
    <h2>Live <span class="toggle"><button id="b-live" class="sel">As detected</button> <button id="b-raw">Raw from board</button></span></h2>
    <img id="live" src="/live.mjpg" alt="live camera">
    <small id="geom"></small>
  </section>
  <section class="card">
    <h2>Detections <small id="snapat"></small></h2>
    <img id="det" src="/detections.mjpg" alt="latest detection snapshot">
    <small id="detinfo"></small>
  </section>
  <section class="card">
    <h2>This snapshot</h2>
    <div class="grid" id="stats"></div>
    <table id="classes" style="margin-top:10px"></table>
  </section>
  <section class="card">
    <h2>In the controller</h2>
    <table class="kv" id="ctrl"></table>
  </section>
  <section class="card wide">
    <h2>Vehicles in the snapshot</h2>
    <table id="veh"></table>
  </section>
</main>
<script>
const $ = id => document.getElementById(id);
$("b-live").onclick = () => { $("live").src = "/live.mjpg"; $("b-live").className = "sel"; $("b-raw").className = ""; };
$("b-raw").onclick  = () => { $("live").src = "/raw.mjpg";  $("b-raw").className = "sel"; $("b-live").className = ""; };
const fmt = (v, unit = "") => (v === null || v === undefined) ? "—" : (typeof v === "number" ? (Math.round(v * 10) / 10) + unit : v + unit);
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
function stat(label, value) { return `<div class="stat"><b>${esc(value)}</b><span>${esc(label)}</span></div>`; }
async function tick() {
  try {
    const s = await (await fetch("/status.json", {cache: "no-store"})).json();
    const c = s.camera, m = c.metrics || {}, k = s.controller || {};
    $("state").textContent = c.available ? "camera live" : "camera offline";
    $("state").className = "pill " + (c.available ? "on" : "off");
    $("where").textContent = `${c.junction || "—"} · ${c.approach}`;
    $("detail").textContent = c.detail || "";
    $("geom").textContent = `${c.mode} mode · snapshot every ${c.interval_s}s · ${c.transform}` +
      (c.raw_size ? ` · board ${c.raw_size[0]}×${c.raw_size[1]}` : "") + (c.frame_size ? ` → ${c.frame_size[0]}×${c.frame_size[1]}` : "");
    $("snapat").textContent = c.last_frame_at ? new Date(c.last_frame_at).toLocaleTimeString() : "";
    $("detinfo").textContent = `${c.detector} · ${fmt(c.detect_ms, " ms")} per snapshot · ${c.snapshots} snapshots`;
    $("stats").innerHTML = [
      stat("vehicles", fmt(m.count)), stat("PCU", fmt(m.pcu)), stat("stopped", fmt(m.queued)),
      stat("queue", fmt(m.queue_length_m, " m")), stat("mean spacing", fmt(m.mean_spacing_m, " m")),
      stat("occupancy", m.occupancy === undefined ? "—" : Math.round(m.occupancy * 100) + "%"),
      stat("unique tracked", fmt(c.unique_vehicles)), stat("density", fmt(m.density_veh_km, "/km")),
    ].join("");
    const byc = m.by_class || {};
    $("classes").innerHTML = "<tr><th>Class</th><th>Count</th></tr>" +
      (Object.keys(byc).length ? Object.entries(byc).map(([n, v]) => `<tr><td>${esc(n)}</td><td>${v}</td></tr>`).join("") : "<tr><td colspan=2><small>none</small></td></tr>");
    const rows = [
      ["Camera feeds", `${k.junction || "—"} ${k.approach || ""}`],
      ["Used in decisions", k.in_decisions ? `yes (blend ${k.blend_weight})` : "no"],
      ["Last reading age", fmt(k.reading_age_s, " s")],
      ["Approach now (controller)", k.approach_now ? `${k.approach_now.vehicles} veh, ${k.approach_now.queued} queued, ${fmt(k.approach_now.queue_m, " m")}` : "—"],
      ["Signal on that approach", k.signal || "—"],
      ["Camera vehicles inserted", fmt(k.inserted)],
      ["Camera vehicles still on approach", fmt(k.on_approach)],
      ["Scenario demand on approach", k.demand_replaced ? "replaced by camera" : "kept"],
    ];
    $("ctrl").innerHTML = rows.map(([a, b]) => `<tr><td>${esc(a)}</td><td>${esc(b)}</td></tr>`).join("");
    const vs = m.vehicles || [];
    $("veh").innerHTML = "<tr><th>#</th><th>Class</th><th>Confidence</th><th>Distance</th><th>Speed</th></tr>" +
      (vs.length ? vs.map(v => `<tr><td>${v.id ?? "—"}</td><td>${esc(v.label)}</td><td>${fmt(v.confidence)}</td><td>${fmt(v.along_m, " m")}</td><td>${v.speed === undefined ? "—" : fmt(v.speed, " " + v.speed_unit)}</td></tr>`).join("")
                 : "<tr><td colspan=5><small>no vehicles</small></td></tr>");
  } catch (e) {
    $("state").textContent = "page lost the application"; $("state").className = "pill off";
  }
}
tick(); setInterval(tick, 1000);
</script>
</body></html>
"""

__all__ = ["LiveView"]
