# ESP32-CAM setup

One ESP32-CAM serves one MJPEG stream to the host. All detection runs on
the host, not the board — the original scope puts YOLO on the laptop, and
the ESP32 has neither the memory nor the throughput for it.

- Sketch: [`firmware/esp32_cam_stream/esp32_cam_stream.ino`](firmware/esp32_cam_stream/esp32_cam_stream.ino)
- Host config: `vision` block in [`config/application.yaml`](config/application.yaml)
- Host reader: [`vision/camera_stream.py`](vision/camera_stream.py)
- Detection and congestion measures: [`vision/detector.py`](vision/detector.py), [`vision/metrics.py`](vision/metrics.py)

> **Safety boundary.** Tabletop model only. Camera counts are advisory and
> are blended with simulator data; they never replace it and must never be
> used to control a public-road signal.

**The camera is switched off by default.** The `vision` block in
`config/application.yaml` ships with `enabled: false`, so no stream is
opened and no TCP probe is made. Set it to `true` (or tick **Use camera
stream** in the dashboard) once a board is on the network. With it off,
every junction uses simulated observations and the camera status reads
`vision disabled`.

## The endpoint contract

The host expects exactly one URL. The sketch is written to serve it:

| | |
| --- | --- |
| Configured URL | `http://192.168.4.1:81/stream` |
| Board address | `192.168.4.1` — its own SoftAP |
| Port | 81 |
| Path | `/stream` |

Port 81 rather than 80 is deliberate: it is what the stock Espressif
`CameraWebServer` example uses, so a board already flashed with that
example works with this host unchanged during bench testing, and swapping
to this trimmed sketch does not move the URL.

The board also serves:

| Path | Purpose |
| --- | --- |
| `/snapshot` | One JPEG. Paste into a browser to check focus and aim. |
| `/status` | JSON: firmware, camera readiness, error, IP, uptime, frames served. |
| `/` | A small page with the live stream embedded. |

The port and path are set in both the sketch and `config/application.yaml`
(`vision.stream_url`): change them together.

## Network modes

### SoftAP (default)

The board is its own access point. Nothing else is needed: no router, no
venue Wi-Fi, no captive portal that can fail at a demonstration.

1. Flash the sketch with `NET_MODE` set to `NET_MODE_AP` (the default).
2. On the host, join the network **AEMTIS-CAM** with password
   `aemtis1234`.
3. Open `http://192.168.4.1/status` — it should return
   `"camera_ready": true`.

Change `AP_SSID` and `AP_PASSWORD` before flashing. They are a bench
credential, not a secret; do not reuse them anywhere that matters.

Joining the AP takes the host off whatever network it was on. **Live
traffic, live weather and the map tiles all need internet**, so for a run
that uses them, use STA mode (a phone hotspot works) instead.

### STA (join an existing network)

1. Set `NET_MODE` to `NET_MODE_STA`.
2. Fill in `STA_SSID` and `STA_PASSWORD`.
3. Flash and open the serial monitor at **115200 baud**. The board prints
   its assigned address.
4. Put that address in `vision.stream_url`.

If the join fails within 20 s, the sketch **falls back to SoftAP** rather
than becoming unreachable — so a wrong password leaves a working demo,
not a dead board. The host's configured URL is the SoftAP address, which
means that fallback also works without editing config.

## Flashing

The ESP32-CAM has no USB port, so it needs an adapter:

1. Wire the board to a USB-TTL adapter. **Connect GPIO0 to GND** to put it
   in flash mode, and supply 5 V from a source that can deliver ~500 mA —
   the board browns out on a weak USB port, and a brownout presents as a
   camera that will not initialise.
2. In the Arduino IDE, install the ESP32 board package and select
   **AI Thinker ESP32-CAM**.
3. Set **Partition Scheme** to *Huge APP (3MB No OTA/1MB SPIFFS)*. The
   default partition is too small for the camera library.
4. Upload.
5. Disconnect GPIO0 from GND and press reset.
6. Open the serial monitor at 115200. You should see:

```
AEMTIS ESP32-CAM 1.0.0
Camera initialised
AP AEMTIS-CAM -> http://192.168.4.1:81/stream
HTTP server listening on port 81
```

Different ESP32-CAM boards use different camera pins. This sketch defines
the **AI Thinker** pin block only, and fails to compile with an explicit
message if another model is selected — better than a sketch that compiles
and then produces noise.

## When the camera is not there

This is a supported state, not an error.

- The board still boots and serves `/status` with `"camera_ready": false`
  and an error string. It does not reboot in a loop.
- `/stream` answers **503**, so the host fails fast instead of hanging on
  a stream that will never produce a frame.
- The host reports `camera unavailable` with the reason, and **all three
  junctions keep using simulated observations**.
- No warning is logged per control cycle.

With **no board on the network at all**, the host checks the address with
a TCP probe before OpenCV is ever asked to open it. That probe is not a
nicety: `cv2.VideoCapture` on an unreachable host writes an FFmpeg
connection error to the process's stderr from inside the C library, where
no Python logger can suppress it. Probing first means nothing is printed
and nothing waits on a socket that will not answer.

The reader then retries every `reconnect_interval_s` (10 s by default),
so an operator can plug the board in mid-run and the camera comes up
without restarting the application.

## Tuning

| Setting | Where | Notes |
| --- | --- | --- |
| `JPEG_QUALITY` | sketch | 0 = best, 63 = worst. 12 is a good VGA balance. |
| `MAX_FPS` | sketch | Frames per second ceiling. The host drops faster frames anyway. |
| Frame size | sketch | VGA with PSRAM, CIF without. |
| `capture.interval_s` | YAML | Seconds between detection snapshots (1 s). Detection takes about 0.4-0.5 s on this laptop's CPU. |
| `frame_timeout_s` | YAML | Older frames are stale and their counts are ignored. |
| `confidence_threshold` | YAML | Raise it if YOLO reports false vehicles; lower it if it misses far ones. |
| `blend_weight` | YAML | 0.5 is a cautious blend toward the camera count. |

## Checking it from the host

```bash
python -c "
from vision.camera_stream import probe_stream
from controller.settings import Settings
print(probe_stream(Settings.load().vision['stream_url']))
"
```

That opens the stream, reads one frame, reports its size, and closes it.
It is the fastest way to tell a network problem from a camera problem.

## Vehicle detection

The host runs a pretrained YOLO model; nothing is trained in this project.

```powershell
venv\Scripts\python.exe -m pip install ultralytics   # brings OpenCV and PyTorch (CPU)
venv\Scripts\python.exe -c "from ultralytics import YOLO; YOLO('models/yolo11n.pt')"   # the model
```

`models/yolo11n.pt` (`vision.model_path`) is the official Ultralytics
COCO-pretrained nano model. It counts **car, motorcycle, bus, truck and
bicycle**. COCO has no auto-rickshaw class, so autos are usually reported
as a car or a motorcycle. A model fine-tuned on Indian traffic (IDD,
UVH-26, DriveIndia) with an `auto_rickshaw` class can be put in
`model_path` unchanged; `Auto-Rickshaw`, `auto rickshaw` and
`auto_rickshaw` all read as the same class.

Small or distant vehicles are only a few pixels at the model's input size,
so the detector also searches a 2x2 grid of overlapping tiles (`vision.tiles`),
each magnified, and merges everything class-agnostically: a van seen as
`car` in one pass and `truck` in another counts once. On a dense test photo
this found 34 of about 38 vehicles, against 19 for a single 640 px pass.

Try it on any photo, video or the live stream before a run:

```powershell
venv\Scripts\python.exe scripts\detect_image.py road.jpg -v
venv\Scripts\python.exe scripts\detect_image.py --camera --frames 20
```

Each image is saved with its boxes to `data/detections/`.

### What is measured

| Measure | Needs | Used by the controller as |
| --- | --- | --- |
| Count, by class | a frame | vehicle count; the vehicle-mix change monitor |
| PCU total | a frame | (reported) IRC:106-1990 urban PCU values |
| Stopped vehicles | two or more frames | the queue `q` (below 0.5 m/s, as in the simulator) |
| Queue length (m) | calibration | spillback (queue within 7.5 m of the upstream junction) |
| Spacing between vehicles (m) | calibration | (reported) |
| Density (veh/km) | calibration | (reported) |
| Occupancy | a frame | (reported) share of the region covered by vehicles |

A small IoU tracker follows each vehicle between frames to tell stopped
from moving. On a single image motion is unknown, so `queued` is `null`.

### Calibration (for metres)

Distances need four points on the road whose positions are known. Take a
snapshot (`http://<board>:81/snapshot`), open it in Paint, and read the
pixel position of four road marks (Paint shows it at the bottom-left).
Measure where they are on the road in metres: across the road, and back
from the stop line. Enter both in `vision.calibration`:

```yaml
calibration:
  image_size: [640, 480]
  image_points_px: [[112, 455], [530, 455], [395, 210], [250, 210]]
  road_points_m:   [[0, 0],     [7, 0],     [7, 30],    [0, 30]]
```

Each vehicle is placed where its box touches the road (bottom centre).
Without calibration every distance is reported as `null`, and each
counted vehicle is allowed 7.5 m of queue as before.

## From the camera to the signals

With **Use camera stream** ticked (or `vision.enabled: true`), each run:

1. **Captures** a frame every `vision.capture.interval_s` (1 s). In
   `stream` mode the MJPEG stream stays open and the newest frame is taken;
   in `snapshot` mode `/snapshot` is fetched instead. Every frame gets the
   same fixed geometry first: `rotate` → `flip_horizontal`/`flip_vertical`
   → `crop [x, y, w, h]` → `resize [w, h]`.
2. **Detects and measures** (count by class, PCU, stopped, queue, spacing),
   tracking each vehicle between snapshots so it keeps one number.
3. **Feeds the controller** (`vision.controller`, controller/camera_bridge.py):
   - *Decisions*: the reading is blended into the camera approach's
     observation before every decision (`blend_weight`), and the decision
     log records `CAMERA_YOLO` as the source when the served approach was
     measured by the camera. Readings older than `max_reading_age_s` are
     ignored.
   - *Simulation*: the vehicles seen are put on that approach of the
     traffic engine, **never twice** -- each snapshot is compared, class by
     class, with the camera vehicles still on the approach and only the
     difference is added. They show on the map with a cyan outline. With
     `replace_demand` the scenario's own arrivals on that approach pause
     while the camera is live, and come back if it goes quiet.
4. **Shows it all** at `http://127.0.0.1:8765/` (`vision.view`): the live
   view as the detector sees it (or raw from the board, to choose the
   crop), the latest detection snapshot, the numbers, and what the
   controller did with them. The dashboard's **📷 Camera view** button
   opens it. The page re-serves frames the application already has, so the
   board only ever has one client.

### Without the board

`scripts/fake_esp32_cam.py` serves a photo, a folder of photos or a video
on the same endpoints as the sketch:

```powershell
venv\Scripts\python.exe scripts\fake_esp32_cam.py aa.jpg --width 640
```

Then set `vision.stream_url: "http://127.0.0.1:8081/stream"`.

A still photo never changes, so when the simulated light turns green and
the inserted vehicles drive off, the camera still "sees" them and they are
inserted again on the next snapshot. With the real camera on the tabletop
model, the LEDs the board shows are the same signals, so vehicles leave the
picture when they leave the simulated approach.

## What has not been verified

Verified on the real board (AI Thinker ESP32-CAM, 4 MB PSRAM, on a
micro-USB programmer base, ESP32 core 3.3.12): the sketch flashes, the
camera initialises, the AEMTIS-CAM access point comes up and the stream
runs at about 14 fps; AEMTIS reads it, detects on a snapshot a second and
feeds J5 NORTH, with the camera page live.

Two board facts learnt doing so:

- The programmer base resets the ESP32 whenever its serial port is opened.
  `config/serial.yaml` therefore lists the base's USB id in
  `exclude_ports`, so the signal-board discovery never opens it.
- Newer esp32-camera versions added fields to `camera_config_t`; the sketch
  zero-fills the struct, otherwise `jpeg_buffer_size` holds garbage and
  the camera fails with "frame buffer malloc failed".

Detection quality on the real camera depends on aim, focus and lighting,
and has not been measured against a counted ground truth.
