# AEMTIS

**Adaptive Explainable Multi-Agent Traffic Intelligence System**: adaptive traffic-signal control for three neighbouring junctions on Wardha Road, Nagpur. It runs in a built-in simulator, drives real Arduino signal models, and counts vehicles with an ESP32-CAM and YOLO.

![AEMTIS dashboard during a run](images/dashboard.png)

> **Safety boundary.** This is a low-voltage educational tabletop prototype. It must never be connected to, or used to control, public-road traffic signals.

## What it does

Fixed-time signals give every approach the same green whatever the traffic. On this corridor the junctions are only about 270 m apart, so a queue at one soon blocks the next (*spillback*).

AEMTIS gives each junction its own software agent. Each agent measures its queues, shares them with its neighbours, decides who gets green and for how long, and records the reason in plain words:

> *Queue threshold exceeded. SOUTH has the highest queue (11 - 2 downstream = 9 >= theta 8) and leads EAST (0) by 9 >= delta 5, after 31 s of green (minimum 10 s): priority preemption.*

| ID | Junction | Signal board |
| --- | --- | --- |
| J5 | Variety Square | Arduino UNO 1 |
| J6 | Jhansi Rani Square | Arduino UNO 2 |
| J7 | Panchsheel Talkies Square | Arduino UNO 3 |

**Features**

- **Four control modes** to compare on identical traffic: fixed, adaptive, coordinated and predictive (the default).
- **Built-in traffic simulator**: car-following vehicles with an Indian mix of cars, motorcycles, auto-rickshaws, buses and trucks. No external simulator to install.
- **Real signal hardware**: three Arduino boards over USB. A missing board is replaced by a software twin, and a board can be plugged in or out during a run.
- **Camera input**: YOLO vehicle counts from an ESP32-CAM feed into the decisions and appear on the map.
- **Emergency vehicles, incidents, weather and random anomalies**, each of which changes what the signals do.
- **Live data (optional)**: weather from Open-Meteo, traffic speeds from TomTom, HERE or Mapbox.
- **Works offline**, and without any hardware.

## Quick start

You need **Python 3.11 or newer** and **Git**. No hardware, API key or paid service is required. AEMTIS was developed and tested on Windows 11 with Python 3.13.

**1. Clone the repository**

```bash
git clone https://github.com/PUMA2422/aemtis.git
cd aemtis
```

**2. Create and activate a virtual environment**

Windows (PowerShell):

```powershell
python -m venv venv
venv\Scripts\activate
```

Linux or macOS:

```bash
python3 -m venv venv
source venv/bin/activate
```

**3. Install the dependencies**

```bash
python -m pip install -r requirements.txt
```

**4. Check the installation**

```bash
python main.py --check
```

This starts nothing. It lists what was found: junctions, scenarios, serial ports, weather and camera support. Lines such as "none found" or "not installed (optional)" are fine.

**5. Run it**

```bash
python main.py
```

In the dashboard, choose a scenario (try **S2** or **S13**) and press **Start**. The map window opens by itself. Press **Stop** to end the run.

![Map window showing the simulated traffic over OpenStreetMap](images/map.jpg)

## Optional: camera and vehicle detection

Install the detector (this also installs OpenCV and PyTorch, so it is a large download) and fetch the YOLO model, which is not stored in this repository:

```bash
python -m pip install ultralytics
python -c "from ultralytics import YOLO; YOLO('models/yolo11n.pt')"
```

Test it on any photo or video. The result, with boxes drawn, is saved in `data/detections/`:

```bash
python scripts/detect_image.py your-photo.jpg -v
```

You can try the whole camera path without a camera. This serves a photo exactly as the ESP32-CAM would:

```bash
python scripts/fake_esp32_cam.py your-photo.jpg --width 640
```

Then set `stream_url: "http://127.0.0.1:8081/stream"` under `vision:` in `config/application.yaml`, tick **Use camera stream** in the dashboard and press **Start**. **Camera view** opens the live picture, the detections and what the controller did with them.

## Optional: hardware

### Signal boards (3 × Arduino UNO)

Each board drives 12 LEDs, each through its own 220–330 Ω resistor:

| Approach | Red | Yellow | Green |
| --- | --- | --- | --- |
| NORTH | 2 | 3 | 4 |
| WEST | 5 | 6 | 7 |
| SOUTH | 8 | 9 | 10 |
| EAST | 11 | 12 | 13 |

1. Open `firmware/arduino_signal_node/arduino_signal_node.ino` in the Arduino IDE.
2. Set `#define AEMTIS_JUNCTION` to `"J5"` and upload it to the first board. Repeat with `"J6"` and `"J7"` for the others.
3. Close the Serial Monitor, plug in all three boards and start AEMTIS with **Signal nodes** set to **Auto**.

USB sockets and COM numbers do not matter: every board reports which junction it is. To see which board is where:

```bash
python scripts/list_serial_ports.py --probe
```

Wiring and testing are covered in [HARDWARE_SETUP.md](HARDWARE_SETUP.md).

### Camera (ESP32-CAM, AI Thinker)

1. In the Arduino IDE, install the **esp32** board package, select **AI Thinker ESP32-CAM**, and upload `firmware/esp32_cam_stream/esp32_cam_stream.ino`.
2. The camera creates its own Wi-Fi network. Connect the laptop to **AEMTIS-CAM** (password `aemtis1234`; change it in the sketch if you like).
3. Set `camera_approach` in `config/application.yaml` to the direction the camera faces.
4. In the dashboard, pick the camera's junction, tick **Use camera stream** and press **Start**.

Two things to know:

- The camera serves **one viewer at a time**. Close any browser tab open on `192.168.4.1` before starting AEMTIS.
- If the camera is also plugged into the laptop by USB, add its USB id to `exclude_ports` in `config/serial.yaml`. Otherwise the search for signal boards restarts it. The id already there belongs to the authors' camera; `python scripts/list_serial_ports.py` shows yours.

Cropping, rotation, distance calibration and joining an existing Wi-Fi network are covered in [ESP32_CAM.md](ESP32_CAM.md).

## Optional: live traffic

1. Copy `config/secrets.example.yaml` to `config/secrets.yaml`.
2. Add at least one key. TomTom, HERE and Mapbox all have free tiers.
3. Test the key, then run the live scenario:

```bash
python scripts/collect_live_traffic.py --once
python main.py --headless --scenario S10 --map
```

`config/secrets.yaml` is ignored by Git. Never commit it. Live weather needs no key.

## Running without the dashboard

```bash
python main.py --headless --scenario S2          # as fast as possible
python main.py --headless --scenario S13 --map   # watch it on the map
```

To compare two modes on identical traffic, give both runs the same seed and weather:

```bash
python main.py --headless --scenario S2 --mode fixed --seed 1002 --weather clear
python main.py --headless --scenario S2 --mode predictive --seed 1002 --weather clear
```

| Option | Effect |
| --- | --- |
| `--mode fixed\|adaptive\|coordinated\|predictive` | Control mode |
| `--duration 300` | Length of the run in simulated seconds |
| `--seed 1002` | Repeat exactly the same traffic |
| `--no-hardware` | Do not look for signal boards |
| `--weather clear\|rain\|heavy_rain\|fog\|storm\|live\|off` | Weather for the run |
| `--traffic live` | Use live traffic speeds |
| `--anomalies` | Add random accidents, breakdowns and surges |

`python main.py --help` lists them all.

### Scenarios

| ID | Scenario | ID | Scenario |
| --- | --- | --- | --- |
| S1 | Balanced traffic | S8 | Lane-blocking breakdown |
| S2 | Uneven queue on one approach | S9 | Live corridor: time-of-day traffic, live weather, random anomalies |
| S3 | Downstream congestion | S10 | Live traffic data at the corridor edges |
| S4 | Emergency-vehicle priority | S11 | Monsoon weather |
| S5 | Camera reassigned from J5 to J6 | S12 | Weather service timeout |
| S6 | Camera disconnects | S13 | Corridor platoons |
| S7 | One signal board disconnects | | |

### Results of a run

Every run is saved in `data/runs/<run id>/`. `decisions.csv` holds each decision with its reason, `summary.json` the totals, and `run.jsonl` every event.

## How it works

```mermaid
flowchart TD
    C["Live traffic and weather"] --> A["Traffic simulator"]
    A --> D["Observation per approach<br/>vehicles, queue, waiting time, source"]
    B["ESP32-CAM + YOLO"] --> D
    D --> E["Junction agents J5, J6, J7<br/>share queues and platoons, then decide"]
    E --> F["Safety manager<br/>yellow 3 s, all-red 2 s, no conflicting greens"]
    F --> A
    F --> G["Arduino signal boards"]
    F --> H["Dashboard, map and decision log"]
```

Each junction serves one approach at a time in the order NORTH → WEST → SOUTH → EAST, and leaves that order when a queue needs it. An approach's score is:

> **score = queue + platoon on its way − penalty for a congested road ahead**

| Setting | Value | Meaning |
| --- | --- | --- |
| Normal green | 50 s | An approach with no vehicles is skipped when its turn comes |
| Minimum / maximum green | 10 s / 75 s | Bounds on any green |
| Priority green | 25 s | Given when a queue needs it |
| θ (theta) | 8 vehicles | Score that triggers a priority green |
| δ (delta) | 5 vehicles | Lead needed to interrupt the current green |
| Starvation guard | 150 s | After this wait an approach is served next |

**Predictive** mode adds three rules based on neighbours' reports: an early green for an approaching platoon, holding a green until a platoon has passed, and a 30 s forecast of the queue ahead. All settings are in `config/application.yaml`.

If the laptop stops responding, each Arduino turns all its signals red by itself after 15 seconds.

## Results

Predictive mode against fixed-time control, averaged over 10 matched traffic seeds per scenario. The full evaluation was 200 simulated runs (5 scenarios × 4 modes × 10 seeds) in clear weather, with no collisions in any run.

| Scenario | Waiting time | Throughput | Also |
| --- | --- | --- | --- |
| S2 uneven demand | **−18.3%** | **+9.5%** | Peak queue −20% |
| S3 downstream congestion | −5.2% (not significant) | −5.1% (not significant) | |
| S4 emergency vehicle | **−10.0%** | **+4.1%** | Ambulance travel time **−66.6%** |
| S8 lane-blocking breakdown | **−11.1%** | **+7.6%** | Spillback events **−86.3%** |
| S13 corridor platoons | **−47.4%** | **+25.9%** | Stops per vehicle −44.8% |

Bold changes to waiting time and throughput are significant at the 95% level. Predictive and coordinated modes perform about the same on these scenarios.

These are simulation results on a corridor that has not been calibrated against real traffic counts. The control rules are hand-written, and no machine learning is used for control. YOLO is pretrained and has no auto-rickshaw class, and its accuracy on this camera has not been measured.

Audit and export notes:
- Explanation log verification recorded `0` mismatches across `12,278` checks, alongside `0` collisions across the 200 evaluation runs and 27 verification runs.
- Generate a local JSON/Markdown snapshot from `data/runs/*/summary.json` (plus the reported evaluation constants) with `python scripts/summarize_runs.py`.

## Project structure

```
main.py          Entry point: dashboard, headless runs, --check
config/          Settings, junctions, serial ports, scenarios S1-S13
controller/      Junction agents, decision rules, safety, serial link, logging
simulation/      Traffic engine, road network, demand, weather, anomalies
vision/          Camera capture, YOLO detection, congestion measures, camera page
live/            Live traffic providers and the estimation model
gui/             Dashboard and map windows
firmware/        Arduino signal board and ESP32-CAM sketches
scripts/         Tools: test the detector, find or test boards, fake the camera or boards,
                 collect live traffic, export runs as a graph dataset
images/          Screenshots used in this README
```

`data/` (logs, caches) and `models/` (YOLO weights) are created when needed and are not in the repository.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `venv\Scripts\activate` is blocked in PowerShell | Run `Set-ExecutionPolicy -Scope Process RemoteSigned` in that window, then try again |
| The dashboard does not open | Repeat step 3, or use `--headless` |
| Double-clicking or typing a `.py` file opens an editor | Put `python` in front of the file name |
| A junction shows "software twin" although its board is connected | Close the Arduino Serial Monitor, then unplug and replug the board |
| "camera offline" | Connect to the AEMTIS-CAM Wi-Fi and close browser tabs open on `192.168.4.1` |
| The camera sees no vehicles | Check the picture in **Camera view**: it must be sharp and the right way up |
| The map background is blank | Map tiles need internet the first time an area is viewed |

## Documentation

| Guide | Covers |
| --- | --- |
| [HARDWARE_SETUP.md](HARDWARE_SETUP.md) | Wiring, flashing and testing the signal boards |
| [ESP32_CAM.md](ESP32_CAM.md) | Camera setup, detection and calibration |
| [AEMTIS_RUN_STEPS.txt](AEMTIS_RUN_STEPS.txt) | Checklist for a demo with all the hardware |

## Team

Group CSE_B_06, G H Raisoni College of Engineering (GHRCE), Nagpur, session 2026–2027. Guide: Prof. Mrunalee Dhone.

## Credits

- Map data and tiles © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright) (ODbL)
- Weather data by [Open-Meteo](https://open-meteo.com/)
- Vehicle detection by [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0)
