# Hardware setup

Three Arduino UNO R3 boards, one per junction, and one ESP32-CAM. The
software runs correctly with **none of them attached** — that is a
supported state, not a degraded one — so you can develop and demonstrate
the whole system before any hardware arrives, and add the boards one at a
time.

`config/serial.yaml` ships with `mode: auto`: each junction tries its own
board on the channel in its `port` field, and a junction whose board is not
there runs on a **software twin** of the firmware. So there is nothing to
switch on — set the right port for each board, plug it in, and that
junction's card changes from **SOFTWARE TWIN** to **ARDUINO** within about
ten seconds, even mid-run. Unplug it and the twin takes over again with the
same lamps.

> **Safety boundary.** This is a low-voltage educational tabletop
> prototype. It must never be connected to, or used to control, a
> public-road traffic signal. There is no lamp-current monitoring, no
> conflict monitoring, no hardware watchdog and no approval of any kind
> behind it.

## What you need

| Item | Quantity | Notes |
| --- | --- | --- |
| Arduino UNO R3 | 3 | One per junction. Clones work; the USB bridge differs. |
| LED, red | 12 | 4 per board |
| LED, amber | 12 | 4 per board |
| LED, green | 12 | 4 per board |
| Resistor, 220 Ω–330 Ω | 36 | One per LED. Do not omit these. |
| Breadboard or perfboard | 3 | One per junction |
| USB cables | 3 | Data cables, not charge-only |
| ESP32-CAM (AI Thinker) | 1 | See [`ESP32_CAM.md`](ESP32_CAM.md) |
| USB-TTL adapter | 1 | For flashing the ESP32-CAM only |

36 LEDs total: three boards × four approaches × red/amber/green.

## The pin map

All three boards use the same pin map. It is defined twice — in
`config/serial.yaml` and in the sketch — because the sketch cannot read
YAML and the host cannot read a `#define`. Change both together.

| Direction | Red | Amber | Green |
| --- | --- | --- | --- |
| NORTH | 2 | 3 | 4 |
| WEST | 5 | 6 | 7 |
| SOUTH | 8 | 9 | 10 |
| EAST | 11 | 12 | 13 |

Every LED needs its own series resistor. An UNO can source roughly 20 mA
per pin and 200 mA total; 36 LEDs across three boards is 12 per board, so
each board draws about 240 mA through its pins if every lamp at that
current were lit — but only two directions are ever lit at once in a
steady state (one green, one red per arm), so the real load is far lower.
Even so, drive only one lamp per pin, never LEDs in parallel without
resistors.

Wire each LED's anode to the pin through the resistor and its cathode to
GND.

## Identifying the ports

With the shipped `port: auto` there is nothing to set: AEMTIS asks every
USB serial port which junction its board is. To fix a board to one port
instead, find the port name first.

```bash
python scripts/list_serial_ports.py
```

With no board attached it prints `none found` and says that is expected.
As you plug boards in, one at a time, run it again and note which device
appears. Then set them in [`config/serial.yaml`](config/serial.yaml):

```yaml
nodes:
  - node_id: node1
    junction_id: J5
    port: COM3        # <- change to your machine's port
```

A wrong port is not fatal. That node reports offline and the other two
keep working — but its LEDs stay dark.

To tell which board is which, flash one at a time and run
`python scripts/list_serial_ports.py --probe`, which opens each port,
sends `PING` and reports whether an AEMTIS node answers.

## Flashing

One sketch serves all three boards; only `AEMTIS_JUNCTION` differs.

1. Open [`firmware/arduino_signal_node/arduino_signal_node.ino`](firmware/arduino_signal_node/arduino_signal_node.ino).
2. Set the junction for this board:

```c
#define AEMTIS_JUNCTION "J5"     // "J6" for the second, "J7" for the third
```

3. Select **Arduino UNO** and the correct port, then **Upload**.
4. Open the serial monitor at **9600 baud** — 9600, not 115200; the
   protocol runs at 9600.
5. Confirm `READY,J5,1.0.0`.
6. Type `PING,J5` and press Enter. Confirm `ACK,J5,OK`.

Repeat for each board with its own junction ID.

Because the junction ID is compiled in, crossed USB cables cannot light
the wrong model: a board rejects any message addressed to another
junction with `ERR,WRONG_NODE`.

## The junction mapping

| Logical | Real junction | Board | Port |
| --- | --- | --- | --- |
| J5 | Variety Square | node1 | `auto` |
| J6 | Jhansi Rani Square | node2 | `auto` |
| J7 | Panchsheel Talkies Square | node3 | `auto` |

This is the mapping in `config/junctions.yaml` (`node_id`) and
`config/serial.yaml` (`node_id` → `port`). Keep them in agreement: every
junction has exactly one board.

The four logical directions are **not** the physical arms of the real
intersection. They are four tabletop approaches per junction.

## Testing incrementally

The recommended order, with the command for each step. Steps 1–9 need a board; step 10 is the software check.

| # | Step | How |
| --- | --- | --- |
| 1 | One board alone | Flash, `PING`, confirm `ACK`. |
| 2 | Every LED | `python scripts/test_signal_node.py --node node1 --sweep` |
| 3 | Transitions | Same script: red → amber → green on each direction. |
| 4 | Malformed commands | `python scripts/test_signal_node.py --node node1 --malformed` |
| 5 | Wrong junction ID | `--wrong-node`; expect `ERR,...,WRONG_NODE` |
| 6 | All three connected | Run the script per node. |
| 7 | Different states at once | `--all-three`; confirm no board copies another. |
| 8 | Disconnect one | Unplug node2 mid-sweep; the other two keep working. |
| 9 | Reconnect | Replug; the host resends the full state. |
| 10 | Match the simulation | Start `main.py`, open the map window, and compare each board's LEDs to its junction's stop bars and its card's LEDs row. |
| 11 | Latency (report Table 5.5) | `python scripts/test_signal_node.py --node node1 --latency 200` per board. It saves mean, median, p95 and range to `data/hardware/latency_<node>_<time>.json`. A run with boards attached also records them in `summary.json → hardware.latency`. |
| 12 | Fail-safe | Stop `main.py` without unplugging; after 15 s the board shows ALL RED. (Unplugging a USB-powered UNO simply turns it off.) |

`scripts/test_signal_node.py` drives a real board through these steps.

## Verifying without any hardware

Everything that does not need a board, does not need a board:

```bash
python scripts/simulate_signal_nodes.py --self-test
python scripts/list_serial_ports.py
python main.py --check
```

`--self-test` runs the protocol state machine — including the lost-link
behaviour — against a simulated board, so the host's parsing is exercised
without a USB cable. All 12 cases pass.

## What the LEDs show

The host sends the whole junction state in one message, so a dropped line
cannot leave one arm green while another is still amber:

```
SET,J6,ALL,NORTH,GREEN,EAST,RED,SOUTH,GREEN,WEST,RED,25
```

- Two directions may be green at once if they do not conflict (north and
  south together, for example).
- During clearance the state is amber, then all-red, on the same schedule
  as the simulation.
- **If the host stops talking for 15 s, the board shows ALL RED on every
  approach** (the report's fail-safe; set `FAILSAFE_FLASHING_AMBER` to 1 in
  the sketch, and `failsafe: flashing_amber` in `config/serial.yaml`, for
  flashing amber instead). Unplugging a USB-powered UNO cuts its power, so
  its LEDs simply go dark. It does not hold the last green. A green light is a claim
  that the junction is being controlled, and a host that has stopped
  talking can no longer make that claim.

This firmware behaviour is tested against a protocol model, not against a
board. The wire format and the error responses are described at the top of
[`arduino_signal_node.ino`](firmware/arduino_signal_node/arduino_signal_node.ino).

## What has not been verified

Three boards (J5, J6, J7) have now been flashed and connected: each
identifies itself (`READY,<junction>`), `port: auto` matches it to its
junction whatever the COM number, and all three come online within about
10 s of a run starting, with the LEDs following the controller.

- Reconnect and resynchronisation after unplugging mid-run are tested
  against a protocol state machine, not timed on real USB.
- `scripts/test_signal_node.py` (the nine board checks) has not been run
  against the boards.
