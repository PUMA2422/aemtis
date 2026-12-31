"""List the serial ports on this machine and what they appear to be.

Run this before editing `config/serial.yaml`: the port names there are the
ones on the machine the project was developed on, and `COM3`/`COM4`/`COM5`
will almost certainly be different somewhere else.

Nothing here opens a port, so it is safe to run while the application is
running and safe to run with no boards attached.

Usage:
    python scripts/list_serial_ports.py
    python scripts/list_serial_ports.py --probe
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from controller.serial_gateway import PYSERIAL_AVAILABLE  # noqa: E402


#: Substrings that identify a USB-serial bridge.  The UNO R3 uses one of
#: the first two; clones vary.  This is a hint for a human reader, not a
#: filter -- an unknown adapter still belongs in the list, because refusing
#: to show a port is worse than showing one that turns out to be a mouse.
KNOWN_BRIDGES = (
    ("Arduino", "official Arduino board"),
    ("CH340", "CH340 USB-serial (common UNO clone)"),
    ("CH341", "CH341 USB-serial (common UNO clone)"),
    ("CP210", "CP210x USB-serial (ESP32 dev boards)"),
    ("FTDI", "FTDI USB-serial"),
    ("Silicon Labs", "CP210x USB-serial (ESP32)"),
    ("USB-SERIAL", "generic USB-serial"),
    ("1a86", "QinHeng CH34x"),
    ("10c4", "Silicon Labs CP210x"),
    ("2341", "Arduino"),
)


def _describe(text: str) -> str:
    for needle, label in KNOWN_BRIDGES:
        if needle.lower() in text.lower():
            return label
    return "unrecognised adapter"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--probe",
        action="store_true",
        help="open each port briefly to see if anything answers",
    )
    args = parser.parse_args(argv)

    if not PYSERIAL_AVAILABLE:
        print("pyserial is not installed, so no ports can be listed.")
        print()
        print("  python -m pip install pyserial")
        print()
        print("The application runs without it: no port is opened, every")
        print("signal node reports disabled, and the simulation is unaffected.")
        return 0

    from serial.tools import list_ports  # type: ignore

    ports = sorted(list_ports.comports(), key=lambda port: port.device)

    print("Serial ports on this machine")
    print("-" * 62)
    if not ports:
        print("  none found")
        print()
        print("That is expected with no hardware attached. The application")
        print("treats it as a normal state: serial output is switched off in")
        print("config/serial.yaml, every node reports disabled, and the")
        print("simulation and dashboard run normally.")
        return 0

    for port in ports:
        description = " ".join(
            str(part)
            for part in (port.description, port.manufacturer, port.hwid)
            if part
        )
        print(f"  {port.device:12} {port.description or 'no description'}")
        print(f"  {'':12} {_describe(description)}")
        if port.hwid:
            print(f"  {'':12} {port.hwid}")

    print("-" * 62)
    print(f"  {len(ports)} port(s) found")
    print()
    print("Map three of these to J5, J6 and J7 in config/serial.yaml.")
    print("A wrong port is not fatal -- that node reports offline and the")
    print("run continues -- but the LEDs for that junction will stay dark.")
    print()
    print("To identify which board is which, flash one at a time and")
    print("re-run this script, or watch the ports appear as you plug them")
    print("in.")

    if args.probe:
        print()
        print("Probing (each port is opened for 2 s):")
        _probe(ports)

    return 0


def _probe(ports) -> None:
    """Open each port briefly and report whether anything answers.

    A board that is powered but not flashed still answers ``PING`` with
    nothing, so "silent" here means "no sketch is running", not "no board".
    Only a ``READY`` or ``ACK`` line counts as an answering AEMTIS node.
    """
    import time

    import serial  # type: ignore

    from controller.serial_gateway import _excluded
    from controller.settings import Settings

    exclude = Settings.load().serial.exclude_ports
    for port in ports:
        if any(_excluded(item, port.device, set((port.hwid or "").upper().split())) for item in exclude):
            # Opening it would reset the device (the ESP32-CAM on its base).
            print(f"  {port.device:12} skipped: listed in exclude_ports (config/serial.yaml)")
            continue
        answer = None
        try:
            with serial.Serial(
                port=port.device, baudrate=9600, timeout=1.0
            ) as connection:
                time.sleep(2.0)  # the UNO resets when the port opens; clones boot slower
                connection.reset_input_buffer()
                connection.write(b"PING,?\n")
                connection.flush()
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline and answer is None:
                    line = connection.readline().decode(
                        "ascii", errors="replace"
                    ).strip()
                    if line.startswith(("READY,", "ACK,", "ERR,")):
                        answer = line
        except Exception as error:  # noqa: BLE001 - a busy port is normal
            print(f"  {port.device:12} could not open: {error}")
            continue

        if answer:
            print(f"  {port.device:12} answered: {answer}")
        else:
            print(f"  {port.device:12} opened, no AEMTIS reply")


if __name__ == "__main__":
    raise SystemExit(main())
