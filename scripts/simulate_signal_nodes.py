"""A loopback serial simulator for the Arduino signal nodes.

Why this exists
---------------
There is no Arduino attached to this machine, and the firmware cannot be
compiled here either.  That leaves the serial gateway untested, which is
exactly the part most likely to be wrong: timeouts, retries, wrong-node
rejection and reconnects are all easy to get subtly incorrect and
impossible to notice until the hardware arrives.

This script creates a virtual serial port pair on platforms that support
one (``pyserial``'s ``loop://`` is in-process only; the useful one is
``com0com`` on Windows or ``socat`` on Linux), and otherwise runs the
firmware's message handling as a pure-Python state machine, so the
*protocol* can be tested without a port at all.

Two modes
---------
``python scripts/simulate_signal_nodes.py --self-test``
    Runs the protocol state machine against a table of cases and reports
    pass or fail.  No serial port involved.

``python scripts/simulate_signal_nodes.py --port COM20 --junction J5``
    Connects to a virtual port and behaves like a flashed board, so a real
    gateway can be pointed at it.  Requires a virtual port pair.

The state machine mirrors ``firmware/arduino_signal_node/arduino_signal_node.ino``
line for line.  If you change one, change the other; the self-test exists
to keep them honest.
"""

from __future__ import annotations

import argparse
import socket
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from controller.virtual_node import VirtualSignalNode  # noqa: E402


class NodeSimulator(VirtualSignalNode):
    """The firmware's message handling, in Python.

    This is :class:`controller.virtual_node.VirtualSignalNode` -- the same
    twin the gateway uses for a junction whose board is absent -- so the
    self-test below checks the code that actually runs.
    """

    def __init__(self, junction: str = "J5", version: str = "1.0.0", **kwargs):
        super().__init__(junction, version=version, **kwargs)


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------


CASES = [
    # (description, line, expected reply, expected lamp after)
    (
        "valid whole-junction command",
        "SET,J5,ALL,NORTH,GREEN,EAST,RED,SOUTH,GREEN,WEST,RED,25",
        "ACK,J5,OK",
        {"NORTH": "GREEN", "EAST": "RED", "SOUTH": "GREEN", "WEST": "RED"},
    ),
    (
        "message for another board is rejected",
        "SET,J6,ALL,NORTH,GREEN,EAST,RED,SOUTH,GREEN,WEST,RED,25",
        "ERR,J5,WRONG_NODE",
        None,
    ),
    (
        "unknown command",
        "FROB,J5,NORTH,GREEN,10",
        "ERR,J5,INVALID_COMMAND",
        None,
    ),
    (
        "missing direction",
        "SET,J5,ALL,NORTH,GREEN,EAST,RED,SOUTH,GREEN,25",
        "ERR,J5,BAD_DIRECTION",
        None,
    ),
    (
        "bad colour",
        "SET,J5,ALL,NORTH,BLUE,EAST,RED,SOUTH,GREEN,WEST,RED,25",
        "ERR,J5,BAD_COLOUR",
        None,
    ),
    (
        "duplicate direction",
        "SET,J5,ALL,NORTH,GREEN,EAST,RED,SOUTH,GREEN,EAST,RED,25",
        "ERR,J5,INVALID_COMMAND",
        None,
    ),
    (
        "three greens is rejected",
        "SET,J5,ALL,NORTH,GREEN,EAST,GREEN,SOUTH,GREEN,WEST,RED,25",
        "ERR,J5,INVALID_COMMAND",
        None,
    ),
    (
        "all red",
        "SET,J5,ALL_RED,1",
        "ACK,J5,OK",
        {"NORTH": "RED", "EAST": "RED", "SOUTH": "RED", "WEST": "RED"},
    ),
    (
        "ping",
        "PING,J5",
        "ACK,J5,OK",
        None,
    ),
    (
        "single direction form",
        "SET,J5,WEST,YELLOW,3",
        "ACK,J5,OK",
        {"WEST": "YELLOW"},
    ),
]


def self_test() -> int:
    failures = 0
    print("AEMTIS signal node protocol self-test")
    print("-" * 62)

    for description, line, expected_reply, expected_lamps in CASES:
        node = NodeSimulator(junction="J5")
        before = dict(node.lamps)
        reply = node.receive(line)
        ok = reply == expected_reply

        if ok and expected_lamps is not None:
            for direction, colour in expected_lamps.items():
                if node.lamps[direction] != colour:
                    ok = False
                    break

        if ok and expected_lamps is None and reply.startswith("ERR"):
            # A rejected message must not change any lamp.
            if node.lamps != before:
                ok = False

        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {description}")
        if not ok:
            failures += 1
            print(f"         sent:     {line}")
            print(f"         expected: {expected_reply}")
            print(f"         got:      {reply}")
            print(f"         lamps:    {node.lamps}")

    # Link-loss behaviour, which the table above cannot express.
    node = NodeSimulator(junction="J5")
    node.receive("SET,J5,ALL,NORTH,GREEN,EAST,RED,SOUTH,GREEN,WEST,RED,25")
    node.lose_link()
    ok = all(colour == "RED" for colour in node.lamps.values())
    print(f"  [{'PASS' if ok else 'FAIL'}] link loss shows ALL RED (the sketch's default fail-safe), not green")
    failures += 0 if ok else 1

    amber = NodeSimulator(junction="J5", failsafe="flashing_amber")
    amber.receive("SET,J5,ALL,NORTH,GREEN,EAST,RED,SOUTH,GREEN,WEST,RED,25")
    amber.lose_link()
    ok = all(colour == "YELLOW" for colour in amber.lamps.values())
    print(f"  [{'PASS' if ok else 'FAIL'}] built for flashing amber, link loss shows amber, not green")
    failures += 0 if ok else 1

    node.receive("PING,J5")
    ok = not node.link_lost
    print(f"  [{'PASS' if ok else 'FAIL'}] a message restores the link")
    failures += 0 if ok else 1

    print("-" * 62)
    if failures:
        print(f"{failures} case(s) failed")
        return 1
    print(f"All {len(CASES) + 2} cases passed")
    return 0


# ---------------------------------------------------------------------------
# Virtual port mode
# ---------------------------------------------------------------------------


def serve(port: str, junction: str, baud: int) -> int:
    """Behave like a flashed board on a real (virtual) serial port."""
    try:
        import serial
    except ImportError:
        print(
            "pyserial is not installed, so the virtual port mode cannot run.",
            file=sys.stderr,
        )
        return 1

    node = NodeSimulator(junction=junction)

    try:
        connection = serial.Serial(port=port, baudrate=baud, timeout=0.5)
    except Exception as error:  # noqa: BLE001
        print(f"Could not open {port}: {error}", file=sys.stderr)
        return 1

    print(f"Simulating {junction} on {port} ({baud} baud). Ctrl-C to stop.")
    connection.write((node.banner() + "\n").encode("ascii"))
    connection.flush()

    try:
        while True:
            raw = connection.readline()
            if not raw:
                continue
            line = raw.decode("ascii", errors="ignore").strip()
            if not line:
                continue
            reply = node.receive(line)
            if reply is not None:
                connection.write((reply + "\n").encode("ascii"))
                connection.flush()
            print(f"  <- {line}")
            if reply:
                print(f"  -> {reply}")
    except KeyboardInterrupt:
        print("\nstopped")
        return 0
    finally:
        try:
            connection.close()
        except Exception:  # noqa: BLE001
            pass


class TcpBoard:
    """A pretend board on a TCP socket, for the ``socket://`` channel.

    Point a node at it with ``port: socket://127.0.0.1:<port>`` in
    ``config/serial.yaml`` and the gateway treats it exactly like a board
    on a COM port: handshake, ACKs, keepalive, lost-link, reconnect.  Stop
    it and the junction falls back to its software twin; start it again and
    the junction moves back.
    """

    def __init__(self, junction: str, host: str = "127.0.0.1", port: int = 0,
                 *, verbose: bool = False):
        self.node = NodeSimulator(junction=junction)
        self.verbose = verbose
        self._server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server.bind((host, port))
        self._server.listen(1)
        self._server.settimeout(0.2)
        self.host, self.port = self._server.getsockname()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._clients: list[socket.socket] = []

    @property
    def url(self) -> str:
        return f"socket://{self.host}:{self.port}"

    def start(self) -> "TcpBoard":
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        for client in list(self._clients):
            try:
                client.close()
            except OSError:
                pass
        try:
            self._server.close()
        except OSError:
            pass
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                client, _ = self._server.accept()
            except (socket.timeout, OSError):
                continue
            self._clients.append(client)
            threading.Thread(target=self._serve, args=(client,), daemon=True).start()

    def _serve(self, client: socket.socket) -> None:
        client.settimeout(0.2)
        buffer = b""
        try:
            client.sendall((self.node.banner() + "\n").encode("ascii"))
            while not self._stop.is_set():
                try:
                    chunk = client.recv(256)
                except socket.timeout:
                    continue
                if not chunk:
                    break
                buffer += chunk
                while b"\n" in buffer:
                    raw, buffer = buffer.split(b"\n", 1)
                    line = raw.decode("ascii", errors="ignore").strip()
                    if not line:
                        continue
                    reply = self.node.receive(line)
                    if self.verbose:
                        print(f"  <- {line}")
                        if reply:
                            print(f"  -> {reply}")
                    if reply is not None:
                        client.sendall((reply + "\n").encode("ascii"))
        except OSError:
            pass
        finally:
            try:
                client.close()
            except OSError:
                pass


def serve_tcp(port: int, junction: str, host: str) -> int:
    board = TcpBoard(junction, host=host, port=port, verbose=True).start()
    print(
        f"Simulating the {junction} board on {board.url}. In config/serial.yaml "
        f"set that node's port to: {board.url}\nCtrl-C to stop."
    )
    try:
        while True:
            time.sleep(1.0)
            board.node.tick()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        board.stop()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="run the protocol state machine self-test and exit",
    )
    parser.add_argument("--port", help="virtual serial port to serve on")
    parser.add_argument(
        "--tcp",
        type=int,
        metavar="PORT",
        help="serve a pretend board on this TCP port (socket:// channel)",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument(
        "--junction",
        default="J5",
        help="which junction this simulated board represents",
    )
    parser.add_argument("--baud", type=int, default=9600)
    args = parser.parse_args(argv)

    if args.tcp is not None:
        return serve_tcp(args.tcp, args.junction, args.host)

    if args.self_test or not args.port:
        return self_test()

    return serve(args.port, args.junction, args.baud)


if __name__ == "__main__":
    raise SystemExit(main())
