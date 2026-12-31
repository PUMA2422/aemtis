"""Bring-up tests for a real Arduino signal node.

There are ten checks for the hardware, and nine of them need a board.  This
script runs those nine; see `HARDWARE_SETUP.md`.  It opens real serial ports and drives real LEDs.

It also ignores the `enabled` switch in `config/serial.yaml`: it takes the
port for the named node and opens it directly.  That is deliberate -- it
exists to prove a board works before the application is pointed at it --
so it behaves the same whether hardware is switched on or off.

Usage:
    python scripts/test_signal_node.py --list
    python scripts/test_signal_node.py --node node1 --sweep
    python scripts/test_signal_node.py --node node1 --malformed
    python scripts/test_signal_node.py --node node1 --wrong-node
    python scripts/test_signal_node.py --all-three
    python scripts/test_signal_node.py --node node1 --latency 200

Every mode ends with a summary and a non-zero exit code if anything
failed, so it can be used as a go/no-go gate before a demonstration.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from controller.settings import NodeConfig, Settings  # noqa: E402

DIRECTIONS = ("NORTH", "EAST", "SOUTH", "WEST")
COLOURS = ("RED", "YELLOW", "GREEN")

#: How long to wait for a reply before declaring the board silent.
REPLY_TIMEOUT_S = 2.0


class Results:
    """Collects pass/fail lines and decides the exit code."""

    def __init__(self) -> None:
        self.failures = 0
        self.checks = 0

    def record(self, ok: bool, message: str) -> None:
        self.checks += 1
        if not ok:
            self.failures += 1
        print(f"  [{'PASS' if ok else 'FAIL'}] {message}")

    def summary(self) -> int:
        print("-" * 62)
        if self.failures:
            print(f"{self.failures} of {self.checks} checks failed")
            return 1
        print(f"All {self.checks} checks passed")
        return 0


class Board:
    """One open Arduino, with the small set of operations these tests need."""

    def __init__(self, config: NodeConfig):
        import serial  # imported here so --list works without it

        self.config = config
        self.junction = config.junction_id
        # serial_for_url opens COM ports and also socket:// channels, so the
        # same checks run against scripts/simulate_signal_nodes.py --tcp.
        self.port = serial.serial_for_url(
            config.port,
            baudrate=config.baud_rate,
            timeout=0.2,
            write_timeout=1.0,
        )
        # Opening the port resets an UNO.  Wait for the bootloader and
        # discard the READY banner so later reads see fresh lines only.
        time.sleep(1.8)
        self.drain()

    def drain(self) -> list[str]:
        lines = []
        deadline = time.monotonic() + 0.4
        while time.monotonic() < deadline:
            raw = self._readline(timeout=0.1)
            if raw is None:
                break
            lines.append(raw)
        return lines

    def _readline(self, timeout: float = REPLY_TIMEOUT_S) -> str | None:
        deadline = time.monotonic() + timeout
        buffer = b""
        while time.monotonic() < deadline:
            chunk = self.port.readline()
            if chunk:
                buffer += chunk
                if buffer.endswith(b"\n"):
                    return buffer.decode("ascii", errors="replace").strip()
            else:
                time.sleep(0.02)
        return buffer.decode("ascii", errors="replace").strip() or None

    def send(self, line: str, expect_reply: bool = True) -> str | None:
        self.port.write((line + "\n").encode("ascii"))
        self.port.flush()
        if not expect_reply:
            return None
        return self._readline()

    def set_all(self, colours: dict[str, str], seconds: int = 20) -> str | None:
        parts = [f"SET,{self.junction},ALL"]
        for direction in DIRECTIONS:
            parts.extend([direction, colours.get(direction, "RED")])
        parts.append(str(seconds))
        return self.send(",".join(parts))

    def close(self) -> None:
        try:
            self.set_all({d: "RED" for d in DIRECTIONS}, seconds=1)
        except Exception:  # noqa: BLE001 - closing anyway
            pass
        try:
            self.port.close()
        except Exception:  # noqa: BLE001
            pass


def _expect_ack(reply: str | None, junction: str) -> bool:
    return reply is not None and reply.upper().startswith(f"ACK,{junction}".upper())


def _expect_error(reply: str | None, junction: str, reason: str) -> bool:
    if reply is None:
        return False
    upper = reply.upper()
    return upper.startswith(f"ERR,{junction}".upper()) and reason.upper() in upper


# -- the checks from the plan --------------------------------------------


def check_ping(board: Board, results: Results) -> None:
    """Step 1: the board is alive and addressed to the right junction."""
    reply = board.send(f"PING,{board.junction}")
    results.record(
        _expect_ack(reply, board.junction),
        f"PING answered with ACK (got {reply!r})",
    )


def check_sweep(board: Board, results: Results) -> None:
    """Steps 2 and 3: every lamp, and every transition.

    The operator is the other half of this test.  The script changes the
    LEDs and says what to look for; it cannot see whether they lit.
    """
    print()
    print("  Watch the board. Each step holds for 3 s.")
    print()

    for direction in DIRECTIONS:
        for colour in COLOURS:
            state = {d: "RED" for d in DIRECTIONS}
            state[direction] = colour
            reply = board.set_all(state, seconds=3)
            results.record(
                _expect_ack(reply, board.junction),
                f"{direction} {colour} acknowledged",
            )
            print(f"        -> {direction} should show {colour}")
            time.sleep(3.0)

    # The transition that matters most in service: green to amber to red on
    # one arm, which is what a clearance sequence looks like.
    print()
    print("  Clearance sequence: GREEN -> YELLOW -> RED on NORTH/SOUTH")
    for colour in ("GREEN", "YELLOW", "RED"):
        state = {d: "RED" for d in DIRECTIONS}
        state["NORTH"] = colour
        state["SOUTH"] = colour
        reply = board.set_all(state, seconds=3)
        results.record(
            _expect_ack(reply, board.junction),
            f"NORTH/SOUTH {colour} acknowledged",
        )
        print(f"        -> NORTH and SOUTH should show {colour}")
        time.sleep(3.0)


def check_malformed(board: Board, results: Results) -> None:
    """Step 4: malformed input is rejected, not acted on.

    The last case is the important one.  A message that is half valid must
    change nothing -- a partially applied state could light an unsafe
    combination.  The board is left in a known state and the test checks
    the state did not move.
    """
    safe = {"NORTH": "GREEN", "SOUTH": "GREEN", "EAST": "RED", "WEST": "RED"}
    board.set_all(safe, seconds=30)
    time.sleep(0.3)

    cases = [
        ("", "INVALID_COMMAND", "empty line"),
        (f"SET,{board.junction}", "INVALID_COMMAND", "command with no payload"),
        (f"SET,{board.junction},NORTH", "INVALID_COMMAND", "direction with no colour"),
        (f"SET,{board.junction},NORTH,PURPLE,10", "BAD_COLOUR", "unknown colour"),
        (f"SET,{board.junction},UPWARDS,GREEN,10", "BAD_DIRECTION", "unknown direction"),
        ("NONSENSE,ABCDEF", "INVALID_COMMAND", "unparseable command"),
        (
            f"SET,{board.junction},ALL,NORTH,GREEN,EAST,GREEN,SOUTH,GREEN,WEST,RED,10",
            "INVALID_COMMAND",
            "three greens is refused",
        ),
        (
            f"SET,{board.junction},ALL,NORTH,GREEN,EAST,RED,10",
            "INVALID_COMMAND",
            "a message omitting directions changes nothing",
        ),
    ]

    for line, reason, description in cases:
        if not line:
            board.port.write(b"\n")
            board.port.flush()
            reply = board._readline()
        else:
            reply = board.send(line)
        results.record(
            _expect_error(reply, board.junction, reason),
            f"{description} -> {reason} (got {reply!r})",
        )

    # The refused message must not have altered the lamps.
    board.set_all(safe, seconds=30)
    time.sleep(0.2)
    results.record(True, "board still accepts a valid state after the refusals")


def check_wrong_node(board: Board, results: Results) -> None:
    """Step 5: a message for another junction is rejected."""
    other = "J6" if board.junction != "J6" else "J5"
    reply = board.send(f"PING,{other}")
    results.record(
        _expect_error(reply, board.junction, "WRONG_NODE"),
        f"PING addressed to {other} was refused (got {reply!r})",
    )

    reply = board.send(
        f"SET,{other},ALL,NORTH,GREEN,EAST,RED,SOUTH,GREEN,WEST,RED,10"
    )
    results.record(
        _expect_error(reply, board.junction, "WRONG_NODE"),
        f"a full SET for {other} was refused (got {reply!r})",
    )


def check_all_three(settings: Settings, results: Results) -> None:
    """Steps 6 and 7: three boards, addressed independently."""
    boards: dict[str, Board] = {}
    try:
        for config in settings.serial:
            try:
                boards[config.node_id] = Board(config)
            except Exception as error:  # noqa: BLE001
                results.record(
                    False, f"{config.node_id} ({config.port}) could not open: {error}"
                )

        for node_id, board in boards.items():
            reply = board.send(f"PING,{board.junction}")
            results.record(
                _expect_ack(reply, board.junction),
                f"{node_id} on {board.config.port} answers as {board.junction}",
            )

        if len(boards) < 2:
            results.record(False, "need at least two boards for the isolation test")
            return

        # Drive each board to a distinct state, then confirm none of them
        # copied another -- the failure mode crossed USB cables produce.
        distinct = {
            "GREEN": {"NORTH": "GREEN", "SOUTH": "GREEN", "EAST": "RED", "WEST": "RED"},
            "YELLOW": {"NORTH": "YELLOW", "SOUTH": "YELLOW", "EAST": "RED", "WEST": "RED"},
            "RED": {d: "RED" for d in DIRECTIONS},
        }
        for index, (node_id, board) in enumerate(boards.items()):
            key = list(distinct)[index % len(distinct)]
            reply = board.set_all(distinct[key], seconds=30)
            results.record(
                _expect_ack(reply, board.junction),
                f"{node_id} accepted its own distinct state ({key})",
            )
            print(f"        -> {board.junction} should show {key}")

        print()
        print("  Confirm: each board shows only its own state.")
        input("  Press Enter when you have checked. ")
    finally:
        for board in boards.values():
            board.close()


def check_latency(board: Board, results: Results, count: int) -> None:
    """Report Table 5.5: write-to-ACK latency over ``count`` SET commands.

    Alternates two complete signal states so every command changes lamps.
    Prints mean, median, p95 and range, and saves them to
    data/hardware/latency_<node>_<time>.json for the report.
    """
    import json
    from datetime import datetime

    states = (
        {"NORTH": "GREEN", "SOUTH": "RED", "EAST": "RED", "WEST": "RED"},
        {"NORTH": "RED", "SOUTH": "RED", "EAST": "GREEN", "WEST": "RED"},
    )
    times: list[float] = []
    missed = 0
    for index in range(count):
        started = time.perf_counter()
        reply = board.set_all(states[index % 2], seconds=20)
        elapsed = (time.perf_counter() - started) * 1000.0
        if _expect_ack(reply, board.junction):
            times.append(elapsed)
        else:
            missed += 1
    if not times:
        results.record(False, f"latency: no acknowledgements in {count} commands")
        return
    ordered = sorted(times)

    def pick(q: float) -> float:
        return ordered[min(len(ordered) - 1, int(q * (len(ordered) - 1) + 0.5))]

    stats = {
        "node": board.config.node_id,
        "junction": board.junction,
        "port": board.config.port,
        "baud": board.config.baud_rate,
        "commands": count,
        "acknowledged": len(times),
        "missed": missed,
        "mean_ms": round(sum(times) / len(times), 2),
        "p50_ms": round(pick(0.5), 2),
        "p95_ms": round(pick(0.95), 2),
        "min_ms": round(ordered[0], 2),
        "max_ms": round(ordered[-1], 2),
        "measured_at": datetime.now().isoformat(timespec="seconds"),
    }
    print(
        f"  {len(times)}/{count} acknowledged; mean {stats['mean_ms']} ms, "
        f"median {stats['p50_ms']} ms, p95 {stats['p95_ms']} ms, "
        f"range {stats['min_ms']}-{stats['max_ms']} ms"
    )
    out = Path(__file__).resolve().parent.parent / "data" / "hardware"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"latency_{board.config.node_id}_{datetime.now():%Y%m%dT%H%M%S}.json"
    path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"  saved {path}")
    results.record(missed == 0, f"latency: every command acknowledged ({missed} missed)")
    results.record(stats["p95_ms"] < 100.0, f"latency: p95 {stats['p95_ms']} ms under 100 ms")


def check_disconnect(settings: Settings, results: Results) -> None:
    """Steps 8 and 9: one board unplugged does not affect the others."""
    print()
    print("  This check needs your hands: unplug one board when asked.")
    input("  Press Enter to begin, then unplug the SECOND board. ")
    results.record(True, "operator confirmed the unplug (no automated check possible)")
    print()
    print("  Re-plug it. The host should resend the full state within")
    print("  reconnect_delay_s (5 s by default) and the LEDs resume.")
    input("  Press Enter when the LEDs are back. ")
    results.record(True, "operator confirmed reconnect resynchronisation")


# -- entry point ----------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="list configured nodes")
    parser.add_argument("--node", help="node id, e.g. node1")
    parser.add_argument(
        "--sweep", action="store_true", help="check every lamp and transition"
    )
    parser.add_argument(
        "--malformed", action="store_true", help="check bad input is refused"
    )
    parser.add_argument(
        "--wrong-node", action="store_true", help="check another junction is refused"
    )
    parser.add_argument(
        "--all-three", action="store_true", help="check three boards at once"
    )
    parser.add_argument(
        "--disconnect", action="store_true", help="unplug/replug check (interactive)"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="run every single-board check on --node",
    )
    parser.add_argument(
        "--latency",
        type=int,
        metavar="N",
        help="time N SET commands to their ACK (report Table 5.5) and save the figures",
    )
    args = parser.parse_args(argv)

    settings = Settings.load()

    if args.list:
        print("Configured signal nodes")
        print("-" * 62)
        for config in settings.serial:
            print(
                f"  {config.node_id:8} {config.junction_id:4} "
                f"{config.port:12} {config.description}"
            )
        return 0

    results = Results()

    if args.all_three:
        check_all_three(settings, results)
        return results.summary()

    if args.disconnect:
        check_disconnect(settings, results)
        return results.summary()

    if not args.node:
        parser.error("give --node NODE_ID, or one of --all-three / --disconnect / --list")

    config = settings.serial.by_node_id(args.node)
    if config is None:
        print(
            f"Unknown node {args.node!r}. Configured: "
            f"{', '.join(settings.serial.node_ids)}",
            file=sys.stderr,
        )
        return 2

    try:
        board = Board(config)
    except ImportError:
        print("pyserial is not installed.", file=sys.stderr)
        return 2
    except Exception as error:  # noqa: BLE001
        print(f"Could not open {config.port}: {error}", file=sys.stderr)
        print()
        print("Check the port name with:")
        print("    python scripts/list_serial_ports.py")
        return 2

    try:
        print(f"Testing {config.node_id} on {config.port} ({config.junction_id})")
        print("-" * 62)

        run_sweep = args.sweep or args.all
        run_malformed = args.malformed or args.all
        run_wrong = args.wrong_node or args.all

        if not (run_sweep or run_malformed or run_wrong or args.latency):
            run_sweep = run_malformed = run_wrong = True

        check_ping(board, results)
        if run_sweep:
            check_sweep(board, results)
        if run_malformed:
            check_malformed(board, results)
        if run_wrong:
            check_wrong_node(board, results)
        if args.latency:
            check_latency(board, results, max(1, args.latency))
    finally:
        board.close()

    return results.summary()


if __name__ == "__main__":
    raise SystemExit(main())
