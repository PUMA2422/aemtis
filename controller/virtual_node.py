"""A software twin of the Arduino signal-node firmware.

When a junction's board is not attached, the serial gateway does not just
drop that junction's commands: it sends the *same protocol lines* to one of
these objects instead.  The virtual node parses them exactly as
``firmware/arduino_signal_node/arduino_signal_node.ino`` does, keeps the
lamp state the board would be showing, and answers ``ACK``/``ERR`` the way
the board would.

That gives three things:

* the dashboard can show what the LEDs *would* show for every junction,
  whether or not its board is plugged in;
* the full host-side path -- formatting, acknowledgement, counters, lost-link
  behaviour -- is exercised on every run, not only on demo day;
* a board that drops off mid-run is replaced by its twin without the rest
  of the system noticing, and the twin is replaced by the board again when
  it comes back.

Keep this file in step with the sketch.  ``scripts/simulate_signal_nodes.py
--self-test`` runs the protocol cases against this class.
"""

from __future__ import annotations

import threading
import time
from typing import Callable

DIRECTIONS = ("NORTH", "EAST", "SOUTH", "WEST")
COLOURS = ("RED", "YELLOW", "GREEN")

#: Same as LINK_TIMEOUT_MS in the sketch.
LINK_TIMEOUT_S = 15.0

#: The sketch's fail-safe on a lost link (FAILSAFE_FLASHING_AMBER): steady
#: all red by default, as in the project report; or flashing amber.
FAILSAFE_ALL_RED = "all_red"
FAILSAFE_FLASHING_AMBER = "flashing_amber"

FIRMWARE_VERSION = "1.0.0-sim"


class VirtualSignalNode:
    """The firmware's message handling and lamp state, in Python.

    ``lamps`` is what an observer would see: the commanded colours, or the
    fail-safe while the link is lost -- all red by default, or all amber
    when the sketch is built for flashing amber (a snapshot of a flashing
    lamp is amber).  ``commanded`` is what the host last asked for, which
    the board restores as soon as the link comes back.
    """

    def __init__(
        self,
        junction: str = "J5",
        *,
        version: str = FIRMWARE_VERSION,
        link_timeout_s: float = LINK_TIMEOUT_S,
        clock: Callable[[], float] = time.monotonic,
        failsafe: str = FAILSAFE_ALL_RED,
    ):
        self.failsafe = failsafe if failsafe in (FAILSAFE_ALL_RED, FAILSAFE_FLASHING_AMBER) else FAILSAFE_ALL_RED
        self.junction = junction
        self.version = version
        self.link_timeout_s = float(link_timeout_s)
        self._clock = clock
        self._lock = threading.Lock()
        self.commanded: dict[str, str] = {d: "RED" for d in DIRECTIONS}
        self.link_lost = False
        self.last_message_at = clock()
        self.received: list[str] = []
        self.sent: list[str] = []
        #: Bounded so a long run does not grow memory.
        self._history_limit = 200

    # -- boot ------------------------------------------------------------

    def banner(self) -> str:
        return f"READY,{self.junction},{self.version}"

    # -- state -----------------------------------------------------------

    @property
    def lamps(self) -> dict[str, str]:
        with self._lock:
            if self.link_lost:
                colour = "YELLOW" if self.failsafe == FAILSAFE_FLASHING_AMBER else "RED"
                return {d: colour for d in DIRECTIONS}
            return dict(self.commanded)

    def tick(self, now: float | None = None) -> bool:
        """Apply the lost-link timeout.  Returns True if the link was lost."""
        now = self._clock() if now is None else now
        with self._lock:
            if not self.link_lost and now - self.last_message_at > self.link_timeout_s:
                self.link_lost = True
            return self.link_lost

    def lose_link(self) -> None:
        """Force the lost-link state, as if the timeout had expired."""
        with self._lock:
            self.link_lost = True


    # -- receive ---------------------------------------------------------

    def receive(self, line: str, now: float | None = None) -> str | None:
        """Handle one line and return the reply the board would send."""
        now = self._clock() if now is None else now
        self.tick(now)
        reply = self._handle(line.strip(), now)
        self._remember(self.received, line)
        if reply is not None:
            self._remember(self.sent, reply)
        return reply

    def _remember(self, bucket: list[str], line: str) -> None:
        bucket.append(line)
        if len(bucket) > self._history_limit:
            del bucket[: len(bucket) - self._history_limit]

    def _handle(self, line: str, now: float) -> str | None:
        if not line:
            return None
        fields = [part.strip() for part in line.split(",")]

        if len(fields) < 2:
            return self._error("INVALID_COMMAND", now)

        command = fields[0].upper()
        if fields[1] != self.junction:
            return self._error("WRONG_NODE", now)

        if command == "PING":
            return self._ack(now)

        if command != "SET":
            return self._error("INVALID_COMMAND", now)

        if len(fields) >= 4 and fields[2].upper() == "ALL_RED":
            with self._lock:
                self.commanded = {d: "RED" for d in DIRECTIONS}
            return self._ack(now)

        if len(fields) >= 12 and fields[2].upper() == "ALL":
            return self._handle_all(fields, now)

        if len(fields) >= 5:
            direction = fields[2].upper()
            colour = fields[3].upper()
            if direction not in DIRECTIONS:
                return self._error("BAD_DIRECTION", now)
            if colour not in COLOURS:
                return self._error("BAD_COLOUR", now)
            with self._lock:
                self.commanded[direction] = colour
            return self._ack(now)

        return self._error("INVALID_COMMAND", now)

    def _handle_all(self, fields: list[str], now: float) -> str:
        pending: dict[str, str] = {}
        body = fields[3:-1]
        if len(body) % 2 != 0:
            return self._error("INVALID_COMMAND", now)

        for position in range(0, len(body), 2):
            direction = body[position].upper()
            colour = body[position + 1].upper()
            if direction not in DIRECTIONS:
                return self._error("BAD_DIRECTION", now)
            if colour not in COLOURS:
                return self._error("BAD_COLOUR", now)
            if direction in pending:
                return self._error("INVALID_COMMAND", now)
            pending[direction] = colour

        if set(pending) != set(DIRECTIONS):
            return self._error("INVALID_COMMAND", now)

        # The sketch refuses more than two green arms: two opposite arms is
        # the most a two-stage junction ever shows.
        if sum(1 for colour in pending.values() if colour == "GREEN") > 2:
            return self._error("INVALID_COMMAND", now)

        with self._lock:
            self.commanded = dict(pending)
        return self._ack(now)

    def _ack(self, now: float) -> str:
        with self._lock:
            self.last_message_at = now
            self.link_lost = False
        return f"ACK,{self.junction},OK"

    def _error(self, reason: str, now: float) -> str:
        # The sketch refreshes its link timer on an error reply too.
        with self._lock:
            self.last_message_at = now
        return f"ERR,{self.junction},{reason}"
