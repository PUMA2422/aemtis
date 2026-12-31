"""Signal-node gateway: a real Arduino when one answers, its twin when not.

Design rule
-----------
**Every junction always has a signal node.**  Each junction's node is
either its Arduino board (``backend = "hardware"``) or a software twin of
the board's firmware (``backend = "simulated"``,
:class:`controller.virtual_node.VirtualSignalNode`).  The control loop does
not know or care which: it calls :meth:`SerialGateway.send_colours` and the
gateway delivers the same protocol line to whichever backend is live.

With ``mode: auto`` (the shipped setting):

* at start, each node tries its configured channel.  A board that answers
  the handshake becomes that junction's backend; otherwise the junction runs
  on its twin straight away, so nothing waits for hardware;
* while on the twin, the node keeps looking for its board every
  ``rescan_interval_s``.  When the board appears it takes over and is sent
  the current state at once;
* if the board stops answering (unplugged, reset, missed acknowledgements)
  the junction drops back to the twin with the same state, mid-run.

Each junction is independent: J5 can be on a real board while J6 and J7
run on twins.  A command for ``J6`` is only ever written to J6's own
channel, and every line carries the junction ID so a crossed cable is
rejected by the board.

The channel is whatever ``port`` says in ``config/serial.yaml``:

* a serial port -- ``COM3``, ``/dev/ttyACM0``;
* a pyserial URL -- ``socket://192.168.1.40:3333`` (a board behind a
  serial-to-Wi-Fi bridge, or ``scripts/simulate_signal_nodes.py --tcp``),
  ``rfc2217://host:port``;
* ``auto`` -- probe the machine's USB serial ports and claim the one whose
  board identifies as this junction.

Threading
---------
One worker thread per node owns that node's channel, its reconnect timer
and its keepalive.  :meth:`send_colours` never blocks on hardware: for a
board it only enqueues; for a twin it applies the line in memory.

Wire protocol: described at the top of
``firmware/arduino_signal_node/arduino_signal_node.ino``.
"""

from __future__ import annotations

import logging
import queue
from collections import deque
import threading
import time
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any

from controller.observation import IST
from controller.settings import NodeConfig, SerialRegistry
from controller.state_store import NodeStatus
from controller.virtual_node import DIRECTIONS, VirtualSignalNode

LOGGER = logging.getLogger(__name__)

#: Optional dependency.  Absence is normal and must not be an error.
try:
    import serial  # type: ignore
    from serial.tools import list_ports  # type: ignore

    PYSERIAL_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised on machines without it
    serial = None
    list_ports = None
    PYSERIAL_AVAILABLE = False

COLOURS = ("RED", "YELLOW", "GREEN")

HARDWARE = "hardware"
SIMULATED = "simulated"
NONE = "none"


@dataclass
class Command:
    """One line to write to one board."""

    junction_id: str
    text: str
    sequence: int
    created_at: float
    expects_ack: bool = True


@dataclass
class Transition:
    """A node changed backend.  Drained by the application and logged."""

    node_id: str
    junction_id: str
    before: str
    after: str
    detail: str
    at: datetime = field(default_factory=lambda: datetime.now(IST))

    def message(self) -> str:
        if self.after == HARDWARE:
            return (
                f"{self.junction_id}: Arduino {self.node_id} connected "
                f"({self.detail}); LEDs now driven by hardware"
            )
        if self.after == SIMULATED:
            return (
                f"{self.junction_id}: {self.node_id} running on its software "
                f"twin ({self.detail})"
            )
        return f"{self.junction_id}: {self.node_id} offline ({self.detail})"


@dataclass
class NodeRuntime:
    """Mutable state for one node, owned by its worker thread."""

    config: NodeConfig
    connection: Any = None
    queue: "queue.Queue[Command | None]" = field(default_factory=queue.Queue)
    thread: threading.Thread | None = None
    stop_event: threading.Event = field(default_factory=threading.Event)
    status: NodeStatus = None  # type: ignore[assignment]
    sequence: int = 0
    attempts: int = 0
    next_attempt_at: float = 0.0
    firmware: str | None = None
    backend: str = NONE
    #: The channel the board was found on (differs from config for ``auto``).
    channel: str = ""
    #: True after a scenario or operator disconnect, until reconnect().
    suspended: bool = False
    #: Last colours the controller asked for, so any backend can be synced.
    last_colours: dict[str, str] = field(default_factory=dict)
    last_green_s: float = 0.0
    last_sent_at: float = 0.0
    missed_acks: int = 0
    virtual: VirtualSignalNode = None  # type: ignore[assignment]
    #: Write-to-acknowledgement times on a real board, milliseconds.
    round_trip_ms: "deque[float]" = field(default_factory=lambda: deque(maxlen=5000))
    #: Decision-to-acknowledgement times (includes queueing), milliseconds.
    actuation_ms: "deque[float]" = field(default_factory=lambda: deque(maxlen=5000))

    def __post_init__(self) -> None:
        if self.status is None:
            self.status = NodeStatus(
                node_id=self.config.node_id,
                junction_id=self.config.junction_id,
                port=self.config.port,
                state="unknown",
                detail="not started",
            )
        if self.virtual is None:
            self.virtual = VirtualSignalNode(
                self.config.junction_id, failsafe=getattr(self.config, "failsafe", "all_red")
            )


class SerialGateway:
    """Routes each junction's signal state to its board or its twin."""

    def __init__(
        self,
        registry: SerialRegistry,
        *,
        warn_on_offline: bool | None = None,
        mode: str | None = None,
    ):
        self.registry = registry
        self.mode = mode or registry.effective_mode
        self.warn_on_offline = (
            registry.warn_on_offline if warn_on_offline is None else warn_on_offline
        )
        self.nodes: dict[str, NodeRuntime] = {}
        self._lock = threading.RLock()
        self._discovery_lock = threading.Lock()
        #: port -> junction that answered on it, learnt while probing.
        self._port_owner: dict[str, str] = {}
        self._transitions: "queue.Queue[Transition]" = queue.Queue()
        self._started = False
        self.commands_sent = 0
        self.acknowledgements = 0
        self.errors = 0

        for node_config in registry:
            self.nodes[node_config.node_id] = NodeRuntime(config=node_config)

    # -- lifecycle -------------------------------------------------------

    @property
    def available(self) -> bool:
        """True when this gateway may drive real boards on this machine."""
        return PYSERIAL_AVAILABLE and self.mode in {"auto", "hardware"}

    @property
    def tries_hardware(self) -> bool:
        return self.mode in {"auto", "hardware"} and PYSERIAL_AVAILABLE

    def start(self) -> None:
        """Bring every node up.  Never raises, never blocks on hardware."""
        if self._started:
            return
        self._started = True

        if self.mode == "off":
            self._mark_all("disabled", "signal-node output switched off")
            return

        if not self.nodes:
            LOGGER.info("No signal nodes configured")
            return

        for runtime in self.nodes.values():
            runtime.stop_event.clear()
            if self.mode == SIMULATED:
                self._use_twin(runtime, "simulated mode: no port is opened")
            elif not PYSERIAL_AVAILABLE:
                if self.mode == "auto":
                    self._use_twin(runtime, "pyserial not installed")
                else:
                    self._set_offline(runtime, "pyserial is not installed")
            else:
                self._set_status(
                    runtime,
                    online=False,
                    state="connecting",
                    detail=f"looking for the board on {runtime.config.port or '?'}",
                )
            self._start_worker(runtime)

    def stop(self) -> None:
        """Stop every worker and close its channel."""
        self._started = False
        for runtime in self.nodes.values():
            runtime.stop_event.set()
            try:
                runtime.queue.put_nowait(None)
            except queue.Full:  # pragma: no cover
                pass
        for runtime in self.nodes.values():
            if runtime.thread is not None:
                runtime.thread.join(timeout=3.0)
            self._close(runtime)

    def _start_worker(self, runtime: NodeRuntime) -> None:
        if runtime.thread is not None and runtime.thread.is_alive():
            return
        thread = threading.Thread(
            target=self._worker,
            args=(runtime,),
            name=f"signal-node-{runtime.config.node_id}",
            daemon=True,
        )
        runtime.thread = thread
        thread.start()

    # -- public API ------------------------------------------------------

    def send_colours(
        self,
        junction_id: str,
        colours: dict[str, str],
        *,
        green_s: float = 0.0,
    ) -> bool:
        """Deliver a junction's lamp state to its board or its twin.

        Returns False only when the junction has no node at all, or its node
        is switched off or suspended.  That is a normal outcome.
        """
        node = self._node_for_junction(junction_id)
        if node is None:
            return False

        with self._lock:
            node.last_colours = {
                direction: _clean_colour(colours.get(direction, "RED"))
                for direction in DIRECTIONS
            }
            node.last_green_s = float(green_s)
            backend = node.backend
            suspended = node.suspended

        if suspended or backend == NONE:
            return False

        line = self._format_all(junction_id, node.last_colours, green_s)
        if backend == HARDWARE:
            # The twin shadows the board, so a board lost mid-run is
            # replaced by a twin that is already showing the same state.
            node.virtual.receive(line)
            return self._enqueue(node, line)
        self._send_to_twin(node, line)
        return True

    def send_all_red(self, junction_id: str, seconds: float = 1.0) -> bool:
        return self.send_colours(
            junction_id, {direction: "RED" for direction in DIRECTIONS}, green_s=seconds
        )


    def disconnect(self, node_id: str, reason: str = "manual") -> None:
        """Take a node off the air, as if its cable had been pulled.

        A board is closed; a twin stops receiving.  Either way the node
        stops being refreshed, so after the firmware's link timeout its
        lamps go to the fail-safe (all red) -- the same thing a real board does when
        the host goes quiet.  :meth:`reconnect` brings it back.
        """
        node = self.nodes.get(node_id)
        if node is None:
            return
        before = node.backend
        with self._lock:
            node.suspended = True
        self._close(node)
        with self._lock:
            node.backend = NONE
        self._set_offline(node, reason)
        if before != NONE:
            self._transition(node, before, NONE, reason)
        LOGGER.info("Node %s disconnected: %s", node_id, reason)

    def reconnect(self, node_id: str) -> bool:
        node = self.nodes.get(node_id)
        if node is None or self.mode == "off":
            return False
        with self._lock:
            node.suspended = False
            node.attempts = 0
            node.next_attempt_at = 0.0
            node.stop_event.clear()
        if node.backend == NONE and (self.mode == SIMULATED or not self.tries_hardware):
            if self.mode != "hardware":
                self._use_twin(node, "reconnected")
        if self._started:
            self._start_worker(node)
        return True

    def drain_transitions(self) -> list[Transition]:
        """Backend changes since the last call, oldest first."""
        items: list[Transition] = []
        while True:
            try:
                items.append(self._transitions.get_nowait())
            except queue.Empty:
                return items

    # -- status ----------------------------------------------------------

    def statuses(self) -> dict[str, NodeStatus]:
        self._refresh_twin_lamps()
        with self._lock:
            return {node_id: runtime.status for node_id, runtime in self.nodes.items()}

    def status_for_junction(self, junction_id: str) -> NodeStatus | None:
        node = self._node_for_junction(junction_id)
        if node is None:
            return None
        self._refresh_twin_lamps(node)
        with self._lock:
            return node.status

    def online_nodes(self) -> list[str]:
        """Nodes driven by a real, answering board."""
        with self._lock:
            return [
                node_id
                for node_id, runtime in self.nodes.items()
                if runtime.backend == HARDWARE and runtime.status.online
            ]

    def simulated_nodes(self) -> list[str]:
        with self._lock:
            return [
                node_id
                for node_id, runtime in self.nodes.items()
                if runtime.backend == SIMULATED
            ]

    def summary(self) -> dict[str, Any]:
        statuses = self.statuses()
        return {
            "mode": self.mode,
            "hardware_available": self.available,
            "enabled": self.mode != "off",
            "nodes": len(statuses),
            "online": len(self.online_nodes()),
            "simulated": len(self.simulated_nodes()),
            "nodes_detail": {
                node_id: status.to_dict() for node_id, status in statuses.items()
            },
            "latency": self.latency_summary(),
        }

    def latency_summary(self) -> dict[str, Any]:
        """Serial actuation latency on real boards (report Table 5.5).

        ``round_trip_ms``: from writing a command to its ACK.
        ``actuation_ms``: from the controller's decision to the ACK,
        including the time the command waited in the node's queue.  Empty
        when no board was connected: a software twin has no wire to time.
        """
        out: dict[str, Any] = {}
        all_rt: list[float] = []
        all_act: list[float] = []
        for node_id, runtime in self.nodes.items():
            rt, act = list(runtime.round_trip_ms), list(runtime.actuation_ms)
            if rt:
                out[node_id] = {"round_trip_ms": _stats(rt), "actuation_ms": _stats(act)}
                all_rt += rt
                all_act += act
        out["all"] = (
            {"round_trip_ms": _stats(all_rt), "actuation_ms": _stats(all_act)}
            if all_rt
            else {"note": "no acknowledged commands on a real board in this run"}
        )
        return out

    # -- internals: routing ----------------------------------------------

    def _node_for_junction(self, junction_id: str) -> NodeRuntime | None:
        for runtime in self.nodes.values():
            if runtime.config.junction_id == junction_id:
                return runtime
        return None

    def _enqueue(self, runtime: NodeRuntime, line: str, expects_ack: bool = True) -> bool:
        runtime.sequence += 1
        command = Command(
            junction_id=runtime.config.junction_id,
            text=line,
            sequence=runtime.sequence,
            created_at=time.monotonic(),
            expects_ack=expects_ack,
        )
        # Bound the queue: a wedged board must not grow memory without
        # limit.  Dropping the oldest is safe because each line carries the
        # complete junction state.
        while runtime.queue.qsize() > 8:
            try:
                runtime.queue.get_nowait()
            except queue.Empty:
                break
        runtime.queue.put_nowait(command)
        return True

    def _send_to_twin(self, runtime: NodeRuntime, line: str) -> None:
        reply = runtime.virtual.receive(line)
        acked = bool(reply and reply.startswith("ACK"))
        now = time.monotonic()
        with self._lock:
            runtime.last_sent_at = now
            self.commands_sent += 1
            if acked:
                self.acknowledgements += 1
            else:
                self.errors += 1
            runtime.status = replace(
                runtime.status,
                last_command=line,
                commands_sent=runtime.status.commands_sent + 1,
                acknowledgements=runtime.status.acknowledgements + (1 if acked else 0),
                errors=runtime.status.errors + (0 if acked else 1),
                last_ack=datetime.now(IST) if acked else runtime.status.last_ack,
                lamps=runtime.virtual.lamps,
                link_lost=runtime.virtual.link_lost,
            )

    def _refresh_twin_lamps(self, only: NodeRuntime | None = None) -> None:
        runtimes = [only] if only is not None else list(self.nodes.values())
        for runtime in runtimes:
            if runtime.backend == HARDWARE:
                continue
            if self.mode == "off":
                continue
            lost = runtime.virtual.tick()
            with self._lock:
                if runtime.backend == SIMULATED or runtime.suspended:
                    runtime.status = replace(
                        runtime.status, lamps=runtime.virtual.lamps, link_lost=lost
                    )

    def _format_all(
        self,
        junction_id: str,
        colours: dict[str, str],
        green_s: float,
    ) -> str:
        """Encode a whole-junction state as one protocol line.

        Format::

            SET,J6,ALL,NORTH,GREEN,EAST,RED,SOUTH,GREEN,WEST,RED,25

        Sending all four directions in one line means the board repaints
        every lamp from a single message, so it can never be left half
        updated by a dropped line.
        """
        parts = ["SET", junction_id, "ALL"]
        for direction in DIRECTIONS:
            parts += [direction, _clean_colour(colours.get(direction, "RED"))]
        parts.append(f"{max(0.0, float(green_s)):.0f}")
        return ",".join(parts)

    # -- internals: status -----------------------------------------------

    def _set_status(self, runtime: NodeRuntime, **changes: Any) -> None:
        with self._lock:
            changes.setdefault("firmware", runtime.firmware)
            changes.setdefault("backend", runtime.backend)
            changes.setdefault("channel", runtime.channel or runtime.config.port)
            runtime.status = replace(runtime.status, **changes)

    def _set_offline(self, runtime: NodeRuntime, detail: str) -> None:
        self._set_status(
            runtime,
            online=False,
            state="offline",
            detail=detail,
            backend=NONE,
            lamps=runtime.virtual.lamps if runtime.suspended else {},
        )

    def _mark_all(self, state: str, reason: str) -> None:
        for runtime in self.nodes.values():
            runtime.backend = NONE
            self._set_status(runtime, online=False, state=state, detail=reason)
        LOGGER.info("All signal nodes %s: %s", state, reason)

    def _use_twin(self, runtime: NodeRuntime, reason: str) -> None:
        """Make the software twin this junction's node, carrying the state."""
        before = runtime.backend
        with self._lock:
            runtime.backend = SIMULATED
            runtime.channel = "software twin"
            runtime.firmware = runtime.virtual.version
        self._set_status(
            runtime,
            online=False,
            state="simulated",
            detail=f"software twin ({reason})",
            backend=SIMULATED,
        )
        # The twin starts where the board (or the controller) left off.
        if runtime.last_colours:
            self._send_to_twin(
                runtime,
                self._format_all(
                    runtime.config.junction_id, runtime.last_colours, runtime.last_green_s
                ),
            )
        else:
            self._refresh_twin_lamps(runtime)
        if before != SIMULATED:
            self._transition(runtime, before, SIMULATED, reason)

    def _transition(self, runtime: NodeRuntime, before: str, after: str, detail: str) -> None:
        self._transitions.put(
            Transition(
                node_id=runtime.config.node_id,
                junction_id=runtime.config.junction_id,
                before=before,
                after=after,
                detail=detail,
            )
        )

    def _close(self, runtime: NodeRuntime) -> None:
        connection = runtime.connection
        runtime.connection = None
        if connection is None:
            return
        try:
            connection.close()
        except Exception:  # noqa: BLE001 - closing must never raise
            pass

    # -- worker ----------------------------------------------------------

    def _worker(self, runtime: NodeRuntime) -> None:
        """Own one node's channel until stopped."""
        config = runtime.config
        while not runtime.stop_event.is_set():
            now = time.monotonic()

            if runtime.suspended:
                # Off the air: nothing is sent, so the node's own lost-link
                # timer runs out and its lamps go to the fail-safe (all red).
                self._refresh_twin_lamps(runtime)
                runtime.stop_event.wait(0.5)
                continue

            if (
                self.tries_hardware
                and runtime.connection is None
                and now >= runtime.next_attempt_at
            ):
                self._try_board(runtime)
                if runtime.stop_event.is_set():
                    break

            if runtime.backend == HARDWARE and runtime.connection is not None:
                try:
                    item = runtime.queue.get(timeout=0.5)
                except queue.Empty:
                    if time.monotonic() - runtime.last_sent_at >= config.keepalive_s:
                        self._keepalive(runtime)
                    continue
                if item is None or runtime.stop_event.is_set():
                    break
                self._write(runtime, item)
                continue

            # On the twin (or offline): keep the twin's link alive the way
            # the host keeps a board's alive, and let its lamps update.
            if runtime.backend == SIMULATED:
                if (
                    runtime.last_colours
                    and time.monotonic() - runtime.last_sent_at >= config.keepalive_s
                ):
                    self._send_to_twin(
                        runtime,
                        self._format_all(
                            config.junction_id, runtime.last_colours, runtime.last_green_s
                        ),
                    )
                self._refresh_twin_lamps(runtime)
            self._drain_stale(runtime)
            runtime.stop_event.wait(0.5)

        self._close(runtime)

    def _drain_stale(self, runtime: NodeRuntime) -> None:
        """Discard board commands queued before the board went away."""
        while True:
            try:
                item = runtime.queue.get_nowait()
            except queue.Empty:
                return
            if item is None:
                runtime.stop_event.set()
                return

    def _try_board(self, runtime: NodeRuntime) -> None:
        config = runtime.config
        connected, detail = self._connect(runtime)
        now = time.monotonic()
        if connected:
            runtime.attempts = 0
            runtime.missed_acks = 0
            before = runtime.backend
            with self._lock:
                runtime.backend = HARDWARE
            self._drain_stale(runtime)
            self._set_status(
                runtime,
                online=True,
                state="online",
                detail=f"firmware {runtime.firmware}" if runtime.firmware else "connected",
                backend=HARDWARE,
                lamps={},
                link_lost=False,
            )
            LOGGER.info(
                "Node %s (%s) online on %s",
                config.node_id,
                config.junction_id,
                runtime.channel,
            )
            # Restore the current state at once so the LEDs match.
            if runtime.last_colours:
                self._enqueue(
                    runtime,
                    self._format_all(
                        config.junction_id, runtime.last_colours, runtime.last_green_s
                    ),
                )
            else:
                self._enqueue(runtime, f"SET,{config.junction_id},ALL_RED,1")
            self._transition(runtime, before, HARDWARE, f"on {runtime.channel}")
            return

        runtime.attempts += 1
        if self.mode == "auto":
            runtime.next_attempt_at = now + max(1.0, config.rescan_interval_s)
            if runtime.backend != SIMULATED:
                self._use_twin(runtime, f"no board: {detail}")
            else:
                self._set_status(runtime, detail=f"software twin (no board: {detail})")
            return

        # hardware-only mode: report offline and back off.
        delay = min(config.reconnect_delay_s * (1.5 ** max(0, runtime.attempts - 1)), 60.0)
        if runtime.attempts >= config.max_reconnect_attempts:
            delay = max(delay, 30.0)
            detail = f"{detail} (attempt {runtime.attempts}; retrying every {delay:.0f} s)"
        runtime.next_attempt_at = now + delay
        before = runtime.backend
        with self._lock:
            runtime.backend = NONE
        self._set_offline(runtime, detail)
        if before != NONE:
            self._transition(runtime, before, NONE, detail)
        if self.warn_on_offline and runtime.attempts == 1:
            LOGGER.warning("Node %s offline: %s", config.node_id, detail)

    # -- connecting ------------------------------------------------------

    def _connect(self, runtime: NodeRuntime) -> tuple[bool, str]:
        """Open the node's channel and confirm the right board is on it."""
        config = runtime.config
        if not config.port:
            return False, "no port configured"

        if config.auto_port:
            found = self._discover(runtime)
            if found is None:
                return False, f"no USB board identified itself as {config.junction_id}"
            connection, port, firmware = found
            runtime.connection = connection
            runtime.channel = port
            runtime.firmware = firmware
            return True, ""

        connection, error = self._open_channel(config, config.port)
        if connection is None:
            return False, f"{config.port}: {error}"

        identity, firmware = self._identify(connection, config)
        if identity != config.junction_id:
            try:
                connection.close()
            except Exception:  # noqa: BLE001
                pass
            if identity is None:
                return False, f"{config.port} opened but no AEMTIS board answered"
            return False, (
                f"{config.port} answers as {identity}, not {config.junction_id} "
                f"(cables crossed?)"
            )

        runtime.connection = connection
        runtime.channel = config.port
        runtime.firmware = firmware or "unknown"
        return True, ""

    def _open_channel(self, config: NodeConfig, port: str) -> tuple[Any, str]:
        try:
            connection = serial.serial_for_url(
                port,
                baudrate=config.baud_rate,
                timeout=min(config.ack_timeout_s, 0.5),
                write_timeout=config.ack_timeout_s,
            )
        except Exception as error:  # noqa: BLE001 - any open failure is normal
            return None, _short_error(error)
        # A UNO resets when its port opens; give the bootloader time.  A
        # network channel has no such reset.
        settle = 0.2 if "://" in port else config.open_settle_s
        time.sleep(max(0.0, settle))
        return connection, ""

    def _identify(self, connection: Any, config: NodeConfig) -> tuple[str | None, str | None]:
        """Which junction's firmware is on this channel, and its version.

        Reads the ``READY`` banner if the board printed one, then confirms
        with ``PING``.  A board for another junction answers
        ``ERR,<its id>,WRONG_NODE``, which identifies it just as well.
        """
        identity: str | None = None
        firmware: str | None = None

        for text in _read_lines(connection, 1.0):
            parts = [part.strip() for part in text.split(",")]
            if parts[0].upper() == "READY" and len(parts) >= 2:
                identity = parts[1]
                firmware = parts[2] if len(parts) >= 3 else None

        try:
            connection.reset_input_buffer()
            connection.write(f"PING,{config.junction_id}\n".encode("ascii"))
            connection.flush()
        except Exception:  # noqa: BLE001
            return identity, firmware

        deadline = time.monotonic() + max(config.ack_timeout_s, 1.0)
        while time.monotonic() < deadline:
            for text in _read_lines(connection, 0.3):
                parts = [part.strip() for part in text.split(",")]
                if len(parts) < 2:
                    continue
                kind = parts[0].upper()
                if kind == "ACK":
                    return parts[1], firmware
                if kind == "ERR":
                    return parts[1], firmware
                if kind == "READY":
                    identity = parts[1]
                    firmware = parts[2] if len(parts) >= 3 else firmware
        return identity, firmware

    def _discover(self, runtime: NodeRuntime) -> tuple[Any, str, str] | None:
        """Find this junction's board among the machine's USB serial ports."""
        config = runtime.config
        with self._discovery_lock:
            with self._lock:
                claimed = {
                    other.channel
                    for other in self.nodes.values()
                    if other.connection is not None and other is not runtime
                }
                reserved = {
                    other.config.port
                    for other in self.nodes.values()
                    if not other.config.auto_port
                }
            for port in usb_serial_ports(tuple(getattr(self.registry, "exclude_ports", ()) or ())):
                if port in claimed or port in reserved:
                    continue
                owner = self._port_owner.get(port)
                if owner is not None and owner != config.junction_id:
                    continue
                connection, _ = self._open_channel(config, port)
                if connection is None:
                    continue
                identity, firmware = self._identify(connection, config)
                if identity == config.junction_id:
                    self._port_owner[port] = identity
                    return connection, port, firmware or "unknown"
                if identity is not None:
                    self._port_owner[port] = identity
                try:
                    connection.close()
                except Exception:  # noqa: BLE001
                    pass
        return None

    # -- writing ---------------------------------------------------------

    def _keepalive(self, runtime: NodeRuntime) -> None:
        """Refresh the board before its 15 s lost-link timer runs out.

        Re-sending the full state, rather than a bare PING, also repairs a
        board that reset itself (brown-out, USB glitch) and came back all red.
        """
        config = runtime.config
        if runtime.last_colours:
            line = self._format_all(
                config.junction_id, runtime.last_colours, runtime.last_green_s
            )
        else:
            line = f"PING,{config.junction_id}"
        runtime.virtual.receive(line)
        runtime.sequence += 1
        self._write(
            runtime,
            Command(config.junction_id, line, runtime.sequence, time.monotonic()),
        )

    def _write(self, runtime: NodeRuntime, command: Command) -> None:
        connection = runtime.connection
        if connection is None:
            return

        payload = (command.text + "\n").encode("ascii", errors="ignore")
        reply: bool | None = None

        written_at = time.monotonic()
        for _attempt in range(runtime.config.max_retries + 1):
            written_at = time.monotonic()
            try:
                connection.write(payload)
                connection.flush()
            except Exception as error:  # noqa: BLE001 - port vanished
                self.errors += 1
                self._board_lost(runtime, f"write failed: {_short_error(error)}")
                return
            runtime.last_sent_at = time.monotonic()
            if not command.expects_ack:
                reply = True
                break
            reply = self._await_ack(runtime, command)
            if reply is not None:
                break  # ACK, or an explicit ERR that a retry would repeat

        self.commands_sent += 1
        acked = reply is True
        if acked:
            self.acknowledgements += 1
            runtime.missed_acks = 0
            if command.expects_ack:
                now = time.monotonic()
                runtime.round_trip_ms.append((now - written_at) * 1000.0)
                runtime.actuation_ms.append((now - command.created_at) * 1000.0)
        else:
            self.errors += 1
            if reply is None:
                runtime.missed_acks += 1

        lamps = _lamps_from_line(command.text) if acked else None
        with self._lock:
            changes: dict[str, Any] = {
                "last_command": command.text,
                "commands_sent": runtime.status.commands_sent + 1,
            }
            if acked:
                changes.update(
                    acknowledgements=runtime.status.acknowledgements + 1,
                    last_ack=datetime.now(IST),
                    state="online",
                    online=True,
                    link_lost=False,
                )
                if lamps is not None:
                    changes["lamps"] = lamps
            else:
                changes.update(
                    errors=runtime.status.errors + 1,
                    state="degraded" if reply is None else "online",
                    detail=(
                        "acknowledgement missing"
                        if reply is None
                        else f"board rejected {command.text.split(',')[0]}"
                    ),
                )
            runtime.status = replace(runtime.status, **changes)

        if runtime.missed_acks >= max(1, runtime.config.max_missed_acks):
            self._board_lost(
                runtime, f"{runtime.missed_acks} commands unacknowledged"
            )

    def _await_ack(self, runtime: NodeRuntime, command: Command) -> bool | None:
        """True on ACK, False on an explicit ERR, None on timeout."""
        connection = runtime.connection
        if connection is None:
            return None

        deadline = time.monotonic() + runtime.config.ack_timeout_s
        junction = command.junction_id

        while time.monotonic() < deadline:
            try:
                raw = connection.readline()
            except Exception:  # noqa: BLE001
                return None
            if not raw:
                continue
            text = raw.decode("ascii", errors="ignore").strip()
            parts = [part.strip() for part in text.split(",")]
            if len(parts) < 2:
                continue
            kind = parts[0].upper()
            if parts[1] != junction:
                # A reply for another junction on this channel means the
                # boards or the configuration are crossed.  Never accept it
                # as an acknowledgement.
                LOGGER.debug(
                    "Node %s answered for %s, not %s",
                    runtime.config.node_id,
                    parts[1],
                    junction,
                )
                continue
            if kind == "ACK":
                return True
            if kind == "ERR":
                LOGGER.debug(
                    "Node %s rejected %r: %s",
                    runtime.config.node_id,
                    command.text,
                    parts[2] if len(parts) > 2 else "unspecified",
                )
                return False
            if kind == "READY":
                # The board rebooted: it is all-red now.  Resend the state.
                continue
        return None

    def _board_lost(self, runtime: NodeRuntime, detail: str) -> None:
        """The board went away mid-run: fall back without losing state."""
        self._close(runtime)
        runtime.missed_acks = 0
        runtime.next_attempt_at = time.monotonic() + max(
            1.0,
            runtime.config.rescan_interval_s
            if self.mode == "auto"
            else runtime.config.reconnect_delay_s,
        )
        LOGGER.info("Node %s lost: %s", runtime.config.node_id, detail)
        if self.mode == "auto":
            self._use_twin(runtime, f"board lost: {detail}")
            return
        before = runtime.backend
        with self._lock:
            runtime.backend = NONE
        self._set_offline(runtime, detail)
        if before != NONE:
            self._transition(runtime, before, NONE, detail)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _clean_colour(value: Any) -> str:
    colour = str(value or "RED").upper()
    if colour == "AMBER":
        colour = "YELLOW"
    return colour if colour in COLOURS else "RED"


def _lamps_from_line(line: str) -> dict[str, str] | None:
    fields = line.split(",")
    if len(fields) >= 12 and fields[0] == "SET" and fields[2] == "ALL":
        body = fields[3:-1]
        return {body[i]: body[i + 1] for i in range(0, len(body) - 1, 2)}
    if len(fields) >= 3 and fields[0] == "SET" and fields[2] == "ALL_RED":
        return {direction: "RED" for direction in DIRECTIONS}
    return None


def _stats(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)

    def pick(q: float) -> float:
        return ordered[min(len(ordered) - 1, int(q * (len(ordered) - 1) + 0.5))]

    return {
        "count": len(ordered),
        "mean": round(sum(ordered) / len(ordered), 2),
        "min": round(ordered[0], 2),
        "p50": round(pick(0.5), 2),
        "p95": round(pick(0.95), 2),
        "max": round(ordered[-1], 2),
    }


def _read_lines(connection: Any, seconds: float) -> list[str]:
    lines: list[str] = []
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            raw = connection.readline()
        except Exception:  # noqa: BLE001
            break
        if not raw:
            if lines:
                break
            continue
        text = raw.decode("ascii", errors="ignore").strip()
        if text:
            lines.append(text)
    return lines


def _short_error(error: BaseException) -> str:
    """A one-line reason an operator can act on, without the OS noise."""
    text = str(error).strip()
    lowered = text.lower()
    if "filenotfound" in lowered or "cannot find the file" in lowered or "no such file" in lowered:
        return "port not present"
    if "permission" in lowered or "access is denied" in lowered:
        return "port busy (close the Arduino IDE serial monitor or other program using it)"
    if "10061" in lowered or "refused" in lowered:
        return "connection refused"
    if "10053" in lowered or "10054" in lowered or "reset by peer" in lowered or "aborted" in lowered:
        return "connection closed by the other end"
    if "timed out" in lowered or "timeout" in lowered:
        return "timed out"
    lines = text.splitlines()
    if lines:
        return lines[0][:120]
    return type(error).__name__


def available_ports() -> list[dict[str, str]]:
    """List serial ports, or an empty list when the platform has none."""
    if not PYSERIAL_AVAILABLE or list_ports is None:
        return []
    ports = []
    try:
        for port in list_ports.comports():
            ports.append(
                {
                    "device": port.device,
                    "description": port.description or "",
                    "hwid": port.hwid or "",
                    "usb": "yes" if getattr(port, "vid", None) is not None else "no",
                }
            )
    except Exception:  # noqa: BLE001 - enumerating ports can fail on some OSes
        return []
    return ports


def usb_serial_ports(exclude: tuple[str, ...] = ()) -> list[str]:
    """USB serial ports only: what an Arduino UNO enumerates as.

    Bluetooth and motherboard COM ports are skipped -- opening a Bluetooth
    serial port can block for many seconds, and neither can be a UNO.
    Ports matching ``exclude`` are skipped too: opening a port toggles its
    control lines, which resets an ESP32 on a programmer base.  An entry is
    either a port name (``COM16``) or USB id parts (``VID:PID=0403:6001
    SER=6``); id parts must each match a whole part of the port's id, so
    ``SER=6`` does not also exclude ``SER=6A1B``.  Prefer the USB id: it
    follows the device to whichever socket and COM number it gets.
    """
    out = []
    for port in available_ports():
        if port.get("usb") != "yes":
            continue
        name = str(port.get("device", ""))
        parts = set(str(port.get("hwid", "")).upper().split())
        if any(_excluded(item, name, parts) for item in exclude):
            continue
        out.append(name)
    return out


def _excluded(item: str, name: str, id_parts: set[str]) -> bool:
    wanted = item.upper().split()
    if len(wanted) == 1 and wanted[0] == name.upper():
        return True
    return bool(wanted) and "=" in item and all(part in id_parts for part in wanted)


class NullGateway:
    """A gateway that does nothing: signal-node output switched off.

    It satisfies the same interface as :class:`SerialGateway` so the
    application can be constructed without checking which one it has.
    """

    mode = "off"

    def __init__(self, registry: SerialRegistry | None = None):
        self.registry = registry
        self.nodes: dict[str, NodeRuntime] = {}
        self.commands_sent = 0
        self.acknowledgements = 0
        self.errors = 0
        self.warn_on_offline = False

    @property
    def available(self) -> bool:
        return False

    @property
    def tries_hardware(self) -> bool:
        return False

    def start(self) -> None:
        return None

    def stop(self) -> None:
        return None

    def send_colours(
        self, junction_id: str, colours: dict[str, str], *, green_s: float = 0.0
    ) -> bool:
        return False

    def send_all_red(self, junction_id: str, seconds: float = 1.0) -> bool:
        return False


    def disconnect(self, node_id: str, reason: str = "manual") -> None:
        return None

    def reconnect(self, node_id: str) -> bool:
        return False

    def drain_transitions(self) -> list[Transition]:
        return []

    def statuses(self) -> dict[str, NodeStatus]:
        if self.registry is None:
            return {}
        return {
            node.node_id: NodeStatus(
                node_id=node.node_id,
                junction_id=node.junction_id,
                port=node.port,
                online=False,
                state="disabled",
                detail="signal-node output switched off",
            )
            for node in self.registry
        }

    def status_for_junction(self, junction_id: str) -> NodeStatus | None:
        for node in self.registry or ():
            if node.junction_id == junction_id:
                return self.statuses().get(node.node_id)
        return None

    def online_nodes(self) -> list[str]:
        return []

    def simulated_nodes(self) -> list[str]:
        return []

    def summary(self) -> dict[str, Any]:
        statuses = self.statuses()
        return {
            "mode": "off",
            "hardware_available": False,
            "enabled": False,
            "nodes": len(statuses),
            "online": 0,
            "simulated": 0,
            "nodes_detail": {
                node_id: status.to_dict() for node_id, status in statuses.items()
            },
        }
