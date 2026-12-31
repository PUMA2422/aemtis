"""In-memory state shared between the simulator loop and the GUI.

The store is the single place both halves of the application read.  The
control loop writes; the GUI only reads.  Keeping that rule means the GUI
can never change a decision by accident, and the loop can never block on a
slow repaint.

Everything in here is a snapshot.  Callers that need consistency across
several junctions ask for :meth:`StateStore.snapshot`, which returns an
immutable view taken under a lock.
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any, Iterable

from controller.settings import DEFAULT_MODE
from controller.observation import (
    IST,
    JunctionObservation,
    Source,
)


@dataclass(frozen=True)
class DecisionRecord:
    """One decision, as it appeared to the agent that made it."""

    junction_id: str
    timestamp: datetime
    movement: str
    green_s: float
    phase_name: str
    score: float
    competing_scores: dict[str, float]
    reason: str
    factors: tuple[str, ...]
    source: Source
    emergency: bool = False
    incident: str | None = None
    coordination_note: str | None = None
    #: Which neighbour, if any, influenced this decision.
    influenced_by: str | None = None
    sim_time: float = 0.0
    run_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "junction_id": self.junction_id,
            "timestamp": self.timestamp.isoformat(),
            "sim_time": round(self.sim_time, 2),
            "movement": self.movement,
            "green_s": round(self.green_s, 1),
            "phase": self.phase_name,
            "score": round(self.score, 2),
            "competing_scores": {
                name: round(value, 2)
                for name, value in self.competing_scores.items()
            },
            "reason": self.reason,
            "factors": list(self.factors),
            "source": self.source.value,
            "emergency": self.emergency,
            "incident": self.incident,
            "coordination_note": self.coordination_note,
            "influenced_by": self.influenced_by,
            "run_id": self.run_id,
        }


@dataclass(frozen=True)
class NodeStatus:
    """Physical node state, separate from the simulation state on purpose.

    ``online`` describes the board, not the junction.  A junction is fully
    controlled in the simulation whether or not its LEDs are lit, and the GUI shows
    both facts separately.
    """

    node_id: str
    junction_id: str
    port: str
    online: bool = False
    state: str = "unknown"  # unknown | online | offline | degraded | error
    firmware: str | None = None
    last_ack: datetime | None = None
    last_command: str | None = None
    commands_sent: int = 0
    acknowledgements: int = 0
    errors: int = 0
    detail: str = ""
    #: Who is drawing this junction's lamps right now: ``hardware`` (the
    #: Arduino), ``simulated`` (its software twin), or ``none``.
    backend: str = "none"
    #: The lamps the node is showing, per direction, as last acknowledged.
    lamps: dict[str, str] = field(default_factory=dict)
    #: True while the node is in its lost-link fail-safe (all red, or
    #: flashing amber if the sketch is built that way).
    link_lost: bool = False
    #: The channel actually in use, e.g. ``COM3`` or ``socket://...``.
    channel: str = ""



    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "junction_id": self.junction_id,
            "port": self.port,
            "online": self.online,
            "state": self.state,
            "firmware": self.firmware,
            "last_ack": self.last_ack.isoformat() if self.last_ack else None,
            "last_command": self.last_command,
            "commands_sent": self.commands_sent,
            "acknowledgements": self.acknowledgements,
            "errors": self.errors,
            "detail": self.detail,
            "backend": self.backend,
            "lamps": dict(self.lamps),
            "link_lost": self.link_lost,
            "channel": self.channel,
        }


@dataclass(frozen=True)
class CameraStatus:
    """Camera pipeline state.  ``available`` is false whenever anything is
    missing -- no hardware, no OpenCV, no model -- and the application
    keeps running either way."""

    available: bool = False
    assigned_junction: str | None = None
    stream_url: str = ""
    frames: int = 0
    last_frame_at: datetime | None = None
    last_detections: dict[str, int] = field(default_factory=dict)
    confidence: float | None = None
    #: Congestion measures from the last frame (vision.metrics).
    metrics: dict[str, Any] = field(default_factory=dict)
    detail: str = "camera not started"

    @property
    def stale(self) -> bool:
        if self.last_frame_at is None:
            return True
        return (datetime.now(IST) - self.last_frame_at).total_seconds() > 5.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "assigned_junction": self.assigned_junction,
            "stream_url": self.stream_url,
            "frames": self.frames,
            "last_frame_at": (
                self.last_frame_at.isoformat() if self.last_frame_at else None
            ),
            "stale": self.stale,
            "last_detections": dict(self.last_detections),
            "confidence": self.confidence,
            "metrics": dict(self.metrics),
            "detail": self.detail,
        }


@dataclass(frozen=True)
class JunctionState:
    """The GUI's whole view of one junction."""

    junction_id: str
    display_name: str
    observation: JunctionObservation | None = None
    decision: DecisionRecord | None = None
    #: Signal colours as reported by the simulator, per direction.
    signal_colours: dict[str, str] = field(default_factory=dict)
    signal_state: str = ""
    phase_name: str = ""
    remaining_s: float = 0.0
    #: Green time left on the active movement, for the countdown.
    green_remaining_s: float = 0.0
    node: NodeStatus | None = None
    camera_assigned: bool = False
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "junction_id": self.junction_id,
            "display_name": self.display_name,
            "signal_colours": dict(self.signal_colours),
            "signal_state": self.signal_state,
            "phase_name": self.phase_name,
            "remaining_s": round(self.remaining_s, 1),
            "green_remaining_s": round(self.green_remaining_s, 1),
            "decision": self.decision.to_dict() if self.decision else None,
            "observation": (
                self.observation.to_dict() if self.observation else None
            ),
            "node": self.node.to_dict() if self.node else None,
            "camera_assigned": self.camera_assigned,
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class SystemSnapshot:
    """Everything the GUI needs for one repaint."""

    run_id: str
    sim_time: float
    wall_time: datetime
    mode: str
    running: bool
    junctions: dict[str, JunctionState]
    camera: CameraStatus
    events: tuple[dict[str, Any], ...]
    metrics: dict[str, Any] = field(default_factory=dict)
    status_line: str = ""
    simulator_status: str = "stopped"
    #: The weather service's description: reading, effect, origin.
    weather: dict[str, Any] = field(default_factory=dict)
    #: Anomalies in progress, as dictionaries.
    anomalies: tuple[dict[str, Any], ...] = ()
    #: The live-traffic state (providers, probes, headline), when live.
    live_traffic: dict[str, Any] = field(default_factory=dict)
    #: Corridor indicators: each junction's cycle mode, spillback, and the
    #: concept-change indicator.
    corridor: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "sim_time": round(self.sim_time, 2),
            "wall_time": self.wall_time.isoformat(),
            "mode": self.mode,
            "running": self.running,
            "junctions": {
                key: value.to_dict()
                for key, value in self.junctions.items()
            },
            "camera": self.camera.to_dict(),
            "events": list(self.events),
            "metrics": dict(self.metrics),
            "status_line": self.status_line,
            "simulator_status": self.simulator_status,
            "weather": dict(self.weather),
            "anomalies": list(self.anomalies),
            "live_traffic": dict(self.live_traffic),
        }


class StateStore:
    """Thread-safe holder for the current system state."""

    def __init__(self, event_limit: int = 400):
        self._lock = threading.RLock()
        self._run_id = ""
        self._sim_time = 0.0
        self._wall_time = datetime.now(IST)
        self._mode = DEFAULT_MODE
        self._running = False
        self._junctions: dict[str, JunctionState] = {}
        self._camera = CameraStatus()
        self._events: deque[dict[str, Any]] = deque(maxlen=event_limit)
        self._metrics: dict[str, Any] = {}
        self._status_line = "not started"
        self._simulator_status = "stopped"
        self._weather: dict[str, Any] = {}
        self._anomalies: tuple[dict[str, Any], ...] = ()
        self._live_traffic: dict[str, Any] = {}
        self._corridor: dict[str, Any] = {}

    # -- lifecycle -------------------------------------------------------

    def begin_run(
        self,
        run_id: str,
        junction_names: dict[str, str],
        mode: str,
    ) -> None:
        with self._lock:
            self._run_id = run_id
            self._mode = mode
            self._running = False
            self._sim_time = 0.0
            self._wall_time = datetime.now(IST)
            self._junctions = {
                junction_id: JunctionState(
                    junction_id=junction_id,
                    display_name=name,
                )
                for junction_id, name in junction_names.items()
            }
            self._events.clear()
            self._metrics.clear()
            self._anomalies = ()
            self._live_traffic = {}
            self._status_line = "ready"


    # -- writes ----------------------------------------------------------

    def set_time(self, sim_time: float) -> None:
        with self._lock:
            self._sim_time = float(sim_time)
            self._wall_time = datetime.now(IST)

    def set_running(self, running: bool) -> None:
        with self._lock:
            self._running = bool(running)

    def set_mode(self, mode: str) -> None:
        with self._lock:
            self._mode = mode

    def set_simulator_status(self, status: str) -> None:
        with self._lock:
            self._simulator_status = status

    def set_status_line(self, text: str) -> None:
        with self._lock:
            self._status_line = text

    def set_weather(self, weather: dict[str, Any]) -> None:
        with self._lock:
            self._weather = dict(weather)

    def set_live_traffic(self, live: dict[str, Any]) -> None:
        with self._lock:
            self._live_traffic = dict(live)

    def set_corridor(self, corridor: dict[str, Any]) -> None:
        with self._lock:
            self._corridor = dict(corridor)

    def set_anomalies(self, anomalies: tuple[dict[str, Any], ...]) -> None:
        with self._lock:
            self._anomalies = tuple(anomalies)

    def set_metrics(self, metrics: dict[str, Any]) -> None:
        with self._lock:
            self._metrics = dict(metrics)

    def set_observation(
        self, junction_id: str, observation: JunctionObservation
    ) -> None:
        with self._lock:
            state = self._junctions.get(junction_id)
            if state is None:
                return
            self._junctions[junction_id] = replace(
                state, observation=observation
            )

    def set_signal(
        self,
        junction_id: str,
        colours: dict[str, str],
        state_string: str,
        phase_name: str,
        remaining_s: float,
        green_remaining_s: float,
    ) -> None:
        with self._lock:
            state = self._junctions.get(junction_id)
            if state is None:
                return
            self._junctions[junction_id] = replace(
                state,
                signal_colours=dict(colours),
                signal_state=state_string,
                phase_name=phase_name,
                remaining_s=remaining_s,
                green_remaining_s=green_remaining_s,
            )

    def set_decision(self, decision: DecisionRecord) -> None:
        with self._lock:
            state = self._junctions.get(decision.junction_id)
            if state is None:
                return
            self._junctions[decision.junction_id] = replace(
                state, decision=decision
            )

    def set_node(self, node: NodeStatus) -> None:
        with self._lock:
            state = self._junctions.get(node.junction_id)
            if state is None:
                return
            self._junctions[node.junction_id] = replace(state, node=node)

    def set_camera(self, camera: CameraStatus) -> None:
        with self._lock:
            self._camera = camera
            for junction_id, state in list(self._junctions.items()):
                self._junctions[junction_id] = replace(
                    state,
                    camera_assigned=(camera.assigned_junction == junction_id),
                )

    def add_event(
        self,
        message: str,
        level: str = "info",
        junction_id: str | None = None,
        **extra: Any,
    ) -> None:
        """Append one event to the log the GUI shows.

        Events are the operator's audit trail: every phase change, every
        explanation, every node going offline appears here.
        """
        entry = {
            "time": datetime.now(IST).isoformat(),
            "sim_time": round(self._sim_time, 1),
            "level": level,
            "junction_id": junction_id,
            "message": message,
        }
        entry.update(extra)
        with self._lock:
            self._events.append(entry)

    # -- reads -----------------------------------------------------------

    def snapshot(self) -> SystemSnapshot:
        with self._lock:
            return SystemSnapshot(
                run_id=self._run_id,
                sim_time=self._sim_time,
                wall_time=self._wall_time,
                mode=self._mode,
                running=self._running,
                junctions=dict(self._junctions),
                camera=self._camera,
                events=tuple(self._events),
                metrics=dict(self._metrics),
                status_line=self._status_line,
                simulator_status=self._simulator_status,
                weather=dict(self._weather),
                anomalies=self._anomalies,
                live_traffic=dict(self._live_traffic),
                corridor=dict(self._corridor),
            )

    def junction(self, junction_id: str) -> JunctionState | None:
        with self._lock:
            return self._junctions.get(junction_id)


    def decisions(self) -> Iterable[DecisionRecord]:
        with self._lock:
            return [
                state.decision
                for state in self._junctions.values()
                if state.decision is not None
            ]
