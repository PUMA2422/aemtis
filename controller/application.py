"""The application: wires every layer together and owns the control loop.

This is the module that turns a set of verified parts into a running system.
Its job, once per simulated second:

1. advance the traffic engine one control period;
2. read every junction's approach state from the simulator;
3. normalise that into observations, blending camera counts where a camera
   is assigned;
4. schedule any scenario events that fall due (emergency vehicles, camera
   reassignment, node disconnects, blockages), start any random anomalies,
   and apply the latest live weather to the simulated vehicles;
5. let each agent decide and run the decision through the safety manager;
6. apply the resulting signal state to the simulation and send the LED colours to
   the serial gateway;
7. write the snapshot to the state store for the GUI, and the decision to
   the run log.

Everything that can be missing is missing *quietly*.  No network file, no camera,
no Arduino, no PyYAML, no pyserial: each degrades to a documented state and
the loop keeps running.  That is a hard requirement of this project, because
the hardware has not been connected yet.

Threading
---------
The loop runs on its own thread.  The GUI reads :class:`StateStore`
snapshots and writes commands into a small queue, which this thread drains
at the top of each cycle.  Nothing the GUI does can block the loop, and
nothing the loop does can block a repaint.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from controller.coordination import CoordinationConfig, Coordinator
from controller.decision_policy import PolicyConfig
from controller.explainability import explain_decision
from controller.corridor_monitor import ConceptChangeMonitor, SpillbackMonitor
from controller.cycle_policy import CycleConfig
from controller.junction_agent import JunctionAgent
from controller.movements import JunctionModel, load_junction_models
from controller.observation import (
    IST,
    EmergencyVehicle,
    Incident,
    IncidentType,
    JunctionObservation,
    ObservationNormaliser,
    Source,
    new_run_id,
)
from controller.safety_manager import PhaseState
from controller.serial_gateway import NullGateway, SerialGateway
from controller.settings import CONTROL_MODES, DEFAULT_MODE, Scenario, Settings, normalise_serial_mode
from controller.state_store import DecisionRecord, StateStore
from controller.telemetry import RunLogger
from simulation.anomalies import Anomaly, AnomalyGenerator, poisson_arrivals
from simulation.simulator import SimulatorUnavailable, TrafficSimulator
from simulation.traffic import (
    ALL_VEHICLE_TYPES,
    VEHICLE_TYPES,
    TrafficGenerator,
)
from simulation.weather import WeatherService

LOGGER = logging.getLogger(__name__)

#: The three control modes the application supports.
MODES = CONTROL_MODES

#: How long a priority vehicle stays "reported" to a junction after it was
#: last seen in the network.  Long enough to cover a queue, short enough
#: that a departed ambulance does not hold green forever.
EMERGENCY_HOLD_S = 25.0

#: A priority vehicle the simulator is tracking lane by lane only needs to
#: survive a missed read; once it leaves an approach it no longer needs green.
TRACKED_EMERGENCY_HOLD_S = 3.0
#: Corridor green wave: a junction an emergency vehicle will reach within
#: this many seconds is asked to give its arrival approach green now, so
#: minimum green, yellow and all-red are done before it arrives.
GREEN_WAVE_HORIZON_S = 45.0
#: Speed assumed for the arrival estimate when the vehicle is slower.
GREEN_WAVE_MIN_SPEED = 8.0


INCIDENT_FOR_ANOMALY = {
    "accident": "accident",
    "breakdown": "blockage",
    "roadwork": "roadwork",
}


@dataclass
class Command:
    """Something the GUI asked the loop to do."""

    kind: str
    payload: dict[str, Any] = field(default_factory=dict)
    at: datetime = field(default_factory=lambda: datetime.now(IST))


@dataclass
class RunOptions:
    """How a run should behave, chosen by the caller or the GUI."""

    scenario_id: str = "S1"
    mode: str = DEFAULT_MODE
    duration_s: float | None = None
    seed: int | None = None
    headless: bool = True
    #: Hardware and camera default to off: the system is specified to run on
    #: simulation alone, and a caller that forgets to pass these must not
    #: end up opening serial ports or a video stream as a side effect.
    use_hardware: bool = False
    use_camera: bool = False
    #: Wall-clock seconds to wait between steps.  Zero runs flat out.
    pacing_s: float = 0.0
    #: Signal-node mode for this run (auto, hardware, simulated, off).
    #: None uses config/serial.yaml.  With ``use_hardware`` false, any mode
    #: that would open a port becomes ``simulated``.
    serial_mode: str | None = None
    #: Weather for this run: ``live``, ``off`` or a profile name.  None uses
    #: the scenario's choice, then config/application.yaml.
    weather: str | None = None
    #: Force random anomalies on or off.  None uses the scenario, then the
    #: application config.
    anomalies: bool | None = None
    #: ``live`` or ``scenario``.  None uses the scenario's ``traffic`` field.
    traffic: str | None = None


class Application:
    """Owns the simulation, the agents, the hardware and the run log."""

    def __init__(
        self,
        settings: Settings,
        store: StateStore,
        *,
        options: RunOptions | None = None,
    ):
        self.settings = settings
        self.store = store
        self.options = options or RunOptions()

        # -- configuration -------------------------------------------------
        self.mode = self._normalise_mode(self.options.mode)
        self.scenario: Scenario | None = None
        self.policy_configs: dict[str, PolicyConfig] = {}
        self.models: dict[str, JunctionModel] = {}
        self.agents: dict[str, JunctionAgent] = {}
        self.coordinator = Coordinator(self._coordination_config())

        self.normaliser = ObservationNormaliser()
        self.adapter = TrafficSimulator(settings)

        # -- optional subsystems, all constructed so they cannot fail ------
        self.gateway = self._build_gateway()
        from controller.camera_bridge import CameraBridge

        #: Camera readings -> decisions and simulated vehicles (control thread).
        self.camera_bridge = CameraBridge(self.settings.vision)
        #: The local camera web page (vision.view), while a camera run is on.
        self.camera_view = None
        self.pipeline = self._build_camera_pipeline()

        # -- run bookkeeping ----------------------------------------------
        self.run_id = ""
        self.logger: RunLogger | None = None
        self.demand = None
        #: The random seed this run's traffic was drawn with.
        self.run_seed: int | None = None

        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._commands: "queue.Queue[Command]" = queue.Queue()
        self._lock = threading.RLock()

        #: Counted here, not on the agents: an agent evaluates the policy
        #: every step but only *acts* when something changes, and the run
        #: log records acts.  Reporting evaluations as decisions would make
        #: the count depend on the step length.
        self._decisions_logged = 0
        self._actuations = 0
        #: Per junction, the stage last *served* green.  A phase change is a
        #: green for a stage this junction was not already serving, so
        #: re-actuating the same stage -- which happens on every extension --
        #: does not count.
        self._last_green_stage: dict[str, str] = {}

        self._incidents: dict[str, Incident] = {}
        #: Simulated second at which each junction's incident clears.  Kept
        #: in simulated time: a wall-clock expiry would never fire in a run
        #: that goes faster than real time.
        self._incident_until: dict[str, float] = {}
        self._emergencies: dict[str, tuple[EmergencyVehicle, float]] = {}
        self._tracked_emergencies: dict[tuple[str, str], tuple[EmergencyVehicle, float]] = {}
        #: Lane ID -> (junction, approach), for locating vehicles.
        self._lane_owner: dict[str, tuple[str, str]] = {
            lane: (junction.id, direction)
            for junction in settings.junctions
            for direction in junction.directions()
            for lane in junction.lanes_for(direction)
        }

        self.weather: WeatherService | None = None
        self._weather_version = 0
        self._weather_applied: list[dict[str, Any]] = []

        self.anomaly_generator: AnomalyGenerator | None = None
        #: Used for operator-injected anomalies when random ones are off.
        self._manual_generator: AnomalyGenerator | None = None
        self._anomalies: list[Anomaly] = []
        self._anomaly_counts: dict[str, int] = {}
        self._generator: TrafficGenerator | None = None
        self._surge_serial = 0
        import random as _random

        self._surge_rng = _random.Random(7)
        #: Live traffic for this run, when the run uses it.
        self.live = None
        #: lane -> metres along it where an incident's obstruction sits.
        self._block_positions: dict[str, float] = {}
        self._fired_events: set[int] = set()
        self._blocked_lanes: dict[str, str] = {}
        # Set by _build_camera_pipeline above; resetting it here used to
        # leave the controller not knowing which junction the camera serves.
        self._camera_junction: str | None = (
            self.pipeline.assignment.junction_id if self.pipeline is not None else None
        )

        self._junction_names = {
            junction.id: junction.display_name for junction in settings.junctions
        }

    # -- construction helpers --------------------------------------------

    @staticmethod
    def _normalise_mode(mode: str) -> str:
        value = str(mode or DEFAULT_MODE).strip().lower()
        if value not in MODES:
            LOGGER.warning(
                "Unknown control mode %r; using %r. Valid modes: %s",
                mode,
                DEFAULT_MODE,
                ", ".join(MODES),
            )
            return DEFAULT_MODE
        return value

    def _coordination_config(self) -> CoordinationConfig:
        return CoordinationConfig()

    def _build_gateway(self):
        """Build the signal-node gateway for this run.

        The mode comes from the run options, else ``config/serial.yaml``.
        ``auto`` drives each junction's board where one answers and its
        software twin where not.  A run with ``use_hardware`` false never
        opens a port: ``auto`` and ``hardware`` become ``simulated``, so the
        twins still run and the dashboard still shows the lamps.

        ``warn_on_offline`` comes from the serial config, but
        ``logging.hardware_warnings`` can override it.  Neither affects the
        control loop.
        """
        mode = (
            normalise_serial_mode(self.options.serial_mode)
            if self.options.serial_mode
            else self.settings.serial.effective_mode
        )
        if not self.options.use_hardware and mode in {"auto", "hardware"}:
            mode = "simulated"
        if mode == "off":
            LOGGER.info("Signal-node output switched off for this run")
            return NullGateway(self.settings.serial)

        warn = self.settings.logging_config.get("hardware_warnings")
        return SerialGateway(
            self.settings.serial,
            mode=mode,
            warn_on_offline=None if warn is None else bool(warn),
        )

    def _build_camera_pipeline(self):
        """Build the camera pipeline.  Absence of a camera is not an error."""
        if not self.options.use_camera:
            return None
        try:
            from vision.pipeline import CameraPipeline

            # Getting here means this run asked for the camera (the dashboard
            # box, or vision.enabled for a headless run), so the pipeline is
            # on whatever vision.enabled says; otherwise ticking "Use camera
            # stream" built a pipeline that switched itself off.
            pipeline = CameraPipeline(
                {**self.settings.vision, "enabled": True},
                project_root=self.settings.root,
                sink=self._apply_camera_observation,
            )
        except Exception as error:  # noqa: BLE001 - vision is optional
            LOGGER.info("Camera pipeline unavailable: %s", error)
            return None

        configured = str(self.settings.vision.get("active_camera_junction", ""))
        self._camera_junction = configured or None
        if self._camera_junction is not None:
            pipeline.assign(self._camera_junction)
        return pipeline

    # -- public controls --------------------------------------------------

    def start(self, scenario: Scenario | None = None, *, block: bool = False) -> None:
        """Prepare and start a run.

        Returns once the run has started.  With ``block=True`` the caller
        waits for the run to finish, which is what the headless entry point
        does; the GUI uses the default and keeps its event loop.
        """
        self._prepare(scenario)

        if block:
            self._loop()
        else:
            self._thread = threading.Thread(
                target=self._loop, name="aemtis-control", daemon=True
            )
            self._thread.start()

    def stop(self, reason: str = "stopped by the operator") -> None:
        """Ask the loop to finish and shut every subsystem down."""
        self._stop.set()
        self._commands.put(Command("noop"))
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=5.0)

    def is_running(self) -> bool:
        thread = self._thread
        return bool(thread is not None and thread.is_alive()) or (
            self.store.snapshot().running
        )



    def set_mode(self, mode: str) -> str:
        """Switch control mode mid-run.  Returns the mode actually applied."""
        normalised = self._normalise_mode(mode)
        self.mode = normalised
        for agent in self.agents.values():
            agent.mode = normalised
        self.store.set_mode(normalised)
        self._event(
            f"Control mode changed to {normalised}",
            level="info",
            mode=normalised,
        )
        return normalised

    def assign_camera(self, junction_id: str | None) -> None:
        """Point the camera's counts at a junction.  Logical, not physical."""
        self._commands.put(
            Command("assign_camera", {"junction_id": junction_id})
        )


    def clear_incident(self, junction_id: str, approach: str | None = None) -> None:
        self._commands.put(
            Command(
                "clear_incident",
                {"junction_id": junction_id, "approach": approach},
            )
        )


    def set_pacing(self, seconds: float) -> None:
        """Change the wall-clock seconds per simulated step, mid-run."""
        self.options.pacing_s = max(0.0, float(seconds))

    def inject_anomaly(
        self,
        kind: str,
        junction_id: str | None = None,
        approach: str | None = None,
    ) -> None:
        """Start a named anomaly now: accident, breakdown, roadwork,
        emergency_vehicle or demand_surge."""
        self._commands.put(
            Command(
                "anomaly",
                {"kind": kind, "junction_id": junction_id, "approach": approach},
            )
        )

    def set_anomalies_enabled(self, enabled: bool) -> None:
        self._commands.put(Command("anomalies", {"enabled": bool(enabled)}))

    def refresh_weather(self) -> None:
        if self.weather is not None:
            self.weather.refresh_now()



    def apply_summary(self) -> dict[str, Any]:
        """The summary the run log wrote, for the GUI's end-of-run panel."""
        if self.logger is None:
            return {}
        if self.logger.last_payload is not None:
            return dict(self.logger.last_payload)
        return self.logger.summary.to_dict()

    # -- preparation ------------------------------------------------------

    def _prepare(self, scenario: Scenario | None) -> None:
        self._stop.clear()
        self._fired_events.clear()
        self._incidents.clear()
        self._incident_until.clear()
        self._emergencies.clear()
        self._tracked_emergencies.clear()
        self._blocked_lanes.clear()
        self._anomalies.clear()
        self._anomaly_counts.clear()
        self._weather_applied.clear()
        self._block_positions.clear()
        if self.live is not None:
            self.live.stop()
            self.live = None
        self._weather_version = 0
        self.coordinator.reset()

        self.scenario = scenario or self._default_scenario()
        self.run_id = new_run_id()
        self.run_seed = self._choose_seed(self.scenario)

        self._load_models()
        self._build_agents()
        self.spillback = SpillbackMonitor.for_settings(self.settings)
        self.concept = ConceptChangeMonitor.from_settings(
            self.settings.junctions.ids, self.settings.application.get("concept_change")
        )
        self._last_snapshot_row = -1e9
        self._start_logging()

        self.store.begin_run(self.run_id, self._junction_names, self.mode)
        self.store.set_simulator_status("starting")
        self.store.set_status_line("starting the simulation")

        self._start_hardware()
        self._start_camera()
        self._start_weather()
        self._build_anomalies()
        self._start_live_traffic()
        self._start_simulation()

        self._event(
            f"Run {self.run_id} started: scenario "
            f"{self.scenario.id} ({self.scenario.name}), mode {self.mode}",
            level="info",
            scenario_id=self.scenario.id,
            mode=self.mode,
            run_id=self.run_id,
        )

    def _default_scenario(self) -> Scenario:
        requested = self.options.scenario_id
        scenario = self.settings.scenarios.get(requested)
        if scenario is not None:
            return scenario
        if self.settings.scenarios:
            fallback = next(iter(self.settings.scenarios.values()))
            LOGGER.warning(
                "Scenario %r is not configured; using %s",
                requested,
                fallback.id,
            )
            return fallback
        LOGGER.warning(
            "No scenarios are configured; running with an empty demand profile"
        )
        return Scenario(
            id="EMPTY",
            name="No demand",
            description="No scenario files were found.",
            duration_s=300.0,
            demand={},
            turning={"straight": 1.0},
            vehicle_mix={"car": 1.0},
            events=[],
            seed=0,
        )

    def _load_models(self) -> None:
        link_table = self.settings.network_file()
        junction_ids = self.settings.junctions.ids

        if link_table is None:
            LOGGER.warning(
                "No link table configured; junction models will use the "
                "built-in two-stage fallback"
            )
            self.models = {}
        else:
            self.models = load_junction_models(link_table, junction_ids)

        for junction_id in junction_ids:
            model = self.models.get(junction_id)
            if model is None:
                LOGGER.error(
                    "Junction %s has no movement model; it will not be "
                    "controlled",
                    junction_id,
                )
                continue
            junction = self.settings.junctions.by_id(junction_id)
            self.policy_configs[junction_id] = PolicyConfig.from_settings(
                junction.timing,
                self.settings.control,
                neighbour_arms={
                    detail.via_approach: neighbour_id
                    for neighbour_id, detail in junction.neighbours.items()
                },
            )

    def _build_agents(self) -> None:
        self.agents = {}
        for junction in self.settings.junctions:
            model = self.models.get(junction.id)
            policy = self.policy_configs.get(junction.id)
            if model is None or policy is None:
                continue
            self.agents[junction.id] = JunctionAgent(
                junction, model, policy, mode=self.mode,
                policy=self.control_policy,
                cycle_config=CycleConfig.from_settings(self.settings.control),
            )
            agent = self.agents[junction.id]
            if agent.cycle is not None:
                agent.cycle.link_travel_s = self._link_travel_times(junction)

    def _link_travel_times(self, junction) -> dict[str, float]:
        """Seconds from each neighbour's stop line to this junction's, at
        85 % of the speed limit: when a platoon released there arrives here."""
        out: dict[str, float] = {}
        engine_network = getattr(self.adapter, "network", None)
        if engine_network is None:
            try:
                from simulation.network import Network

                engine_network = Network.load(self.settings.network_file())
            except Exception:  # noqa: BLE001
                return out
        for neighbour_id, detail in junction.neighbours.items():
            lanes = junction.lanes_for(str(getattr(detail, "via_approach", "")).upper())
            lane = engine_network.lanes.get(lanes[0]) if lanes else None
            if lane is not None and lane.speed > 0:
                out[neighbour_id] = round(lane.length / (0.85 * lane.speed), 1)
        return out

    @property
    def control_policy(self) -> str:
        policy = str(self.settings.control.get("policy", "anticlockwise")).lower()
        return policy if policy in ("anticlockwise", "pressure") else "anticlockwise"

    def _start_logging(self) -> None:
        logging_config = self.settings.logging_config
        directory = self.settings.run_directory() / self.run_id
        database_raw = logging_config.get("database")
        database = (
            (self.settings.root / str(database_raw))
            if database_raw and not Path(str(database_raw)).is_absolute()
            else (Path(str(database_raw)) if database_raw else None)
        )
        self.logger = RunLogger(
            self.run_id,
            directory,
            jsonl=bool(logging_config.get("jsonl", True)),
            database=database,
            scenario_id=self.scenario.id if self.scenario else "",
            mode=self.mode,
        )
        if not self.logger.open():
            LOGGER.warning(
                "Running without a log directory; decisions will not be "
                "written to disk"
            )
        else:
            self._snapshot_configuration(directory)

    def _snapshot_configuration(self, directory: Path) -> None:
        """Copy the exact configuration into the run archive (report 3.10).

        The configuration files, the scenario and a fingerprint of the road
        network go into ``<run>/config``, so a run can be reproduced and
        audited later.  Secrets (``config/secrets.yaml``) are never copied.
        """
        import hashlib
        import shutil

        target = directory / "config"
        try:
            target.mkdir(parents=True, exist_ok=True)
            config_dir = self.settings.root / "config"
            for name in ("application.yaml", "junctions.yaml", "serial.yaml"):
                if (config_dir / name).exists():
                    shutil.copy2(config_dir / name, target / name)
            source = getattr(self.scenario, "source_path", None)
            if source and Path(source).exists():
                shutil.copy2(source, target / Path(source).name)
            network = self.settings.network_file()
            fingerprint = {
                "network_file": str(network.relative_to(self.settings.root)) if network else None,
                "network_sha256": hashlib.sha256(network.read_bytes()).hexdigest() if network and network.exists() else None,
                "seed": self.run_seed,
                "mode": self.mode,
                "policy": self.control_policy,
                "scenario_id": self.scenario.id if self.scenario else None,
            }
            (target / "run_config.json").write_text(json.dumps(fingerprint, indent=2), encoding="utf-8")
        except OSError as error:
            LOGGER.debug("Could not snapshot the configuration: %s", error)

    def _start_hardware(self) -> None:
        try:
            self.gateway.start()
        except Exception as error:  # noqa: BLE001 - hardware is optional
            LOGGER.info("Serial gateway could not start: %s", error)

        summary = self.gateway.summary()
        if summary.get("online"):
            self._event(
                f"{summary['online']} signal node(s) online",
                level="info",
                nodes=summary,
            )
        else:
            # Deliberately quiet: no hardware is the expected state here.
            LOGGER.info(
                "No signal nodes online; the simulation and dashboard run "
                "normally without them"
            )
            self._event(
                "Signal nodes offline: running without hardware",
                level="debug",
            )

    def _start_weather(self) -> None:
        """Start the weather feed.  Never blocks: the first live reading
        arrives on its own thread and is applied when it lands."""
        assert self.scenario is not None
        try:
            self.weather = WeatherService.from_settings(
                self.settings,
                override=self.options.weather,
                scenario_weather=self.scenario.weather,
            )
            self.weather.start()
        except Exception as error:  # noqa: BLE001 - weather is optional
            LOGGER.info("Weather unavailable: %s", error)
            self.weather = None
            return
        self.store.set_weather(self.weather.describe())

    def _anomaly_config(self) -> dict[str, Any]:
        config = dict(self.settings.anomalies or {})
        if self.scenario is not None and self.scenario.anomalies:
            config.update(self.scenario.anomalies)
        return config

    def _build_anomalies(self) -> None:
        config = self._anomaly_config()
        enabled = bool(config.get("enabled", False))
        if self.options.anomalies is not None:
            enabled = bool(self.options.anomalies)
        self.anomaly_generator = self._new_anomaly_generator(config) if enabled else None
        if enabled:
            self._event(
                "Random anomalies enabled: mean interval "
                f"{float(config.get('mean_interval_s', 240)):.0f} s (simulated)",
                level="info",
            )

    def _new_anomaly_generator(self, config: dict[str, Any]) -> AnomalyGenerator:
        seed = int(config.get("seed", 0)) or int(self.run_seed or 0) + 17
        return AnomalyGenerator.from_config(
            config,
            self.settings.junctions.ids,
            corridor_order=self.settings.application.get("corridor_order")
            or self._registry_corridor_order(),
            seed=seed,
        )

    def _registry_corridor_order(self) -> list[str]:
        try:
            import json

            link_table = self.settings.link_table_path()
            if link_table is not None and link_table.exists():
                raw = json.loads(link_table.read_text(encoding="utf-8"))
                order = self._corridor_order(raw.get("corridor", {}))
                if order:
                    return order
        except (OSError, ValueError):
            pass
        return list(self.settings.junctions.ids)

    def _start_camera(self) -> None:
        if self.pipeline is None:
            self.store.set_camera(self._camera_status_fallback())
            return

        try:
            status = self.pipeline.start(self.settings.junctions.ids)
        except Exception as error:  # noqa: BLE001 - vision is optional
            LOGGER.info("Camera pipeline did not start: %s", error)
            status = self._camera_status_fallback()

        self.store.set_camera(status)
        if status.available:
            self._event(
                f"Camera streaming, counts credited to "
                f"{status.assigned_junction}",
                level="info",
            )
        else:
            LOGGER.info("Camera unavailable: %s", status.detail)

        view = self.settings.vision.get("view") or {}
        if view.get("enabled", True):
            from vision.live_view import LiveView

            self.camera_view = LiveView(
                self.pipeline,
                port=int(view.get("port", 8765)),
                fps=float(view.get("fps", 10)),
                extra=self._camera_controller_status,
            )
            if self.camera_view.start():
                self._event(f"Camera view at {self.camera_view.url}", level="info")

    def _camera_status_fallback(self):
        from controller.state_store import CameraStatus

        return CameraStatus(
            available=False,
            assigned_junction=self._camera_junction,
            stream_url=str(self.settings.vision.get("stream_url", "")),
            detail=(
                "vision disabled for this run"
                if not self.options.use_camera
                else "camera not started"
            ),
        )

    def _choose_seed(self, scenario: Scenario) -> int:
        """The run's random seed: given, else fresh, else the scenario's.

        By default every run draws new traffic.  The seed is logged and
        written to the summary, so ``--seed`` replays any run exactly.
        """
        if self.options.seed is not None:
            return int(self.options.seed)
        if self.settings.simulation.get("random_seed_each_run", True):
            import random

            return random.randrange(1, 2**31)
        return int(scenario.seed)

    def traffic_mode(self) -> str:
        mode = (self.options.traffic or (self.scenario.traffic if self.scenario else "scenario") or "scenario")
        return "live" if str(mode).lower() == "live" else "scenario"

    def _start_live_traffic(self) -> None:
        """Live traffic data at the edges of the corridor, if this run uses it."""
        if self.traffic_mode() != "live":
            return
        from controller.live_traffic import LiveTrafficController

        try:
            self.live = LiveTrafficController(self)
            self.live.prepare()
        except Exception as error:  # noqa: BLE001 - live data is never required
            LOGGER.exception("Live traffic could not start")
            self._event(f"Live traffic unavailable ({error}); using the scenario's demand", level="warning")
            if self.live is not None:
                self.live.stop()
            self.live = None

    def _start_simulation(self) -> None:
        assert self.scenario is not None

        demand = self._generate_demand(self.scenario)

        try:
            self.adapter.start(demand, seed=self.run_seed)
        except SimulatorUnavailable as error:
            # A missing network is a supported state: the dashboard, the
            # agents and the hardware path all still work, driven by the
            # scenario's nominal demand instead of simulated traffic.
            LOGGER.warning("Simulator unavailable: %s", error)
            self.store.set_simulator_status("unavailable")
            self.store.set_status_line(
                "simulator unavailable: running in offline demonstration mode"
            )
            self._event(
                f"Simulator unavailable ({error}); offline mode",
                level="warning",
            )
            return

        self.store.set_simulator_status("running")
        self.store.set_status_line("running")
        if self.live is not None:
            self.live.warm_start()
        self._event(
            f"Traffic engine started: about "
            f"{self.demand.vehicles_expected if self.demand else 0} vehicles over "
            f"{self.scenario.duration_s:.0f} s, random seed {self.run_seed}",
            level="info",
            seed=self.run_seed,
        )

    def _generate_demand(self, scenario: Scenario):
        """Build this scenario's flows and record them as ``demand.json``."""
        network_file = self.settings.network_file()
        if not network_file.exists():
            LOGGER.warning("No network file, so no demand can be generated")
            return None

        try:
            import json

            raw = json.loads(network_file.read_text(encoding="utf-8"))
            junctions = raw.get("junctions", {})
            corridor = raw.get("corridor", {})
            order = self._corridor_order(corridor)
        except (OSError, ValueError) as error:
            LOGGER.warning("Could not read the network file: %s", error)
            return None

        generator = TrafficGenerator(junctions, corridor_order=order)
        self._generator = generator
        run_directory = self.settings.run_directory() / self.run_id
        demand_file = run_directory / "demand.json"

        try:
            if self.live is not None:
                self.demand = self.live.build_demand(generator, scenario, demand_file)
            else:
                self.demand = generator.generate(scenario, demand_file, seed=self.run_seed)
        except Exception as error:  # noqa: BLE001 - bad scenario file
            LOGGER.error("Could not generate demand for %s: %s", scenario.id, error)
            return None

        if self.logger is not None:
            self.logger.write_record({"type": "demand", **self.demand.to_dict()})

        return self.demand

    @staticmethod
    def _corridor_order(corridor: dict[str, Any]) -> list[str]:
        """Junctions in upstream-to-downstream order, from the link table.

        Each junction's ``feeds`` block names the neighbour it releases into,
        so the corridor is a chain.  Finding its head means finding the
        junction nothing feeds.
        """
        if not corridor:
            return []
        fed = {
            neighbour
            for section in corridor.values()
            for neighbour in (section.get("feeds") or {})
        }
        heads = [junction for junction in corridor if junction not in fed]
        if not heads:
            return sorted(corridor)

        order = [heads[0]]
        while True:
            feeds = corridor.get(order[-1], {}).get("feeds") or {}
            if not feeds:
                break
            next_id = next(iter(feeds))
            if next_id in order or next_id not in corridor:
                break
            order.append(next_id)
        return order

    # -- the control loop -------------------------------------------------

    def _loop(self) -> None:
        step_length = float(self.settings.simulation.get("step_length_s", 1.0))
        duration = (
            self.options.duration_s
            if self.options.duration_s is not None
            else (self.scenario.duration_s if self.scenario else 300.0)
        )
        self.store.set_running(True)
        last_wall = time.monotonic()
        sim_time = 0.0

        try:
            while not self._stop.is_set():
                self._drain_commands()
                # Read every step: the operator can change speed mid-run.
                pacing = float(self.options.pacing_s or 0.0)

                if self.adapter.is_running:
                    alive = self.adapter.step(1)
                    if not alive:
                        self.store.set_simulator_status("ended")
                        self._event("The traffic engine stopped", "info")
                        break
                    snapshot = self.adapter.read()
                    sim_time = snapshot.sim_time
                else:
                    # Offline mode: the clock is wall-driven but the control
                    # logic, the safety manager and the dashboard all run.
                    sim_time += step_length
                    if sim_time > duration:
                        break
                    time.sleep(max(pacing, 0.02))
                    snapshot = None

                self._cycle(sim_time, snapshot)

                if sim_time >= duration:
                    self._event(
                        f"Scenario duration reached at {sim_time:.0f} s", "info"
                    )
                    break

                if pacing > 0:
                    elapsed = time.monotonic() - last_wall
                    if pacing > elapsed:
                        time.sleep(pacing - elapsed)
                    last_wall = time.monotonic()

        except Exception as error:  # noqa: BLE001 - the loop must not die
            LOGGER.exception("The control loop failed: %s", error)
            self.store.set_status_line(f"control loop error: {error}")
            self._event(f"Control loop error: {error}", level="error")
        finally:
            self._finish(sim_time)

    def _cycle(self, sim_time: float, snapshot) -> None:
        """One control cycle: observe, decide, apply, publish."""
        assert self.scenario is not None

        self.store.set_time(sim_time)
        self._update_weather(sim_time)
        if self.live is not None:
            self.live.update(sim_time)
        self._schedule_events(sim_time)
        self._run_anomalies(sim_time)
        self._apply_blockages(sim_time)

        observations = self._observe(sim_time, snapshot)
        if self.pipeline is not None:
            self._camera_step(observations)

        for junction_id, observation in observations.items():
            self.store.set_observation(junction_id, observation)
            self._record_queue_stats(junction_id, observation)
        self._update_indicators(sim_time, observations)

        # Publish every report before any agent reads its neighbours, so a
        # decision is never based on a mix of this cycle and the last one.
        for junction_id, agent in self.agents.items():
            observation = observations.get(junction_id)
            if observation is None:
                continue
            agent.tick(sim_time)
            agent.observe(observation)
            self.coordinator.publish(agent.neighbour_report())

        for junction_id, agent in self.agents.items():
            observation = observations.get(junction_id)
            if observation is None:
                continue
            neighbours = self.coordinator.reports_for(
                junction_id,
                self.settings.junctions.by_id(junction_id).neighbours.keys(),
            )
            request = agent.step(observation, sim_time, neighbours)
            if request is not None:
                self._actuate(agent, request, sim_time)
            else:
                self._publish_signal(junction_id, agent, sim_time)
            for held in agent.drain_records():
                if (held.cycle or {}).get("event") == "PLATOON_HOLD":
                    self._event(
                        f"{junction_id} {held.stage.name}: {held.reason}",
                        level="info", junction_id=junction_id, stage=held.stage.name,
                        prediction=True,
                    )
                self._record_decision(
                    agent,
                    SimpleNamespace(decision=held, phase_state=agent.safety.state, stage_name=held.stage.name),
                    sim_time,
                )

        self._publish_nodes()
        self._publish_metrics(sim_time, snapshot)
        self._write_snapshot_rows(sim_time, observations)

    # -- corridor indicators ----------------------------------------------

    def _update_indicators(self, sim_time: float, observations: dict[str, JunctionObservation]) -> None:
        """Spillback and concept change, every cycle (report 3.6, 5.8)."""
        for event in self.spillback.update(sim_time, observations):
            junction_id = event.get("link", "->").split("->")[-1]
            if event["event"] == "SPILLBACK":
                self._event(
                    f"Spillback: the queue on {event['link']} ({event['approach']}, "
                    f"{event['queue']} queued) has reached the junction upstream",
                    level="warning", junction_id=junction_id, spillback=event["link"],
                )
            if self.logger is not None:
                self.logger.write_indicator(sim_time, event["event"], junction_id, event)
        for event in self.concept.update(sim_time, observations):
            raised = event["event"] == "CONCEPT_CHANGE_RAISED"
            self._event(
                f"{event['junction_id']}: concept change {'raised' if raised else 'cleared'}: {event['reason']}",
                level="warning" if raised else "info", junction_id=event["junction_id"],
            )
            if self.logger is not None:
                self.logger.write_indicator(sim_time, event["event"], event["junction_id"], event)
        modes = {}
        for junction_id, agent in self.agents.items():
            cycle = agent.cycle
            modes[junction_id] = {
                "policy": agent.policy if agent.mode != "fixed" else "fixed",
                "mode": cycle.state.mode if cycle is not None and agent.mode != "fixed" else "-",
                "direction": agent.current_stage,
                "last_event": (cycle.state.history[-1] if cycle is not None and cycle.state.history else ""),
            }
        platoons = [
            {"from": report.junction_id, "to": target, "approach": approach,
             "vehicles": vehicles, "released_s": released}
            for report in self.coordinator.latest()
            for target, approach, vehicles, released in getattr(report, "platoons", ())
        ]
        self.store.set_corridor({
            "cycle": modes,
            "platoons": platoons,
            "spillback": {"events": self.spillback.total_events, "active": self.spillback.active_links()},
            "concept_change": self.concept.status(),
        })
        if self.pipeline is not None:
            # The pipeline runs on its own thread; publish what it last saw
            # so the dashboard and the run summary show live camera counts.
            self.store.set_camera(self.pipeline.status())

    def _write_snapshot_rows(self, sim_time: float, observations: dict[str, JunctionObservation]) -> None:
        """Every 5 simulated seconds, one row per approach (report 4.4)."""
        if self.logger is None or sim_time - self._last_snapshot_row < 5.0 - 1e-6:
            return
        self._last_snapshot_row = sim_time
        rows = []
        for junction_id, observation in observations.items():
            junction = self.settings.junctions.by_id(junction_id)
            state = self.store.junction(junction_id)
            colours = getattr(state, "signal_colours", {}) or {}
            reports = {
                r.junction_id: r for r in self.coordinator.reports_for(junction_id, junction.neighbours.keys())
            }
            for direction, reading in observation.approaches.items():
                neighbour_queue = None
                for neighbour_id, detail in junction.neighbours.items():
                    if str(getattr(detail, "via_approach", "")).upper() == direction and neighbour_id in reports:
                        neighbour_queue = sum(reports[neighbour_id].queues.values())
                rows.append((
                    round(sim_time, 1), junction_id, direction, reading.vehicle_count, reading.queued_count,
                    round(reading.mean_speed, 2), round(reading.max_waiting_time, 1),
                    str(colours.get(direction, "")), str(reading.source), neighbour_queue,
                ))
        self.logger.write_snapshot(rows)

    def _publish_nodes(self) -> None:
        """Node status and backend changes, every cycle, independent of the
        signal phase: a board can arrive or vanish at any time."""
        for transition in self.gateway.drain_transitions():
            level = "info" if transition.after == "hardware" else "warning"
            if transition.after == "simulated" and transition.before == "none":
                level = "info"
            self._event(
                transition.message(),
                level=level,
                junction_id=transition.junction_id,
                node_id=transition.node_id,
                backend=transition.after,
            )
        for junction in self.settings.junctions:
            node = self.gateway.status_for_junction(junction.id)
            if node is not None:
                self.store.set_node(node)

    # -- observation ------------------------------------------------------

    def _camera_step(self, observations: dict[str, JunctionObservation]) -> None:
        """Put the newest camera reading into this step's decisions, and its
        vehicles onto the simulated approach (never twice)."""
        approach = str(self.settings.vision.get("camera_approach", "NORTH")).upper()
        try:
            if self.adapter.is_running:
                added = self.camera_bridge.sync(
                    self.adapter, self._generator, self.scenario, self._camera_junction, approach
                )
                if added:
                    LOGGER.debug("Camera: %d vehicle(s) put on %s %s", added, self._camera_junction, approach)
            self.camera_bridge.apply(observations, self.normaliser)
        except Exception as error:  # noqa: BLE001 - the camera must never stop the run
            if not getattr(self, "_camera_step_warned", False):
                self._camera_step_warned = True
                LOGGER.warning("Camera step failed (the run continues without it): %s", error, exc_info=True)

    def _observe(
        self, sim_time: float, snapshot
    ) -> dict[str, JunctionObservation]:
        observations: dict[str, JunctionObservation] = {}

        emergencies = self._emergencies_by_junction(sim_time)
        vehicles = snapshot.vehicles_in_network if snapshot else 0

        for junction in self.settings.junctions:
            incident = self._incidents.get(junction.id)
            emergency = emergencies.get(junction.id)

            if snapshot is not None:
                approaches = {
                    direction: snapshot.approach(junction.id, direction)
                    for direction in junction.directions()
                }
                observation = self.normaliser.from_simulator(
                    junction.id,
                    approaches,
                    snapshot.signal(junction.id),
                    sim_time=sim_time,
                    vehicles_in_network=vehicles,
                    emergency_vehicle=emergency,
                    incident=incident,
                )
            else:
                observation = self._nominal_observation(
                    junction, sim_time, emergency, incident
                )

            observations[junction.id] = observation

        return observations

    def _nominal_observation(
        self,
        junction,
        sim_time: float,
        emergency: EmergencyVehicle | None,
        incident: Incident | None,
    ) -> JunctionObservation:
        """A synthetic observation used when the simulator is unavailable.

        It is derived from the scenario's configured arrival rates, not from
        measured traffic, and it is labelled as such.  Presenting it as if
        it were a simulation reading would be dishonest, so the source stays
        ``EXTERNAL_API`` and the note says what it is.

        The point is that the dashboard, the explanations, the safety
        manager and the LED path all remain exercisable on a machine with no
        network file.
        """
        assert self.scenario is not None
        from controller.observation import ApproachObservation

        approaches: dict[str, ApproachObservation] = {}
        capacity = 1.0
        if self.weather is not None:
            capacity = max(0.4, self.weather.current().effect.capacity_factor)
        for direction in junction.directions():
            rate = self.scenario.rate(junction.id, direction)
            # A rough queue model: an approach receives `rate` vehicles an
            # hour and is served for a third of the cycle, so the standing
            # queue is the arrival rate times that wait, in vehicles.  Bad
            # weather lowers discharge capacity, so the queue grows.
            queue = int(max(0.0, rate * (20.0 / 3600.0) / capacity))
            approaches[direction] = ApproachObservation(
                direction=direction,
                vehicle_count=queue + 1 if rate else 0,
                queue_length=float(queue),
                queued_count=queue,
                occupancy=min(1.0, queue / 30.0),
                mean_speed=6.0 if queue < 8 else 2.0,
                max_waiting_time=float(queue) * 2.5,
                queue_length_m=float(queue) * 7.5,
                source=Source.EXTERNAL_API,
                updated_at=datetime.now(IST),
            )

        return JunctionObservation(
            junction_id=junction.id,
            timestamp=datetime.now(IST),
            approaches=approaches,
            emergency_vehicle=emergency,
            incident=incident,
            source=Source.EXTERNAL_API,
            sim_time=sim_time,
            vehicles_in_network=0,
            notes=[
                "offline demonstration mode: queues estimated from the "
                "scenario's configured arrival rates, not measured"
            ],
        )

    def _emergencies_by_junction(self, sim_time: float) -> dict[str, EmergencyVehicle]:
        """Which junction each priority vehicle is approaching, and on which arm.

        A vehicle the simulator is driving is located by its *lane*: the
        junction registry says which junction's approach each lane is, so an
        ambulance on ``J5_SOUTH_out_0`` is correctly J6's NORTH approach, and
        it asks only J6 for priority -- not every junction at once.

        A priority vehicle reported by hand (operator, or a scenario with no
        simulator) has no lane, so it applies to the junctions it names for
        :data:`EMERGENCY_HOLD_S` seconds.
        """
        result: dict[str, EmergencyVehicle] = {}

        if self.adapter.is_running:
            for item in self.adapter.emergency_vehicles():
                owner = self._lane_owner.get(str(item.get("lane", "")))
                if owner is None:
                    continue  # inside a junction, or leaving the corridor
                junction_id, approach = owner
                vehicle = EmergencyVehicle(
                    vehicle_id=item["id"],
                    vehicle_class=str(item["type"]).replace("emergency_", ""),
                    approach=approach,
                    junctions=(junction_id,),
                    source=Source.SIMULATED,
                    reported_at=datetime.now(IST),
                )
                key = (vehicle.vehicle_id, junction_id)
                if key not in self._tracked_emergencies:
                    self._event(
                        f"{junction_id}: {vehicle.vehicle_class} {vehicle.vehicle_id} "
                        f"approaching on {approach}",
                        level="warning",
                        junction_id=junction_id,
                        vehicle_id=vehicle.vehicle_id,
                    )
                self._tracked_emergencies[key] = (vehicle, sim_time)
                self._request_green_wave(item, junction_id, sim_time)
            for item in self.adapter.emergency_vehicles():
                if self._lane_owner.get(str(item.get("lane", ""))) is None:
                    # In a junction box or on a road leaving it: the next
                    # junction downstream may still need warning.
                    self._request_green_wave(item, None, sim_time)

        for key, (vehicle, seen) in list(self._tracked_emergencies.items()):
            if sim_time - seen > TRACKED_EMERGENCY_HOLD_S:
                self._tracked_emergencies.pop(key, None)
                continue
            result.setdefault(key[1], vehicle)

        for vehicle, seen in self._emergencies.values():
            if sim_time - seen > EMERGENCY_HOLD_S:
                continue
            targets = vehicle.junctions or tuple(self.settings.junctions.ids)
            for junction_id in targets:
                result.setdefault(junction_id, vehicle)

        return result

    def _request_green_wave(self, item: dict[str, Any], current_junction: str | None, sim_time: float) -> None:
        """Ask the junctions ahead on the vehicle's route to clear the way.

        Walks the rest of the route; every junction approach it will reach
        within GREEN_WAVE_HORIZON_S is tracked as an emergency on that
        approach, with its arrival estimate (report §3.9, IT-06: a
        coordinated green wave J5 -> J6 -> J7).
        """
        engine = getattr(self.adapter, "engine", None)
        route = item.get("route") or []
        if engine is None or not route:
            return
        index = int(item.get("route_index", 0))
        speed = max(float(item.get("speed", 0.0)), GREEN_WAVE_MIN_SPEED)
        distance = float(item.get("remaining_m", 0.0))
        for edge_id in route[index + 1:]:
            edge = engine.network.edges.get(edge_id)
            if edge is None or not edge.lanes:
                return
            length = edge.lanes[0].length
            owner = self._lane_owner.get(edge.lanes[0].lane_id)
            if owner is not None and owner[0] != current_junction:
                eta = (distance + length) / speed
                if eta > GREEN_WAVE_HORIZON_S:
                    return
                junction_id, approach = owner
                vehicle = EmergencyVehicle(
                    vehicle_id=item["id"],
                    vehicle_class=str(item["type"]).replace("emergency_", ""),
                    approach=approach,
                    junctions=(junction_id,),
                    source=Source.SIMULATED,
                    reported_at=datetime.now(IST),
                    eta_s=eta,
                    from_junction=current_junction,
                )
                key = (vehicle.vehicle_id, junction_id)
                previous = self._tracked_emergencies.get(key)
                if previous is None or previous[0].eta_s is not None:
                    if previous is None:
                        self._event(
                            f"{junction_id}: green wave for {vehicle.vehicle_class} {vehicle.vehicle_id}, "
                            f"arriving on {approach} in about {eta:.0f} s",
                            level="warning", junction_id=junction_id, vehicle_id=vehicle.vehicle_id,
                            green_wave=True,
                        )
                    self._tracked_emergencies[key] = (vehicle, sim_time)
            distance += length + 15.0  # the junction box after the edge


    def _apply_camera_observation(self, reading) -> None:
        """Sink for the camera pipeline (its thread).  The reading is used on
        the control thread: blended into the next decision, and synced into
        the simulation (see controller/camera_bridge.py)."""
        self.camera_bridge.receive(reading)

    @property
    def camera_view_url(self) -> str | None:
        view = self.camera_view
        return view.url if view is not None and view.running else None

    def _camera_controller_status(self) -> dict[str, Any]:
        """The controller's side of the camera, for the camera web page."""
        bridge = self.camera_bridge
        junction_id = self._camera_junction
        approach = str(self.settings.vision.get("camera_approach", "NORTH")).upper()
        out: dict[str, Any] = {
            "junction": junction_id,
            "approach": approach,
            "in_decisions": bridge.in_decisions,
            "blend_weight": bridge.blend_weight,
            "reading_age_s": bridge.reading_age_s(),
            "inserted": bridge.inserted,
            "on_approach": bridge.on_approach,
            "demand_replaced": bridge.demand_replaced,
        }
        state = self.store.junction(junction_id) if junction_id else None
        if state is not None and state.observation is not None:
            reading = state.observation.approaches.get(approach)
            if reading is not None:
                out["approach_now"] = {
                    "vehicles": reading.vehicle_count,
                    "queued": reading.queued_count,
                    "queue_m": round(reading.queue_length_m, 1),
                    "source": str(reading.source),
                }
            colours = getattr(state, "signal_colours", {}) or {}
            if colours.get(approach):
                out["signal"] = str(colours[approach])
        return out

    # -- actuation --------------------------------------------------------

    def _actuate(self, agent: JunctionAgent, request, sim_time: float) -> None:
        junction_id = agent.junction.id
        junction = agent.junction
        self._actuations += 1

        applied = False
        if self.adapter.is_running:
            applied = self.adapter.apply_state(
                junction, request.state_string, agent.model.link_count
            )
            if not applied:
                self._event(
                    f"{junction_id}: the simulator refused the state "
                    f"{request.state_string!r}",
                    level="error",
                    junction_id=junction_id,
                    safety_interlock=True,
                )

        # The LEDs follow the controller's intent, not the simulator's
        # acceptance: a hardware fault must not leave the board showing an
        # old state while the software believes it changed.
        sent = self.gateway.send_colours(
            junction_id, request.colours, green_s=request.green_s
        )

        colours = request.colours
        self.store.set_signal(
            junction_id,
            colours,
            request.state_string,
            request.stage_name,
            remaining_s=request.green_s,
            green_remaining_s=request.green_s,
        )

        self._record_decision(agent, request, sim_time)

        if request.phase_state is PhaseState.GREEN:
            previous = self._last_green_stage.get(junction_id)
            if previous != request.stage_name:
                self._last_green_stage[junction_id] = request.stage_name
                if self.logger is not None:
                    self.logger.summary.phase_changes += 1

        decided = request.decision.stage.name if request.decision is not None else request.stage_name
        label = request.stage_name if decided == request.stage_name else f"{request.stage_name} -> {decided}"
        self._event(
            f"{junction_id} {label}: {request.reason}",
            level="info",
            junction_id=junction_id,
            stage=request.stage_name,
            phase=request.phase_state.value,
            applied=applied,
            led=sent,
        )

        if self.gateway.status_for_junction(junction_id) is not None:
            node = self.gateway.status_for_junction(junction_id)
            if node is not None:
                self.store.set_node(node)

    def _publish_signal(
        self, junction_id: str, agent: JunctionAgent, sim_time: float
    ) -> None:
        """Keep the dashboard's countdown live between actuations."""
        if agent.current_stage is None:
            return

        state = (
            agent.yellow_state()
            if agent.safety.state is PhaseState.YELLOW
            else agent.all_red_state()
            if agent.safety.state is PhaseState.ALL_RED
            else None
        )
        stage = agent.model.stage_by_name(agent.current_stage)
        if state is None and stage is not None:
            state = stage.state
        if state is None:
            return

        colours = agent.colours_for_state(state)
        self.store.set_signal(
            junction_id,
            colours,
            state,
            agent.current_stage,
            remaining_s=agent.green_remaining_s,
            green_remaining_s=agent.green_remaining_s,
        )

        node = self.gateway.status_for_junction(junction_id)
        if node is not None:
            self.store.set_node(node)

    def _record_decision(self, agent: JunctionAgent, request, sim_time: float) -> None:
        # Under the cycle policy each decision is logged once, when it is
        # taken; the clearance steps that follow carry no new decision.
        decision = request.decision or (None if agent.cycle is not None else agent.last_decision)
        observation = agent.last_observation
        if decision is None or observation is None:
            return

        explanation = explain_decision(
            decision,
            observation,
            agent.junction.display_name,
            sim_time=sim_time,
            phase_state=request.phase_state,
        )

        record = DecisionRecord(
            junction_id=agent.junction.id,
            timestamp=explanation.timestamp,
            movement=decision.stage.name,
            green_s=decision.green_s,
            phase_name=request.stage_name,
            score=decision.score.total,
            competing_scores={
                score.stage: score.total for score in decision.competing
            },
            reason=decision.reason,
            factors=tuple(factor.label for factor in explanation.factors),
            # The served approach's own source when the camera measured it,
            # so the log shows which decisions rested on camera counts.
            source=(
                observation.approaches[str(decision.stage.name).upper()].source
                if str(decision.stage.name).upper() in observation.approaches
                and observation.approaches[str(decision.stage.name).upper()].source == Source.CAMERA_YOLO
                else observation.source
            ),
            emergency=decision.emergency,
            incident=explanation.incident,
            coordination_note=explanation.coordination,
            influenced_by=decision.influenced_by,
            sim_time=sim_time,
            run_id=self.run_id,
        )
        self.store.set_decision(record)

        if decision.influenced_by:
            # The penalty may sit on the stage that was *avoided* rather
            # than the one that was chosen, so take it from whichever score
            # actually carries it.
            penalty = decision.score.downstream_penalty
            approach = (
                decision.score.approaches[0] if decision.score.approaches else ""
            )
            if penalty <= 0 and decision.avoided_stage:
                for other in decision.competing:
                    if other.stage != decision.avoided_stage:
                        continue
                    penalty = other.downstream_penalty
                    approach = other.approaches[0] if other.approaches else ""
                    break

            neighbours = self.coordinator.reports_for(
                agent.junction.id,
                agent.junction.neighbours.keys(),
            )
            for report in neighbours:
                if report.junction_id != decision.influenced_by:
                    continue
                self.coordinator.record_influence(
                    agent.junction.id,
                    report,
                    approach,
                    penalty,
                    sim_time,
                )
                break

        if self.logger is not None:
            payload = record.to_dict()
            payload["explanation"] = explanation.to_dict()
            if decision.cycle:
                # The report's Table 3.5 fields, at the top level.
                payload.update({key: value for key, value in decision.cycle.items() if key != "scores"})
                payload["approach_scores"] = decision.cycle.get("scores", {})
            self.logger.write_decision(payload)
            self._decisions_logged += 1

        if decision.emergency:
            if self.logger is not None:
                self.logger.summary.emergency_events += 1

    # -- scenario events --------------------------------------------------

    def _schedule_events(self, sim_time: float) -> None:
        assert self.scenario is not None
        for index, event in enumerate(self.scenario.events):
            if index in self._fired_events:
                continue
            at = float(event.get("at_s", 0.0))
            if sim_time + 1e-9 < at:
                continue
            self._fired_events.add(index)
            self._fire_event(event, sim_time)

    def _fire_event(self, event: dict[str, Any], sim_time: float) -> None:
        kind = str(event.get("type", "")).strip().lower()

        if kind == "emergency_vehicle":
            if self.adapter.is_running and event.get("route"):
                # The vehicle is in the route file: the simulator drives it
                # and the controller tracks it lane by lane, junction by
                # junction.  A blanket report would ask every junction for
                # priority at once, long before the vehicle reaches most.
                self._event(
                    f"Priority vehicle {event.get('label', '')} dispatched; "
                    f"tracked in the simulation",
                    level="warning",
                    vehicle_id=event.get("label"),
                )
            else:
                self._manual_emergency(event, sim_time)
        elif kind == "camera_assignment":
            self._assign_camera_now(
                event.get("junction_id"), source="scenario"
            )
        elif kind == "camera_disconnect":
            self._event(
                "Camera stream disconnected; junctions fall back to simulated observations",
                level="warning",
            )
        elif kind == "node_disconnect":
            node_id = str(event.get("node_id", ""))
            self.gateway.disconnect(
                node_id, reason=str(event.get("note", "scenario"))
            )
            self._event(
                f"Node {node_id} disconnected ({event.get('note', '')})",
                level="warning",
                node_id=node_id,
            )
        elif kind == "node_reconnect":
            node_id = str(event.get("node_id", ""))
            self.gateway.reconnect(node_id)
            self._event(
                f"Node {node_id} reconnected ({event.get('note', '')}); "
                f"the full signal state is resent",
                level="info",
                node_id=node_id,
            )
        elif kind == "camera_reconnect":
            self._event("Camera stream restored", level="info")
        elif kind in {"blockage", "accident", "roadwork"}:
            self._open_incident(kind, event, sim_time)
        elif kind == "clear_incident":
            self._close_incident(event)
        else:
            LOGGER.debug("Ignoring unknown scenario event %r", kind)

    def _manual_emergency(self, event: dict[str, Any], sim_time: float) -> None:
        label = str(event.get("label", f"EMERGENCY_{int(sim_time)}"))
        vehicle = EmergencyVehicle(
            vehicle_id=label,
            vehicle_class=str(event.get("vehicle_class", "ambulance")),
            approach=str(event.get("approach", "NORTH")).upper() or None,
            junctions=tuple(event.get("via") or ()),
            source=Source.SIMULATED,
            reported_at=datetime.now(IST),
        )
        self._emergencies[label] = (vehicle, sim_time)
        self._event(
            f"Priority vehicle {label} reported",
            level="warning",
            vehicle_id=label,
        )

    def _assign_camera_now(self, junction_id: Any, *, source: str) -> None:
        target = str(junction_id) if junction_id else None
        self._camera_junction = target
        if self.pipeline is not None:
            self.pipeline.assign(target)
            self.camera_bridge.forget()
            self.camera_bridge.release(getattr(self.adapter, "engine", None))
            self.store.set_camera(self.pipeline.status())
        self._event(
            f"Camera assigned to {target or 'nothing'} ({source}); "
            f"the physical camera does not move",
            level="info",
        )

    def _open_incident(
        self, kind: str, event: dict[str, Any], sim_time: float
    ) -> None:
        junction_id = str(event.get("junction_id", ""))
        approach = str(event.get("approach", "")).upper() or None
        until = event.get("until_s")

        incident_type = {
            "blockage": IncidentType.BLOCKAGE,
            "accident": IncidentType.ACCIDENT,
            "roadwork": IncidentType.ROADWORK,
        }.get(kind, IncidentType.OTHER)

        # Expiry is tracked in simulated seconds (see _apply_blockages), so
        # the incident carries no wall-clock ``until``.
        incident = Incident(
            type=incident_type,
            approach=approach,
            junction_id=junction_id,
            source=Source.MANUAL_EVENT,
            note=str(event.get("note", "")),
            since=datetime.now(IST),
            until=None,
        )
        if junction_id in self._incidents:
            self._release_blocked_lanes(junction_id)
        self._incidents[junction_id] = incident
        if until is not None:
            self._incident_until[junction_id] = float(until)
        else:
            self._incident_until.pop(junction_id, None)

        if junction_id in self.settings.junctions and approach:
            junction = self.settings.junctions.by_id(junction_id)
            lanes = junction.lanes_for(approach)
            if str(event.get("lanes", "all")).lower() == "one" and lanes:
                # A stalled vehicle or a lane closure takes the near-side
                # lane; traffic can still squeeze past in the other.
                lanes = lanes[:1]
            to_stop = event.get("to_stop_line_m")
            for lane_id in lanes:
                self._blocked_lanes[lane_id] = junction_id
                if to_stop is not None and self.adapter.network is not None:
                    lane = self.adapter.network.lanes.get(lane_id)
                    if lane is not None:
                        # The obstruction sits where the live data saw it.
                        self._block_positions[lane_id] = max(5.0, lane.length - float(to_stop))

        if self.logger is not None:
            self.logger.summary.incident_events += 1

        self._event(
            f"{incident_type.value} on {junction_id} {approach or 'all approaches'}",
            level="warning",
            junction_id=junction_id,
            incident=incident.to_dict(),
        )

    def _close_incident(self, event: dict[str, Any]) -> None:
        junction_id = str(event.get("junction_id", ""))
        incident = self._incidents.pop(junction_id, None)
        self._incident_until.pop(junction_id, None)
        if incident is None:
            return
        self._release_blocked_lanes(junction_id)
        self._event(
            f"Incident cleared at {junction_id}", level="info", junction_id=junction_id
        )

    def _apply_blockages(self, sim_time: float = 0.0) -> None:
        """Keep a blocked lane blocked, and clear incidents that expired."""
        now = datetime.now(IST)

        for junction_id, incident in list(self._incidents.items()):
            until = self._incident_until.get(junction_id)
            expired = (until is not None and sim_time >= until) or not incident.is_active(now)
            if expired:
                self._incidents.pop(junction_id, None)
                self._incident_until.pop(junction_id, None)
                self._release_blocked_lanes(junction_id)
                self._event(
                    f"Incident at {junction_id} expired",
                    level="info",
                    junction_id=junction_id,
                )
                continue

            if not self.adapter.is_running:
                continue

            for lane_id, owner in self._blocked_lanes.items():
                if owner != junction_id:
                    continue
                # A lane, not a movement, is what is physically blocked.
                # Pinning its vehicles is what makes the blockage real in
                # the simulator rather than a scoring assumption.
                self.adapter.hold_lane(lane_id, self._block_positions.get(lane_id))

    def _release_blocked_lanes(self, junction_id: str) -> None:
        for lane_id in [
            lane
            for lane, owner in self._blocked_lanes.items()
            if owner == junction_id
        ]:
            if self.adapter.is_running:
                self.adapter.release_lane(lane_id)
            self._blocked_lanes.pop(lane_id, None)
            self._block_positions.pop(lane_id, None)

    # -- weather ------------------------------------------------------------

    def _update_weather(self, sim_time: float) -> None:
        """Apply the latest weather when it changes; publish it every cycle."""
        if self.weather is None:
            return
        state = self.weather.current()
        if state.version != self._weather_version:
            self._weather_version = state.version
            reading, effect = state.reading, state.effect
            applied = 0
            if self.adapter.is_running and self.settings.weather.get(
                "apply_to_simulation", True
            ):
                applied = self.adapter.apply_weather(effect, ALL_VEHICLE_TYPES)
                mix = self._apply_weather_mix(effect)
            else:
                mix = None
            record = {
                "sim_time": round(sim_time, 1),
                "origin": reading.origin,
                "provider": reading.provider,
                "observed_at": reading.observed_at,
                "condition": reading.condition,
                "reading": reading.to_dict(),
                "effect": effect.to_dict(),
                "vehicle_types_updated": applied,
                "vehicle_mix": mix,
            }
            self._weather_applied.append(record)
            source = {
                "live": "live, Open-Meteo",
                "cache": "cached live reading",
                "profile": reading.provider,
                "off": "weather off",
            }.get(reading.origin, reading.origin)
            from simulation.weather import headline

            self._event(
                f"Weather ({source}, {reading.location}): {headline(reading)} -> "
                f"{effect.summary()}",
                level="warning" if effect.severity >= 0.05 else "info",
                weather=record,
            )
            if self.logger is not None:
                self.logger.write_record({"type": "weather", **record})
        self.store.set_weather(self.weather.describe())

    def _apply_weather_mix(self, effect) -> dict[str, float] | None:
        """Shift the arriving vehicle mix with the weather (report 3.4.2).

        Scripted demand only: under live traffic the estimator already sets
        the mix from the hour and the weather.
        """
        if self.live is not None or self.scenario is None or not self.scenario.vehicle_mix:
            return None
        engine = getattr(self.adapter, "engine", None)
        if engine is None:
            return None
        from simulation.weather import weather_mix

        mix = weather_mix(self.scenario.vehicle_mix, float(getattr(effect, "severity", 0.0) or 0.0))
        engine.set_vehicle_mix(mix)
        return {kind: round(share, 3) for kind, share in mix.items()}

    # -- random anomalies --------------------------------------------------

    def _weather_severity(self) -> float:
        if self.weather is None:
            return 0.0
        return float(self.weather.current().effect.severity)

    def _run_anomalies(self, sim_time: float) -> None:
        if self.anomaly_generator is not None:
            started = self.anomaly_generator.poll(
                sim_time,
                severity=self._weather_severity(),
                active=self._anomalies,
                busy_junctions=self._incidents.keys(),
            )
            for anomaly in started:
                self._start_anomaly(anomaly, sim_time)

        step = float(self.settings.simulation.get("step_length_s", 1.0))
        still_active: list[Anomaly] = []
        for anomaly in self._anomalies:
            if not anomaly.active(sim_time):
                self._event(
                    f"Anomaly {anomaly.anomaly_id} over: {anomaly.describe()}",
                    level="info",
                    junction_id=anomaly.junction_id,
                    anomaly_id=anomaly.anomaly_id,
                )
                continue
            still_active.append(anomaly)
            if anomaly.kind == "demand_surge":
                self._feed_surge(anomaly, step)
        self._anomalies = still_active
        self.store.set_anomalies(tuple(item.to_dict() for item in still_active))

    def _start_anomaly(self, anomaly: Anomaly, sim_time: float) -> None:
        self._anomaly_counts[anomaly.kind] = self._anomaly_counts.get(anomaly.kind, 0) + 1
        origin = "inferred from live traffic" if anomaly.detail.get("live") else "simulated"
        self._event(
            f"Anomaly {anomaly.anomaly_id} ({origin}): {anomaly.describe()}",
            level="warning",
            junction_id=anomaly.junction_id,
            anomaly=anomaly.to_dict(),
        )
        if self.logger is not None:
            self.logger.write_record({"type": "anomaly", **anomaly.to_dict()})

        if anomaly.kind in INCIDENT_FOR_ANOMALY:
            self._open_incident(
                INCIDENT_FOR_ANOMALY[anomaly.kind],
                {
                    "junction_id": anomaly.junction_id,
                    "approach": anomaly.approach,
                    "until_s": anomaly.end_s,
                    "lanes": anomaly.detail.get("lanes", "all"),
                    "note": f"[{anomaly.anomaly_id}] {anomaly.detail.get('note', '')}",
                    "to_stop_line_m": anomaly.detail.get("to_stop_line_m"),
                },
                sim_time,
            )
        elif anomaly.kind == "emergency_vehicle":
            self._dispatch_emergency(anomaly, sim_time)

        self._anomalies.append(anomaly)

    def _dispatch_emergency(self, anomaly: Anomaly, sim_time: float) -> None:
        detail = anomaly.detail
        vehicle_class = str(detail.get("vehicle_class", "ambulance"))
        vehicle_id = str(detail.get("vehicle_id", f"EMV_{anomaly.anomaly_id}"))
        edges = self._emergency_edges(anomaly)
        injected = False
        if self.adapter.is_running and edges:
            injected = self.adapter.inject_vehicle(
                vehicle_id, edges, f"emergency_{vehicle_class}"
            )
        if not injected:
            # No simulator (or the route was refused): report it by hand so
            # the agents still see a priority request on the right arms.
            self._manual_emergency(
                {
                    "label": vehicle_id,
                    "vehicle_class": vehicle_class,
                    "approach": anomaly.approach,
                    "via": [anomaly.junction_id] if anomaly.junction_id else [],
                },
                sim_time,
            )

    def _emergency_edges(self, anomaly: Anomaly) -> list[str]:
        generator = self._generator
        if generator is None:
            return []
        pattern = anomaly.detail.get("pattern")
        routes = dict(generator._corridor_routes())
        if pattern == "corridor_southbound":
            return list(routes.get("southbound", []))
        if pattern == "corridor_northbound":
            return list(routes.get("northbound", []))
        if anomaly.junction_id and anomaly.approach:
            edges = generator._route_edges(anomaly.junction_id, anomaly.approach, "straight")
            return list(edges or [])
        return []

    def _feed_surge(self, anomaly: Anomaly, step: float) -> None:
        if not self.adapter.is_running or self._generator is None:
            return
        rate = float(anomaly.detail.get("extra_veh_h", 0))
        arrivals = poisson_arrivals(self._surge_rng, rate, step)
        if not arrivals:
            return
        mix = (self.scenario.vehicle_mix if self.scenario else {}) or {"car": 1.0}
        turning = (self.scenario.turning if self.scenario else {}) or {"straight": 1.0}
        for _ in range(arrivals):
            turn = _weighted_choice(self._surge_rng, turning) or "straight"
            type_id = _weighted_choice(self._surge_rng, mix) or "car"
            if type_id not in VEHICLE_TYPES:
                type_id = "car"
            edges = self._generator._route_edges(
                str(anomaly.junction_id), str(anomaly.approach), turn
            )
            if not edges:
                continue
            self._surge_serial += 1
            self.adapter.inject_vehicle(
                f"surge_{anomaly.anomaly_id}_{self._surge_serial}",
                edges,
                type_id,
                route_id=f"surge_{anomaly.junction_id}_{anomaly.approach}_{turn}",
            )

    # -- GUI commands -----------------------------------------------------

    def _drain_commands(self) -> None:
        while True:
            try:
                command = self._commands.get_nowait()
            except queue.Empty:
                return
            try:
                self._handle_command(command)
            except Exception as error:  # noqa: BLE001 - a bad command is local
                LOGGER.warning("Command %s failed: %s", command.kind, error)

    def _handle_command(self, command: Command) -> None:
        payload = command.payload
        if command.kind == "noop":
            return

        if command.kind == "assign_camera":
            self._assign_camera_now(
                payload.get("junction_id"), source="operator"
            )
            return

        if command.kind == "incident":
            event = {
                "type": payload.get("type", "blockage"),
                "junction_id": payload.get("junction_id"),
                "approach": payload.get("approach"),
                "note": payload.get("note", ""),
            }
            duration = payload.get("duration_s")
            sim_time = self.store.snapshot().sim_time
            if duration is not None:
                event["until_s"] = sim_time + float(duration)
            self._open_incident(str(event["type"]), event, sim_time)
            return

        if command.kind == "clear_incident":
            junction_id = payload.get("junction_id")
            if junction_id:
                self._close_incident({"junction_id": junction_id})
            return

        if command.kind == "emergency":
            sim_time = self.store.snapshot().sim_time
            self._manual_emergency(
                {
                    "label": f"MANUAL_{int(sim_time)}",
                    "vehicle_class": payload.get("vehicle_class", "ambulance"),
                    "approach": payload.get("approach"),
                    "via": [payload.get("junction_id")],
                    "note": payload.get("note", ""),
                },
                sim_time,
            )
            return

        if command.kind == "anomaly":
            sim_time = self.store.snapshot().sim_time
            if self.anomaly_generator is not None:
                generator = self.anomaly_generator
            else:
                # A one-off injection does not switch random anomalies on.
                if self._manual_generator is None:
                    self._manual_generator = self._new_anomaly_generator(
                        self._anomaly_config()
                    )
                    self._manual_generator.prefix = "M"
                generator = self._manual_generator
            anomaly = generator.force(
                str(payload.get("kind", "accident")),
                sim_time,
                severity=self._weather_severity(),
                junction_id=payload.get("junction_id") or None,
                approach=payload.get("approach") or None,
                busy_junctions=self._incidents.keys(),
            )
            if anomaly is not None:
                anomaly.detail["operator"] = True
                self._start_anomaly(anomaly, sim_time)
            return

        if command.kind == "anomalies":
            enabled = bool(payload.get("enabled"))
            if enabled and self.anomaly_generator is None:
                self.anomaly_generator = self._new_anomaly_generator(self._anomaly_config())
            elif not enabled:
                self.anomaly_generator = None
            self._event(
                f"Random anomalies {'enabled' if enabled else 'disabled'} by the operator",
                level="info",
            )
            return


        LOGGER.debug("Ignoring unknown command %r", command.kind)

    # -- metrics and publishing -------------------------------------------

    def _record_queue_stats(
        self, junction_id: str, observation: JunctionObservation
    ) -> None:
        if self.logger is None:
            return
        self.logger.update_junction_stats(
            junction_id,
            queue=observation.total_queue(),
            vehicles=observation.total_vehicles(),
        )

    def _publish_metrics(self, sim_time: float, snapshot) -> None:
        totals = {"queued": 0, "vehicles": 0}
        for state in self.store.snapshot().junctions.values():
            observation = state.observation
            if observation is None:
                continue
            totals["queued"] += observation.total_queue()
            totals["vehicles"] += observation.total_vehicles()

        metrics: dict[str, Any] = {
            "sim_time": round(sim_time, 1),
            "scenario": self.scenario.id if self.scenario else "",
            "mode": self.mode,
            "queued_total": totals["queued"],
            "vehicles_on_approaches": totals["vehicles"],
            "vehicles_in_network": (
                snapshot.vehicles_in_network if snapshot else 0
            ),
            "inserted": self.adapter.inserted_count,
            "arrived": self.adapter.arrived_count,
            "decisions": self._decisions_logged,
            "actuations": self._actuations,
            "coordination_influences": len(self.coordinator.events),
            "nodes_online": len(self.gateway.online_nodes()),
            "nodes_simulated": len(self.gateway.simulated_nodes()),
            "node_mode": getattr(self.gateway, "mode", "off"),
            "camera_available": self.store.snapshot().camera.available,
            "anomalies_active": len(self._anomalies),
            "anomalies_total": sum(self._anomaly_counts.values()),
            "incidents_active": len(self._incidents),
            "pacing_s": float(self.options.pacing_s or 0.0),
            "traffic_mode": self.traffic_mode(),
        }
        if self.live is not None and self.live.state is not None:
            metrics["live_probes"] = self.live.state.live_probes
            metrics["live_total"] = len(self.live.probes)
        clock = self.demand.start_clock if self.demand is not None else None
        if clock:
            hours, minutes = (int(part) for part in clock.split(":"))
            total = int(hours * 3600 + minutes * 60 + sim_time) % 86400
            metrics["clock"] = f"{total // 3600:02d}:{(total % 3600) // 60:02d}"
        if self.weather is not None:
            state = self.weather.current()
            metrics["weather"] = state.reading.condition
            metrics["weather_origin"] = state.reading.origin
            metrics["weather_capacity"] = round(state.effect.capacity_factor, 3)
        if snapshot is not None:
            metrics["collisions"] = self.adapter.collision_count()
            metrics["teleports"] = self.adapter.teleport_count()

        self.store.set_metrics(metrics)

        if self.logger is not None and int(sim_time) % 60 == 0:
            self.logger.write_record(
                {"type": "metrics", "sim_time": round(sim_time, 1), **metrics}
            )

    # -- finishing --------------------------------------------------------

    def _publish_stopped_state(self) -> None:
        """After a run, the windows show what the street shows: all red.

        Without this the store keeps the last running state, and the
        dashboard and map go on showing greens and countdowns that no
        longer exist (the boards and the simulator are already all-red).
        """
        for junction in self.settings.junctions:
            agent = self.agents.get(junction.id)
            self.store.set_signal(
                junction.id,
                {direction: "RED" for direction in junction.directions()},
                agent.all_red_state() if agent is not None else "",
                "all red",
                remaining_s=0.0,
                green_remaining_s=0.0,
            )
        corridor = dict(self.store.snapshot().corridor or {})
        corridor["cycle"] = {
            junction_id: {"policy": "-", "mode": "-", "direction": None, "last_event": "STOPPED"}
            for junction_id in self.settings.junctions.ids
        }
        corridor["platoons"] = []
        spill = dict(corridor.get("spillback") or {})
        spill["active"] = []
        corridor["spillback"] = spill
        self.store.set_corridor(corridor)

    def _emergency_summary(self) -> dict[str, Any]:
        """Emergency-vehicle corridor traversal (report Table 5.7)."""
        trips = self.adapter.emergency_trips() if hasattr(self.adapter, "emergency_trips") else []
        if not trips:
            return {"count": 0, "trips": []}
        return {
            "count": len(trips),
            "mean_travel_time_s": round(sum(t["travel_time_s"] for t in trips) / len(trips), 1),
            "mean_wait_s": round(sum(t["wait_s"] for t in trips) / len(trips), 1),
            "mean_stops": round(sum(t["stops"] for t in trips) / len(trips), 2),
            "zero_stop_share": round(sum(1 for t in trips if t["stops"] == 0) / len(trips), 3),
            "trips": trips,
        }

    def _finish(self, sim_time: float) -> None:
        self.store.set_running(False)

        # Read the counters that are only valid while the connection is up,
        # before it is closed.
        collisions = self.adapter.collision_count()
        teleports = self.adapter.teleport_count()
        passed_obstruction = self.adapter.passed_obstruction_count()
        inserted = self.adapter.inserted_count
        arrived = self.adapter.arrived_count

        if self.adapter.is_running:
            # Everything is still green: drop to all-red before the
            # simulator closes, so no run ends on a stale green.
            for junction in self.settings.junctions:
                try:
                    agent = self.agents.get(junction.id)
                    if agent is not None:
                        self.adapter.apply_state(
                            junction, agent.all_red_state(), agent.model.link_count
                        )
                except Exception:  # noqa: BLE001
                    continue
        self.adapter.close()
        self._publish_stopped_state()

        # Boards (and twins) go all-red before the gateway stops; once the
        # host is silent the firmware holds its fail-safe (all red by default).
        try:
            for junction in self.settings.junctions:
                self.gateway.send_all_red(junction.id)
            if self.gateway.online_nodes():
                time.sleep(0.5)
        except Exception:  # noqa: BLE001
            pass

        # The boards and twins now show all red: the store says so too.
        for junction in self.settings.junctions:
            node = self.gateway.status_for_junction(junction.id)
            if node is not None:
                self.store.set_node(node)

        try:
            self.gateway.stop()
        except Exception as error:  # noqa: BLE001
            LOGGER.debug("Serial gateway did not stop cleanly: %s", error)

        if self.weather is not None:
            try:
                self.weather.stop()
            except Exception:  # noqa: BLE001
                pass

        live_summary = self.live.summary() if self.live is not None else None
        if self.live is not None:
            try:
                self.live.stop()
            except Exception:  # noqa: BLE001
                pass

        if self.camera_view is not None:
            try:
                self.camera_view.stop()
            except Exception:  # noqa: BLE001
                pass
        if self.pipeline is not None:
            try:
                self.pipeline.stop()
            except Exception as error:  # noqa: BLE001
                LOGGER.debug("Camera pipeline did not stop cleanly: %s", error)

        summary_extra: dict[str, Any] = {
            "hardware": self.gateway.summary(),
            "camera": {
                **self.store.snapshot().camera.to_dict(),
                "vehicles_inserted": self.camera_bridge.inserted,
            },
            "coordination": {
                "influences": len(self.coordinator.events),
            },
            "demand": self.demand.to_dict() if self.demand else {},
            "seed": self.run_seed,
            "trips": self.adapter.trip_statistics(),
            "emergency_trips": self._emergency_summary(),
            "spillback": self.spillback.summary(),
            "concept_change": self.concept.summary(),
            "policy": {
                "name": self.control_policy,
                "cycle": dict(self.settings.control.get("cycle") or {}) if self.control_policy == "anticlockwise" else None,
            },
            "traffic": {"mode": self.traffic_mode(), "live": live_summary},
            "weather": {
                "mode": self.weather.mode if self.weather else "none",
                "applied": list(self._weather_applied),
            },
            "anomalies": {
                "enabled": self.anomaly_generator is not None,
                "counts": dict(self._anomaly_counts),
                "generated": [
                    item.to_dict()
                    for item in (
                        self.anomaly_generator.generated if self.anomaly_generator else []
                    )
                ],
            },
            "inserted": inserted,
            "arrived": arrived,
            "collisions": collisions,
            "teleports": teleports,
            "passed_obstruction": passed_obstruction,
            "actuations": self._actuations,
        }

        if self.logger is not None:
            # Set the scalar fields on the summary itself, so the object the
            # caller reads afterwards matches the file on disk.
            self.logger.summary.simulated_duration_s = round(sim_time, 1)
            self.logger.summary.hardware = summary_extra["hardware"]
            path = self.logger.write_summary(**summary_extra)
            self.logger.close()
            if path is not None:
                LOGGER.info("Run summary written to %s", path)

        # "stopped" would hide that this run never had a simulator at all,
        # which is the state with no network file.  The dashboard shows this
        # string, so it must stay accurate after the run ends.
        self.store.set_simulator_status(
            "stopped" if self.adapter.was_available else "unavailable"
        )
        self.store.set_status_line(
            f"finished at {sim_time:.0f} s"
        )
        self._event(
            f"Run finished after {sim_time:.0f} simulated seconds", "info"
        )

    # -- small helpers ----------------------------------------------------

    def _event(
        self,
        message: str,
        level: str = "info",
        junction_id: str | None = None,
        **extra: Any,
    ) -> None:
        self.store.add_event(message, level=level, junction_id=junction_id, **extra)
        if self.logger is not None:
            self.logger.write_event(
                message, level=level, junction_id=junction_id, **extra
            )



def _weighted_choice(rng, weights: dict[str, float]) -> str | None:
    items = [(key, float(value)) for key, value in weights.items() if float(value) > 0]
    if not items:
        return None
    total = sum(value for _, value in items)
    pick = rng.uniform(0, total)
    for key, value in items:
        pick -= value
        if pick <= 0:
            return key
    return items[-1][0]
