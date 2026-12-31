"""Configuration loading for AEMTIS.

Every configuration file is optional at runtime.  A missing or malformed
file produces a usable default and a warning, never a crash: the whole
point of the software-only mode is that the application starts and runs
with nothing plugged in.

Typical use::

    from controller.settings import Settings

    settings = Settings.load()
    settings.junctions.by_id("J6").display_name   # 'Jhansi Rani Square'
"""

from __future__ import annotations

import copy
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:  # PyYAML is present in the development environment but is optional.
    import yaml
except ImportError:  # pragma: no cover - exercised only without PyYAML
    yaml = None

LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"

DIRECTIONS = ("NORTH", "EAST", "SOUTH", "WEST")

#: Control modes, in increasing order of what each one looks at.
CONTROL_MODES = ("fixed", "adaptive", "coordinated", "predictive")
#: The mode used when neither the configuration nor the command line says.
DEFAULT_MODE = "predictive"


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _read_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML file, returning an empty mapping if it cannot be used."""
    if yaml is None:
        LOGGER.warning(
            "PyYAML is not installed; using built-in defaults instead of %s",
            path,
        )
        return {}
    if not path.exists():
        LOGGER.info("Configuration file %s not found; using defaults", path)
        return {}

    try:
        with path.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle)
    except (OSError, ValueError) as error:
        LOGGER.warning("Could not read %s (%s); using defaults", path, error)
        return {}

    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        LOGGER.warning("%s does not contain a mapping; using defaults", path)
        return {}
    return loaded


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively overlay ``override`` onto ``base`` without mutating it."""
    result = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if (
            key in result
            and isinstance(result[key], dict)
            and isinstance(value, dict)
        ):
            result[key] = _merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _env_override(key: str, default: Any) -> Any:
    """Allow an environment variable to override a configuration value.

    Useful for CI and for running the demo from a different checkout
    without editing YAML.
    """
    raw = os.environ.get(key)
    if raw is None:
        return default
    if isinstance(default, bool):
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    if isinstance(default, int) and not isinstance(default, bool):
        try:
            return int(raw)
        except ValueError:
            LOGGER.warning("Ignoring %s=%r (not an integer)", key, raw)
            return default
    if isinstance(default, float):
        try:
            return float(raw)
        except ValueError:
            LOGGER.warning("Ignoring %s=%r (not a number)", key, raw)
            return default
    return raw


# ---------------------------------------------------------------------------
# Junction registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ApproachConfig:
    """One approach arm of one junction."""

    direction: str
    lanes: tuple[str, ...]
    role: str = "side_arm"
    description: str = ""


@dataclass(frozen=True)
class NeighbourConfig:
    """A neighbouring junction reachable from this one along the corridor."""

    junction_id: str
    via_approach: str
    exit_edge: str
    link_length_m: float


@dataclass(frozen=True)
class TimingConfig:
    """Green-time bounds for one junction, in seconds."""

    min_green_s: float = 8.0
    max_green_s: float = 45.0
    default_green_s: float = 25.0
    yellow_s: float = 3.0
    all_red_s: float = 1.0
    starvation_threshold_s: float = 120.0
    starvation_bonus: float = 40.0
    extension_step_s: float = 5.0


@dataclass(frozen=True)
class JunctionConfig:
    """Everything the controller needs to know about one junction."""

    id: str
    display_name: str
    short_name: str
    node_id: str
    #: The signal controller's ID in the network (the junction ID here).
    tls_id: str
    approaches: dict[str, ApproachConfig]
    neighbours: dict[str, NeighbourConfig]
    timing: TimingConfig
    camera_eligible: bool = True
    latitude: float | None = None
    longitude: float | None = None
    osm_node_id: int | None = None

    def lanes_for(self, direction: str) -> tuple[str, ...]:
        approach = self.approaches.get(direction)
        return approach.lanes if approach else ()


    def directions(self) -> tuple[str, ...]:
        """Approach directions in the canonical NORTH/EAST/SOUTH/WEST order."""
        return tuple(
            direction
            for direction in DIRECTIONS
            if direction in self.approaches
        )


class JunctionRegistry:
    """Lookup helper over the configured junctions."""

    def __init__(self, junctions: list[JunctionConfig]):
        self._junctions = {junction.id: junction for junction in junctions}
        self._order = [junction.id for junction in junctions]

    def __iter__(self):
        for junction_id in self._order:
            yield self._junctions[junction_id]

    def __len__(self) -> int:
        return len(self._junctions)

    def __contains__(self, junction_id: object) -> bool:
        return junction_id in self._junctions

    @property
    def ids(self) -> list[str]:
        return list(self._order)

    def by_id(self, junction_id: str) -> JunctionConfig:
        try:
            return self._junctions[junction_id]
        except KeyError:
            raise KeyError(
                f"Unknown junction {junction_id!r}; "
                f"configured junctions are {self._order}"
            ) from None



    def neighbour_of(self, junction_id: str) -> list[str]:
        return list(self.by_id(junction_id).neighbours)


# ---------------------------------------------------------------------------
# Serial configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SerialDefaults:
    baud_rate: int = 9600
    open_settle_s: float = 2.0
    ack_timeout_s: float = 1.0
    max_retries: int = 2
    reconnect_delay_s: float = 5.0
    max_reconnect_attempts: int = 5
    min_command_interval_s: float = 0.05
    line_ending: str = "\n"
    encoding: str = "ascii"
    #: Seconds of silence after which the host re-sends the current state.
    #: Must stay well under the sketch's 15 s LINK_TIMEOUT_MS, or a long
    #: green would drop the board into its fail-safe.
    keepalive_s: float = 5.0
    #: The sketch's fail-safe on a lost link: ``all_red`` (default, as in
    #: the report) or ``flashing_amber``.  Must match FAILSAFE_FLASHING_AMBER
    #: in the sketch, so the software twin shows what the board would.
    failsafe: str = "all_red"
    #: In ``auto`` mode, seconds between attempts to find a board that is
    #: not there yet.  The junction runs on its software twin meanwhile.
    rescan_interval_s: float = 10.0
    #: Consecutive unacknowledged commands before a board is treated as
    #: lost and its junction falls back to the software twin.
    max_missed_acks: int = 3


#: How the gateway treats the boards.
#:
#: ``auto``       try each board; a junction whose board is absent runs on
#:                its software twin, and switches to the board when it appears.
#: ``hardware``   boards only; a missing board is reported offline.
#: ``simulated``  software twins only; no port is ever opened.
#: ``off``        no signal-node output at all.
SERIAL_MODES = ("auto", "hardware", "simulated", "off")


def normalise_serial_mode(mode: Any) -> str:
    value = str(mode or "auto").strip().lower()
    aliases = {
        "sim": "simulated",
        "simulation": "simulated",
        "software": "simulated",
        "hw": "hardware",
        "real": "hardware",
        "none": "off",
        "disabled": "off",
    }
    value = aliases.get(value, value)
    if value not in SERIAL_MODES:
        LOGGER.warning(
            "Unknown serial mode %r; using 'auto'. Valid modes: %s",
            mode,
            ", ".join(SERIAL_MODES),
        )
        return "auto"
    return value


@dataclass(frozen=True)
class NodeConfig:
    """One physical signal node, i.e. one Arduino board."""

    node_id: str
    junction_id: str
    port: str
    baud_rate: int
    description: str = ""
    pin_map: dict[str, dict[str, int]] = field(default_factory=dict)
    open_settle_s: float = 2.0
    ack_timeout_s: float = 1.0
    max_retries: int = 2
    reconnect_delay_s: float = 5.0
    max_reconnect_attempts: int = 5
    min_command_interval_s: float = 0.05
    keepalive_s: float = 5.0
    rescan_interval_s: float = 10.0
    max_missed_acks: int = 3
    failsafe: str = "all_red"

    @property
    def auto_port(self) -> bool:
        """True when the board's port should be found by probing."""
        return self.port.strip().lower() in {"auto", "*"}

    @property
    def is_url(self) -> bool:
        """True for a pyserial URL channel, e.g. ``socket://host:port``."""
        return "://" in self.port


class SerialRegistry:
    def __init__(
        self,
        enabled: bool,
        defaults: SerialDefaults,
        nodes: list[NodeConfig],
        protocol: dict[str, Any],
        warn_on_offline: bool = False,
        mode: str = "auto",
        exclude_ports: tuple[str, ...] = (),
    ):
        self.enabled = enabled
        #: Ports auto-discovery must never open (another device, such as the
        #: ESP32-CAM, that a port open would reset).  Matched against the
        #: port name (COM16) or any part of its USB id (SER=6).
        self.exclude_ports = tuple(str(p).strip() for p in exclude_ports if str(p).strip())
        self.mode = normalise_serial_mode(mode)
        self.defaults = defaults
        self.protocol = protocol
        self.warn_on_offline = warn_on_offline
        self._nodes = {node.node_id: node for node in nodes}
        self._order = [node.node_id for node in nodes]

    def __iter__(self):
        for node_id in self._order:
            yield self._nodes[node_id]

    def __len__(self) -> int:
        return len(self._nodes)


    def by_node_id(self, node_id: str) -> NodeConfig | None:
        return self._nodes.get(node_id)

    @property
    def node_ids(self) -> list[str]:
        return list(self._order)

    @property
    def effective_mode(self) -> str:
        """The mode actually in force: ``off`` whenever ``enabled`` is false."""
        return self.mode if self.enabled else "off"


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Scenario:
    """A demand profile plus optional injected events."""

    id: str
    name: str
    description: str
    duration_s: float
    demand: dict[str, dict[str, float]]
    turning: dict[str, float]
    vehicle_mix: dict[str, float]
    events: list[dict[str, Any]]
    seed: int
    source_path: Path | None = None
    #: Weather for this scenario: a profile name, ``live``, or None for the
    #: application default.
    weather: str | None = None
    #: Random-anomaly settings for this scenario, merged over the
    #: application's ``anomalies`` block.  None leaves the default.
    anomalies: dict[str, Any] | None = None
    #: Time-varying demand, e.g. ``{type: diurnal, start: now}``.
    demand_profile: dict[str, Any] | None = None
    #: True for a scenario meant to be watched at wall-clock speed.
    realtime: bool = False
    #: Where arrivals come from: ``scenario`` (the demand block) or
    #: ``live`` (live traffic data, with the demand block as the prior).
    traffic: str = "scenario"

    def rate(self, junction_id: str, direction: str) -> float:
        return float(
            self.demand.get(junction_id, {}).get(direction, 0.0)
        )


def load_scenario(path: Path) -> Scenario:
    raw = _read_yaml(path)
    if not raw:
        raise ValueError(f"Scenario file {path} is missing or empty")

    for required in ("id", "duration_s"):
        if required not in raw:
            raise ValueError(
                f"Scenario {path.name} is missing required field {required!r}"
            )

    return Scenario(
        id=str(raw["id"]),
        name=str(raw.get("name", raw["id"])),
        description=str(raw.get("description", "")).strip(),
        duration_s=float(raw["duration_s"]),
        demand={
            junction: {
                str(direction): float(rate)
                for direction, rate in (arms or {}).items()
            }
            for junction, arms in (raw.get("demand") or {}).items()
        },
        turning={
            str(turn): float(share)
            for turn, share in (raw.get("turning") or {}).items()
        },
        vehicle_mix={
            str(kind): float(share)
            for kind, share in (raw.get("vehicle_mix") or {}).items()
        },
        events=list(raw.get("events") or []),
        seed=int(raw.get("seed", 0)),
        source_path=path,
        weather=(str(raw["weather"]).strip().lower() if raw.get("weather") else None),
        anomalies=(dict(raw["anomalies"]) if isinstance(raw.get("anomalies"), dict) else None),
        demand_profile=(
            dict(raw["demand_profile"])
            if isinstance(raw.get("demand_profile"), dict)
            else None
        ),
        realtime=bool(raw.get("realtime", False)),
        traffic=str(raw.get("traffic", "scenario")).strip().lower(),
    )


def discover_scenarios(directory: Path | None = None) -> dict[str, Scenario]:
    """Load every scenario file, skipping any that fail to parse."""
    directory = directory or (CONFIG_DIR / "scenarios")
    scenarios: dict[str, Scenario] = {}
    if not directory.exists():
        LOGGER.info("Scenario directory %s not found", directory)
        return scenarios

    for path in sorted(directory.glob("*.yaml")):
        try:
            scenario = load_scenario(path)
        except (ValueError, TypeError) as error:
            LOGGER.warning("Skipping scenario %s: %s", path.name, error)
            continue
        if scenario.id in scenarios:
            LOGGER.warning(
                "Duplicate scenario id %r in %s; keeping the first",
                scenario.id,
                path.name,
            )
            continue
        scenarios[scenario.id] = scenario

    # S1, S2, ..., S9, S10, ...: numeric order, so S1 (balanced) comes first
    # everywhere -- in the dashboard's list and its default, and in tables.
    return dict(sorted(scenarios.items(), key=lambda item: scenario_sort_key(item[0])))


def scenario_sort_key(scenario_id: str) -> tuple:
    """Natural order for ids like S1, S2, S10."""
    import re as _re

    match = _re.match(r"([A-Za-z]*)(\d+)(.*)", scenario_id)
    if match is None:
        return (scenario_id, 0, "")
    return (match.group(1), int(match.group(2)), match.group(3))


# ---------------------------------------------------------------------------
# Whole-application settings
# ---------------------------------------------------------------------------


class Settings:
    """Everything loaded from ``config/``, in one object."""

    def __init__(
        self,
        junctions: JunctionRegistry,
        serial: SerialRegistry,
        application: dict[str, Any],
        scenarios: dict[str, Scenario],
        root: Path = PROJECT_ROOT,
    ):
        self.junctions = junctions
        self.serial = serial
        self.application = application
        self.scenarios = scenarios
        self.root = root

    # -- convenience accessors ------------------------------------------

    @property
    def simulation(self) -> dict[str, Any]:
        return self.application.get("simulation", {})

    @property
    def control(self) -> dict[str, Any]:
        return self.application.get("control", {})

    @property
    def vision(self) -> dict[str, Any]:
        return self.application.get("vision", {})

    @property
    def logging_config(self) -> dict[str, Any]:
        return self.application.get("logging", {})

    @property
    def gui(self) -> dict[str, Any]:
        return self.application.get("gui", {})

    @property
    def weather(self) -> dict[str, Any]:
        return self.application.get("weather", {})

    @property
    def anomalies(self) -> dict[str, Any]:
        return self.application.get("anomalies", {})

    def corridor_centre(self) -> tuple[float, float] | None:
        """Mean latitude/longitude of the configured junctions."""
        points = [
            (float(junction.latitude), float(junction.longitude))
            for junction in self.junctions
            if junction.latitude is not None and junction.longitude is not None
        ]
        if not points:
            return None
        return (
            sum(point[0] for point in points) / len(points),
            sum(point[1] for point in points) / len(points),
        )

    def network_file(self) -> Path:
        """``simulation/network/corridor.json``: geometry, links, signal plans."""
        raw = self.junctions_network.get("file") or "simulation/network/corridor.json"
        path = Path(str(raw))
        return path if path.is_absolute() else self.root / path

    @property
    def junctions_network(self) -> dict[str, Any]:
        return self.application.get("network", {})

    def link_table_path(self) -> Path | None:
        """The network file, which also carries the link table."""
        return self.network_file()

    def run_directory(self) -> Path:
        raw = self.logging_config.get("directory", "data/runs")
        path = Path(raw)
        return path if path.is_absolute() else self.root / path

    # -- loading ---------------------------------------------------------

    @classmethod
    def load(cls, config_dir: Path | None = None) -> "Settings":
        config_dir = config_dir or CONFIG_DIR

        junction_raw = _read_yaml(config_dir / "junctions.yaml")
        serial_raw = _read_yaml(config_dir / "serial.yaml")
        app_raw = _read_yaml(config_dir / "application.yaml")

        junctions = _build_junction_registry(junction_raw)
        serial = _build_serial_registry(serial_raw)

        application = _merge(_DEFAULT_APPLICATION, app_raw)
        # Junction and network metadata travel with the application block so
        # that a single object answers "where is the net file".
        application["network"] = junction_raw.get("network", {})

        scenarios = discover_scenarios(config_dir / "scenarios")

        settings = cls(
            junctions=junctions,
            serial=serial,
            application=application,
            scenarios=scenarios,
        )
        settings._apply_environment_overrides()
        _validate_cross_references(settings)
        return settings

    def _apply_environment_overrides(self) -> None:
        serial_enabled = _env_override(
            "AEMTIS_SERIAL_ENABLED", self.serial.enabled
        )
        if serial_enabled != self.serial.enabled:
            LOGGER.info(
                "Serial hardware %s by AEMTIS_SERIAL_ENABLED",
                "enabled" if serial_enabled else "disabled",
            )
            self.serial.enabled = bool(serial_enabled)

        serial_mode = os.environ.get("AEMTIS_SERIAL_MODE")
        if serial_mode:
            self.serial.mode = normalise_serial_mode(serial_mode)
            LOGGER.info("Serial mode %s set by AEMTIS_SERIAL_MODE", self.serial.mode)

        weather = self.application.setdefault("weather", {})
        weather_mode = os.environ.get("AEMTIS_WEATHER")
        if weather_mode:
            weather["mode"] = weather_mode.strip().lower()

        control = self.application.setdefault("control", {})
        control["mode"] = _env_override(
            "AEMTIS_CONTROL_MODE", control.get("mode", DEFAULT_MODE)
        )
        control["policy"] = _env_override(
            "AEMTIS_CONTROL_POLICY", control.get("policy", "anticlockwise")
        )
        logging_config = self.application.setdefault("logging", {})
        logging_config["level"] = _env_override(
            "AEMTIS_LOG_LEVEL", logging_config.get("level", "INFO")
        )
        # Where run archives and the run index go (overrides logging.directory
        # and logging.database, e.g. to keep trial runs out of data/runs).
        if os.environ.get("AEMTIS_RUN_DIR"):
            logging_config["directory"] = os.environ["AEMTIS_RUN_DIR"]
        if os.environ.get("AEMTIS_RUN_DB"):
            logging_config["database"] = os.environ["AEMTIS_RUN_DB"]


def _build_junction_registry(raw: dict[str, Any]) -> JunctionRegistry:
    defaults = raw.get("timing_defaults") or {}

    junctions: list[JunctionConfig] = []
    for entry in raw.get("junctions") or []:
        junction_id = str(entry.get("id", "")).strip()
        if not junction_id:
            LOGGER.warning("Skipping a junction entry with no id")
            continue

        approaches: dict[str, ApproachConfig] = {}
        for direction, arm in (entry.get("approaches") or {}).items():
            direction_upper = str(direction).upper()
            approaches[direction_upper] = ApproachConfig(
                direction=direction_upper,
                lanes=tuple(arm.get("lanes") or ()),
                role=str(arm.get("role", "side_arm")),
                description=str(arm.get("description", "")),
            )

        neighbours: dict[str, NeighbourConfig] = {}
        for neighbour_id, detail in (entry.get("neighbours") or {}).items():
            neighbours[str(neighbour_id)] = NeighbourConfig(
                junction_id=str(neighbour_id),
                via_approach=str(detail.get("via_approach", "")).upper(),
                exit_edge=str(detail.get("exit_edge", "")),
                link_length_m=float(detail.get("link_length_m", 0.0)),
            )

        timing_raw = _merge(defaults, entry.get("timing") or {})
        timing = TimingConfig(
            min_green_s=float(timing_raw.get("min_green_s", 8.0)),
            max_green_s=float(timing_raw.get("max_green_s", 45.0)),
            default_green_s=float(timing_raw.get("default_green_s", 25.0)),
            yellow_s=float(timing_raw.get("yellow_s", 3.0)),
            all_red_s=float(timing_raw.get("all_red_s", 1.0)),
            starvation_threshold_s=float(
                timing_raw.get("starvation_threshold_s", 120.0)
            ),
            starvation_bonus=float(
                timing_raw.get("starvation_bonus", 40.0)
            ),
            extension_step_s=float(
                timing_raw.get("extension_step_s", 5.0)
            ),
        )

        osm = entry.get("osm") or {}
        junctions.append(
            JunctionConfig(
                id=junction_id,
                display_name=str(entry.get("display_name", junction_id)),
                short_name=str(entry.get("short_name", junction_id)),
                node_id=str(entry.get("node_id", "")),
                tls_id=str(entry.get("tls_id", entry.get("tls_id", junction_id))),
                approaches=approaches,
                neighbours=neighbours,
                timing=timing,
                camera_eligible=bool(entry.get("camera_eligible", True)),
                latitude=(
                    float(osm["latitude"]) if "latitude" in osm else None
                ),
                longitude=(
                    float(osm["longitude"]) if "longitude" in osm else None
                ),
                osm_node_id=(
                    int(osm["node_id"]) if "node_id" in osm else None
                ),
            )
        )

    if not junctions:
        LOGGER.warning(
            "No junctions configured; AEMTIS will start with zero junctions "
            "and the GUI will show an empty dashboard"
        )

    return JunctionRegistry(junctions)


def _build_serial_registry(raw: dict[str, Any]) -> SerialRegistry:
    defaults_raw = raw.get("defaults") or {}
    defaults = SerialDefaults(
        baud_rate=int(defaults_raw.get("baud_rate", 9600)),
        open_settle_s=float(defaults_raw.get("open_settle_s", 2.0)),
        ack_timeout_s=float(defaults_raw.get("ack_timeout_s", 1.0)),
        max_retries=int(defaults_raw.get("max_retries", 2)),
        reconnect_delay_s=float(defaults_raw.get("reconnect_delay_s", 5.0)),
        max_reconnect_attempts=int(
            defaults_raw.get("max_reconnect_attempts", 5)
        ),
        min_command_interval_s=float(
            defaults_raw.get("min_command_interval_s", 0.05)
        ),
        line_ending=str(defaults_raw.get("line_ending", "\n")),
        encoding=str(defaults_raw.get("encoding", "ascii")),
        keepalive_s=float(defaults_raw.get("keepalive_s", 5.0)),
        failsafe=str(defaults_raw.get("failsafe", "all_red")).lower(),
        rescan_interval_s=float(defaults_raw.get("rescan_interval_s", 10.0)),
        max_missed_acks=int(defaults_raw.get("max_missed_acks", 3)),
    )

    nodes: list[NodeConfig] = []
    for entry in raw.get("nodes") or []:
        node_id = str(entry.get("node_id", "")).strip()
        if not node_id:
            LOGGER.warning("Skipping a serial node entry with no node_id")
            continue
        nodes.append(
            NodeConfig(
                node_id=node_id,
                junction_id=str(entry.get("junction_id", "")),
                # Port may be overridden per node; falls back to the
                # default so a typo cannot leave a node with no port at all.
                port=str(entry.get("port", "")),
                baud_rate=int(
                    entry.get("baud_rate", defaults.baud_rate)
                ),
                description=str(entry.get("description", "")),
                pin_map={
                    str(direction).upper(): {
                        str(colour): int(number)
                        for colour, number in (pins or {}).items()
                    }
                    for direction, pins in (entry.get("pin_map") or {}).items()
                },
                open_settle_s=float(
                    entry.get("open_settle_s", defaults.open_settle_s)
                ),
                ack_timeout_s=float(
                    entry.get("ack_timeout_s", defaults.ack_timeout_s)
                ),
                max_retries=int(
                    entry.get("max_retries", defaults.max_retries)
                ),
                reconnect_delay_s=float(
                    entry.get("reconnect_delay_s", defaults.reconnect_delay_s)
                ),
                max_reconnect_attempts=int(
                    entry.get(
                        "max_reconnect_attempts",
                        defaults.max_reconnect_attempts,
                    )
                ),
                min_command_interval_s=float(
                    entry.get(
                        "min_command_interval_s",
                        defaults.min_command_interval_s,
                    )
                ),
                keepalive_s=float(entry.get("keepalive_s", defaults.keepalive_s)),
                failsafe=str(entry.get("failsafe", defaults.failsafe)).lower(),
                rescan_interval_s=float(
                    entry.get("rescan_interval_s", defaults.rescan_interval_s)
                ),
                max_missed_acks=int(
                    entry.get("max_missed_acks", defaults.max_missed_acks)
                ),
            )
        )

    return SerialRegistry(
        enabled=bool(raw.get("enabled", True)),
        defaults=defaults,
        nodes=nodes,
        protocol=raw.get("protocol") or {},
        warn_on_offline=bool(raw.get("warn_on_offline", False)),
        mode=str(raw.get("mode", "auto")),
        exclude_ports=tuple(raw.get("exclude_ports") or ()),
    )


def _validate_cross_references(settings: Settings) -> None:
    """Warn about configuration that would fail later, with a clear reason."""
    for junction in settings.junctions:
        if not junction.node_id:
            LOGGER.warning(
                "Junction %s has no node_id; its LEDs cannot be addressed",
                junction.id,
            )
            continue
        node = settings.serial.by_node_id(junction.node_id)
        if node is None:
            LOGGER.warning(
                "Junction %s refers to node %r which is not in "
                "config/serial.yaml; it will run in simulation only",
                junction.id,
                junction.node_id,
            )
        elif node.junction_id and node.junction_id != junction.id:
            LOGGER.warning(
                "Node %s is configured for junction %s but junction %s "
                "claims it; the serial file wins",
                node.node_id,
                node.junction_id,
                junction.id,
            )

        for neighbour_id in junction.neighbours:
            if neighbour_id not in settings.junctions:
                LOGGER.warning(
                    "Junction %s lists neighbour %s which is not configured",
                    junction.id,
                    neighbour_id,
                )

    for node in settings.serial:
        if not node.port:
            LOGGER.warning(
                "Node %s has no serial port configured; it will stay offline",
                node.node_id,
            )


# ---------------------------------------------------------------------------
# Defaults used when application.yaml is absent
# ---------------------------------------------------------------------------

_DEFAULT_APPLICATION: dict[str, Any] = {
    "simulation": {
        "step_length_s": 1.0,
        "engine_step_s": 0.5,
        "pacing_delay_s": 0.0,
        "random_seed_each_run": True,
    },
    "weather": {
        "mode": "live",
        "location": "corridor",
        "refresh_interval_s": 300,
        "timeout_s": 8,
        "fallback_profile": "clear",
        "cache_file": "data/weather_cache.json",
        "cache_max_age_s": 21600,
        "apply_to_simulation": True,
    },
    "live_traffic": {
        "providers": ["tomtom", "here", "mapbox"],
        "combine": "first",
        "interval_s": 600,
        "timeout_s": 10,
        "daily_limits": {"tomtom": 2400, "here": 1000, "mapbox": 3000},
        "cache_max_age_s": 1800,
        "entry_probe_distance_m": 300,
        "history_db": "data/live_traffic.db",
        "history_window_h": 3,
        "estimator": {},
        "anomalies": {"policy": "auto", "max_duration_s": 2700},
    },
    "anomalies": {
        "enabled": False,
        "mean_interval_s": 240,
        "start_after_s": 60,
        "max_active": 2,
        "weather_coupling": 2.0,
        "weights": {},
    },
    "control": {
        "mode": DEFAULT_MODE,
        # anticlockwise: the report's controller (default): one approach at
        # a time, N -> W -> S -> E, NORMAL/PRIORITY with theta/delta.
        # pressure: weighted-score policy over two-phase stages.
        "policy": "anticlockwise",
        "cycle": {
            "g_norm_s": 50, "g_min_s": 10, "g_max_s": 75, "g_prio_s": 25,
            "theta": 8, "delta": 5, "theta_down": 12, "lambda_spill": 1.0,
            "hold_step_s": 5, "starvation_s": 150, "skip_empty": True, "gap_out": False,
            "end_priority_on_discharge": False,
            "fixed_green_s": 25, "yellow_s": 3, "all_red_s": 2,
            "predict_horizon_s": 30, "early_green_lead_s": 10, "early_green_interrupts": True,
            "platoon_hold_min": 5, "platoon_hold_window_s": 15,
            "rule_early_green": True, "rule_platoon_hold": True, "rule_spillback_forecast": True,
            "order": ["NORTH", "WEST", "SOUTH", "EAST"],
        },
        "decision_interval_s": 1.0,
        "downstream_congestion_threshold": 0.75,
        "downstream_penalty": 0,
        "neighbour_queue_threshold": 16,
        "exit_block_weight": 0.5,
        "turn_exit_weight": 0.3,
    },
    "vision": {
        "enabled": True,
        "active_camera_junction": "",
        "process_interval_s": 0.5,
        "stream_url": "",
        "frame_timeout_s": 3.0,
        "warmup_s": 0.5,
        "frame_width": 640,
        "frame_height": 480,
        "reconnect_interval_s": 10.0,
        "max_consecutive_failures": 40,
        "camera_approach": "NORTH",
        "roi": {"x": 0.0, "y": 0.0, "width": 1.0, "height": 1.0},
        "confidence_threshold": 0.3,
        "model_path": "models/yolo11n.pt",
        "image_size": 1024,
        "tiles": 2,
        "tile_overlap": 0.25,
        "vehicle_classes": ["car", "motorcycle", "bus", "truck", "auto_rickshaw", "bicycle"],
        "capture": {"mode": "stream", "interval_s": 1.0},
        "controller": {"use_in_decisions": True, "insert_vehicles": True, "replace_demand": True},
        "view": {"enabled": True, "port": 8765, "fps": 10},
        "blend_weight": 0.5,
    },
    "logging": {
        "directory": "data/runs",
        "database": "data/aemtis_runs.db",
        "jsonl": True,
        "level": "INFO",
        "hardware_warnings": False,
    },
    "gui": {
        "refresh_ms": 500,
        "window_title": "AEMTIS",
        "geometry": "1500x950",
        "show_map": True,
        "explanation_history": 200,
    },
}
