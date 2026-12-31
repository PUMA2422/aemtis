"""AEMTIS entry point.

Three ways to start the system, all driving the same application:

``python main.py``
    Open the dashboard and wait for the operator to start a run.  The map
    window -- live traffic over the OpenStreetMap map of the corridor --
    opens beside it when the run starts.

``python main.py --headless --scenario S3 --mode coordinated``
    Run one scenario with no window, as fast as the machine allows.

``python main.py --headless --scenario S9``
    The live corridor: time-of-day traffic, live weather and random
    anomalies, at wall-clock speed.  Ctrl-C ends it cleanly.

``python main.py --check``
    Report what this machine can actually do -- network, serial ports,
    signal boards, live weather, map tiles, camera, scenario files -- and
    exit.

``python main.py --headless --scenario S9 --map``
    No dashboard, but the map window, so the traffic can be watched.

The application runs on a machine with no network connection, no camera
and no Arduino attached.  A junction whose board is missing runs on a software twin of the
board; a board that appears later takes over.  Each missing piece is
reported, and the rest of the system keeps working.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from controller.settings import CONTROL_MODES, DEFAULT_MODE, Settings  # noqa: E402
from controller.state_store import StateStore  # noqa: E402
from controller.telemetry import configure_logging  # noqa: E402

LOGGER = logging.getLogger("aemtis")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="AEMTIS: adaptive explainable traffic control for the "
        "Nagpur corridor.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="run without the dashboard (required on a machine with no display)",
    )
    parser.add_argument("--scenario", default="S1", help="scenario id, e.g. S1")
    parser.add_argument(
        "--mode",
        default=None,
        choices=list(CONTROL_MODES),
        help="control mode; defaults to the value in config/application.yaml",
    )
    parser.add_argument(
        "--duration", type=float, help="override the scenario duration, in seconds"
    )
    parser.add_argument(
        "--pacing",
        type=float,
        default=None,
        help="wall-clock seconds per simulated step (0 = as fast as possible)",
    )
    parser.add_argument(
        "--no-hardware",
        action="store_true",
        help="never open a serial port: every junction runs on its software "
        "twin (same as --nodes simulated)",
    )
    parser.add_argument(
        "--nodes",
        choices=["auto", "hardware", "simulated", "off"],
        default=None,
        help="signal-node mode for this run; defaults to config/serial.yaml "
        "(auto: boards where found, software twins elsewhere)",
    )
    parser.add_argument(
        "--weather",
        default=None,
        help="live, off, or a fixed profile: clear, haze, rain, heavy_rain, "
        "fog, storm (default: the scenario's, then config/application.yaml)",
    )
    anomalies = parser.add_mutually_exclusive_group()
    anomalies.add_argument(
        "--anomalies",
        dest="anomalies",
        action="store_true",
        default=None,
        help="generate random simulated anomalies (accidents, breakdowns, "
        "emergency vehicles, surges)",
    )
    anomalies.add_argument(
        "--no-anomalies",
        dest="anomalies",
        action="store_false",
        help="no random anomalies, even if the scenario enables them",
    )
    parser.add_argument(
        "--no-camera",
        action="store_true",
        help="force the camera off, overriding the vision block "
        "(it is already off by default)",
    )
    parser.add_argument(
        "--traffic",
        choices=["scenario", "live"],
        default=None,
        help="where arrivals come from: the scenario's demand, or live traffic "
        "data (default: the scenario's own setting; S10 is live)",
    )
    parser.add_argument(
        "--map",
        action="store_true",
        help="with --headless: open the map window to watch the traffic",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="random seed for the traffic (default: a fresh one each run; "
        "every run's seed is in its summary, so this replays it)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="report the environment and exit without running anything",
    )
    parser.add_argument(
        "--log-level", default=None, help="DEBUG, INFO, WARNING or ERROR"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    settings = Settings.load()
    level = args.log_level or str(settings.logging_config.get("level", "INFO"))
    configure_logging(level)

    if args.check:
        return _check(settings)

    mode = args.mode or str(settings.control.get("mode", DEFAULT_MODE))
    scenario = settings.scenarios.get(args.scenario)
    if scenario is None:
        available = ", ".join(settings.scenarios) or "none configured"
        print(
            f"Unknown scenario {args.scenario!r}. Available: {available}",
            file=sys.stderr,
        )
        return 2

    if not args.headless:
        return _run_gui(settings, args, mode)

    return _run_headless(settings, args, mode, scenario)


def _run_headless(settings: Settings, args, mode: str, scenario) -> int:
    from controller.application import Application, RunOptions

    store = StateStore()
    if args.pacing is not None:
        pacing = args.pacing
    else:
        # A live scenario is meant to be watched at wall-clock speed.
        pacing = 1.0 if scenario.realtime else 0.0
    options = RunOptions(
        scenario_id=args.scenario,
        mode=mode,
        duration_s=args.duration,
        use_hardware=not args.no_hardware,
        use_camera=not args.no_camera
        and bool(settings.vision.get("enabled", False)),
        pacing_s=pacing,
        seed=args.seed,
        traffic=args.traffic,
        serial_mode=args.nodes,
        weather=args.weather,
        anomalies=args.anomalies,
    )
    application = Application(settings, store, options=options)

    print(
        f"AEMTIS: scenario {scenario.id} ({scenario.name}), mode {mode}, "
        f"{args.duration or scenario.duration_s:.0f} simulated seconds"
        + (f", {pacing:g} s per step" if pacing else ", as fast as possible")
    )
    if pacing:
        print("Ctrl-C stops the run and writes the summary.")

    if args.map:
        try:
            from gui.map_view import run_with_map
        except ImportError as error:  # no PySide6
            def run_with_map(*_args, _error=error):  # noqa: E306
                print(f"The map window needs PySide6 ({_error}).", file=sys.stderr)
                return 2

        if pacing == 0.0:
            # Flat out is too fast to watch; default to real time.
            application.set_pacing(1.0)
        code = run_with_map(settings, store, application, scenario)
        if code != 0:
            print("The map window could not open; running without it.", file=sys.stderr)
            application.start(scenario, block=True)
        summary = application.apply_summary()
    else:
        try:
            application.start(scenario, block=True)
        except KeyboardInterrupt:
            print("\nInterrupted; writing the run summary.")
            application.stop("interrupted")
        finally:
            summary = application.apply_summary()

    if summary:
        directory = settings.run_directory() / str(summary.get("run_id", ""))
        print(f"Run artefacts: {directory}")
        print(
            f"  decisions {summary.get('decisions', 0)}, "
            f"inserted {summary.get('inserted', 0)}, "
            f"arrived {summary.get('arrived', 0)}, "
            f"collisions {summary.get('collisions', 0)}, "
            f"seed {summary.get('seed')}"
        )
    return 0


def _run_gui(settings: Settings, args, mode: str) -> int:
    try:
        from gui.dashboard import launch
    except ImportError as error:
        print(
            f"The dashboard needs PySide6 ({error}). Install it with\n"
            "    python -m pip install PySide6\n"
            "or run with --headless.",
            file=sys.stderr,
        )
        return 2

    store = StateStore()

    # The GUI starts the application itself when the operator presses
    # Start, so that choosing a scenario and a mode is possible first.
    exit_code = launch(settings, store)
    if exit_code != 0:
        print(
            "The dashboard could not open. Run with --headless instead.",
            file=sys.stderr,
        )
    return exit_code


def _check(settings: Settings) -> int:
    """Print what this machine can do.  Nothing is started."""
    from controller.serial_gateway import PYSERIAL_AVAILABLE, available_ports
    from vision.pipeline import describe_vision

    print("AEMTIS environment check")
    print("-" * 62)

    # -- configuration ---------------------------------------------------
    print(f"  junctions        {len(settings.junctions)}: "
          f"{', '.join(settings.junctions.ids) or 'none'}")
    print(f"  scenarios        {len(settings.scenarios)}: {', '.join(settings.scenarios) or 'none'}")
    control = settings.control
    print(f"  control          mode {control.get('mode', DEFAULT_MODE)}, "
          f"policy {control.get('policy', 'anticlockwise')}")
    print(f"  python           {sys.version.split()[0]}")

    # -- network ---------------------------------------------------------
    net = settings.network_file()
    print(f"  network          {net}")
    if net.exists():
        try:
            from simulation.network import Network

            network = Network.load(net)
            print(
                f"                   {len(network.junctions)} junctions, "
                f"{len(network.edges)} edges, {len(network.lanes)} lanes, "
                f"{len(network.links)} signal links"
            )
        except Exception as error:  # noqa: BLE001
            print(f"                   could not be loaded: {error}")
    else:
        print("                   MISSING: the simulation will run in offline estimate mode")

    # -- traffic engine ------------------------------------------------------
    print(
        f"  traffic engine   built in (simulation/engine.py), "
        f"{settings.simulation.get('engine_step_s', 0.5)} s steps, "
        + (
            "fresh random seed each run"
            if settings.simulation.get("random_seed_each_run", True)
            else "scenario seeds"
        )
    )

    # -- map ---------------------------------------------------------------
    from gui.map_tiles import describe_tiles

    print(f"  map tiles        {describe_tiles(settings)}")
    try:
        import PySide6

        print(f"  GUI              PySide6 {PySide6.__version__} (Qt, sharp on high-DPI screens)")
    except ImportError:
        print("  GUI              PySide6 NOT installed: dashboard and map need it; --headless still runs")

    # -- serial ----------------------------------------------------------
    print(f"  pyserial         {'installed' if PYSERIAL_AVAILABLE else 'NOT installed'}")
    ports = available_ports()
    if ports:
        for port in ports:
            print(f"  serial port      {port['device']} — {port['description']}")
    else:
        print("  serial port      none found (this is expected with no board)")

    configured = settings.serial.node_ids
    mode = settings.serial.effective_mode
    print(
        f"  signal nodes     {len(configured)} configured: "
        f"{', '.join(configured) or 'none'}; mode {mode}"
    )
    explain = {
        "auto": "boards where found, software twin elsewhere",
        "hardware": "boards only; a missing board is offline",
        "simulated": "software twins only; no port opened",
        "off": "no signal-node output",
    }
    print(f"                   ({explain.get(mode, mode)})")
    # Show the mapping, not just the count: which board serves which
    # junction on which port is the thing an operator gets wrong.
    present = {port["device"] for port in ports}
    for node in settings.serial:
        if mode in {"off", "simulated"}:
            state = "not used in this mode"
        elif node.auto_port:
            state = "auto: probe USB ports at start"
        elif node.is_url:
            state = "network channel: tried at start"
        elif node.port in present:
            state = "port present: board will be tried"
        else:
            state = (
                "port NOT present: software twin until it appears"
                if mode == "auto"
                else "port NOT present: offline"
            )
        print(f"  {node.node_id:17}{node.junction_id:4}{node.port:10}{state}")

    # -- camera ----------------------------------------------------------
    vision = describe_vision(settings.vision)
    print(f"  OpenCV           {'installed' if vision['opencv'] else 'NOT installed'}")
    print(f"  ultralytics      {'installed' if vision['ultralytics'] else 'not installed (optional)'}")
    print(f"  stream URL       {vision['stream_url'] or '(none configured)'}")

    print("-" * 62)
    # -- weather -------------------------------------------------------
    from simulation.weather import WeatherService, headline

    weather_config = settings.weather
    service = WeatherService.from_settings(settings)
    print(f"  weather mode     {service.mode} at {service.latitude:.4f}, "
          f"{service.longitude:.4f} ({service.location})")
    if service.live:
        try:
            reading = service.fetch(service.latitude, service.longitude, service.location)
            print(f"  live weather     {headline(reading, ascii_only=True)} "
                  f"(Open-Meteo, observed {reading.observed_at} IST)")
        except Exception as error:  # noqa: BLE001
            print(f"  live weather     unreachable ({error}); runs use the cache "
                  f"or the '{weather_config.get('fallback_profile', 'clear')}' profile")

    # -- live traffic -----------------------------------------------------
    from live.feed import load_keys

    live_config = settings.application.get("live_traffic") or {}
    keys = load_keys(settings.root / "config")
    order = [str(name) for name in live_config.get("providers") or []]
    present = [name for name in order if keys.get(name) or name == "synthetic"]
    print(
        f"  live traffic     providers {', '.join(order) or 'none'}; keys present: "
        f"{', '.join(present) or 'none (add them to config/secrets.yaml)'}"
    )
    db = settings.root / str(live_config.get("history_db", "data/live_traffic.db"))
    if db.exists():
        from live.history import TrafficHistory

        history = TrafficHistory(db)
        summary = history.summary()
        usage = ", ".join(f"{name} {history.usage_today(name)}" for name in order)
        history.close()
        print(
            f"                   history: {summary['readings']} readings over "
            f"{summary['hours_covered']} h; requests today: {usage}"
        )
    else:
        print("                   history: none yet (it builds up during live runs, or run "
              "scripts/collect_live_traffic.py --loop)")

    # -- anomalies -------------------------------------------------------
    anomalies = settings.anomalies
    live = [s.id for s in settings.scenarios.values() if (s.anomalies or {}).get("enabled")]
    print(f"  anomalies        {'on' if anomalies.get('enabled') else 'off'} by default; "
          f"enabled by scenario: {', '.join(live) or 'none'}")

    print("-" * 62)
    print(
        "Anything reported as missing degrades to a documented mode; "
        "the application still runs."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
