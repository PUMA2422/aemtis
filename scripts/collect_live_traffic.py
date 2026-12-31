"""Read live traffic for the corridor: check providers, or build history.

    python scripts/collect_live_traffic.py --once            # one snapshot, as a table
    python scripts/collect_live_traffic.py --once --provider tomtom
    python scripts/collect_live_traffic.py --loop            # every interval, until Ctrl-C

``--once`` is the way to test an API key: it shows, per provider, whether
it answered, and per probe the speed, free-flow speed, ratio, confidence,
whether the answer runs the right way along the road, and what the
estimator makes of it (arrival rate, congestion, likely incidents).

``--loop`` stores every snapshot in ``data/live_traffic.db``.  Leaving it
running for a few hours before a live run gives the estimator the history
it uses to calibrate demand and to tell normal congestion from an incident.

Keys are read from config/secrets.yaml or the environment, and never
printed.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from controller.settings import Settings  # noqa: E402
from live.estimator import TrafficStateEstimator  # noqa: E402
from live.feed import LiveTrafficFeed, load_keys  # noqa: E402
from live.history import TrafficHistory  # noqa: E402
from live.probes import build_probes  # noqa: E402
from live.providers import build_providers  # noqa: E402
from simulation.network import Network  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--once", action="store_true", help="take one snapshot and print it")
    mode.add_argument("--loop", action="store_true", help="keep collecting every interval")
    parser.add_argument("--provider", action="append", help="use only this provider (repeatable)")
    parser.add_argument("--scenario", default="S10", help="scenario whose demand is the prior")
    parser.add_argument("--no-history", action="store_true", help="do not write to the history database")
    args = parser.parse_args(argv)

    settings = Settings.load()
    config = settings.application.get("live_traffic") or {}
    network = Network.load(settings.network_file())
    probes = build_probes(network, settings, entry_distance_m=float(config.get("entry_probe_distance_m", 300)))
    path = None if args.no_history else settings.root / str(config.get("history_db", "data/live_traffic.db"))
    history = TrafficHistory(path)
    feed = LiveTrafficFeed.from_settings(settings, probes, history)
    if args.provider:
        feed.providers = build_providers(args.provider, load_keys(settings.root / "config"), float(config.get("timeout_s", 10)))
    scenario = settings.scenarios[args.scenario]
    estimator = TrafficStateEstimator(
        probes, history, base_demand=scenario.demand, base_mix=scenario.vehicle_mix,
        interval_s=feed.interval_s, config=dict(config.get("estimator") or {}),
        anomaly_config=dict(config.get("anomalies") or {}),
    )

    try:
        while True:
            started = time.time()
            snapshot = feed.fetch_once()
            state = estimator.estimate(snapshot)
            report(snapshot, state, time.time() - started)
            if args.once:
                return 0 if snapshot.live_count else 1
            print(f"next snapshot in {feed.interval_s / 60:.0f} min (Ctrl-C to stop)\n")
            time.sleep(feed.interval_s)
    except KeyboardInterrupt:
        print("\nstopped")
        return 0
    finally:
        history.close()


def report(snapshot, state, took: float) -> None:
    print(f"Snapshot at {time.strftime('%H:%M:%S')} ({took:.1f} s)")
    for status in snapshot.providers:
        limit = f"/{status.daily_limit}" if status.daily_limit else ""
        print(f"  {status.name:8} {status.state:12} {status.detail}  [today {status.requests_today}{limit}]")
    print()
    print(f"  {'probe':20} {'source':16} {'now':>6} {'free':>6} {'ratio':>6} {'conf':>5} {'dir':>4}  "
          f"{'level':10} {'arrivals':>9}  congestion")
    for probe_id, item in state.probes.items():
        reading = snapshot.readings.get(probe_id)
        now = f"{reading.current_speed_kmh:5.0f}" if reading else "    -"
        free = f"{reading.free_flow_speed_kmh:5.0f}" if reading else "    -"
        ratio = f"{item.ratio:5.0%}" if item.ratio is not None else "    -"
        direction = {True: "ok", False: "opp", None: "?"}[reading.direction_ok] if reading else "-"
        arrivals = f"{item.rate_veh_h:7.0f}/h" if item.kind == "entry" else ""
        print(f"  {probe_id:20} {item.source:16} {now:>6} {free:>6} {ratio:>6} {item.confidence:5.2f} "
              f"{direction:>4}  {item.level:10} {arrivals:>9}  {item.congestion}")
    print()
    print("  " + state.headline())
    print("  mix: " + ", ".join(f"{k} {v:.0%}" for k, v in state.mix.items()))
    for anomaly in state.active_anomalies:
        print(f"  likely {anomaly.kind} at {anomaly.junction_id} {anomaly.approach}: {anomaly.reason}")
    for note in state.notes:
        print(f"  note: {note}")


if __name__ == "__main__":
    raise SystemExit(main())
