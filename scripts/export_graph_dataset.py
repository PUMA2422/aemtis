"""Turn run archives into a spatio-temporal graph dataset (report §6.2, §6.3).

The report's future work trains graph forecasting models (GMAN, Graph
WaveNet) on the corridor, with the three junctions as vertices and the
links between them as directed edges.  Every run already stores 5-second
snapshots of all twelve approaches in ``run.db``; this script assembles them
into arrays such a model can read.

Graph
    nodes   J5, J6, J7 (with coordinates)
    edges   J5->J6, J6->J5, J6->J7, J7->J6 (with link length, metres)

Features, per node and 5-second step (F = 16)
    for each approach N, E, S, W: vehicles, queued (< 0.5 m/s), mean speed
    (m/s), then 1 if that approach is green else 0.

Windows (``--history`` steps in, ``--horizon`` steps out)
    X  (samples, history, nodes, 16)
    Y  (samples, horizon, nodes, 4)   future queue per approach

Windows never cross from one run into the next.

Usage::

    python scripts/export_graph_dataset.py --latest 20 --out data/datasets/corridor
    python scripts/export_graph_dataset.py data/runs/<run> --history 12 --horizon 36

Writes ``<out>.npz`` (arrays) and ``<out>.json`` (graph, feature names,
the runs used and their scenario, mode and seed).
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from controller.settings import Settings  # noqa: E402

DIRECTIONS = ("NORTH", "EAST", "SOUTH", "WEST")
PER_APPROACH = ("vehicles", "queue", "mean_speed", "green")


def graph(settings: Settings) -> dict:
    from simulation.network import Network

    network = Network.load(settings.network_file())
    nodes = [
        {"id": j.id, "name": j.display_name, "latitude": j.latitude, "longitude": j.longitude}
        for j in settings.junctions
    ]
    index = {node["id"]: i for i, node in enumerate(nodes)}
    edges = [
        {
            "source": edge.from_node,
            "target": edge.to_node,
            "source_index": index[edge.from_node],
            "target_index": index[edge.to_node],
            "edge_id": edge_id,
            "length_m": round(edge.lanes[0].length, 1),
        }
        for edge_id, edge in sorted(network.edges.items())
        if edge.from_node in index and edge.to_node in index
    ]
    return {"nodes": nodes, "edges": edges}


def run_series(run: Path, node_ids: list[str]) -> tuple[np.ndarray, np.ndarray] | None:
    """(times, features[T, N, 16]) for one run, or None without snapshots."""
    path = run / "run.db"
    if not path.exists():
        return None
    with sqlite3.connect(path) as db:
        rows = db.execute(
            "SELECT sim_time, junction_id, approach, vehicles, queue, mean_speed, signal "
            "FROM snapshots ORDER BY sim_time"
        ).fetchall()
    if not rows:
        return None
    times = sorted({row[0] for row in rows})
    t_index = {t: i for i, t in enumerate(times)}
    n_index = {j: i for i, j in enumerate(node_ids)}
    features = np.zeros((len(times), len(node_ids), len(DIRECTIONS) * len(PER_APPROACH)), dtype=np.float32)
    for sim_time, junction, approach, vehicles, queue, speed, signal in rows:
        if junction not in n_index or approach not in DIRECTIONS:
            continue
        base = DIRECTIONS.index(approach) * len(PER_APPROACH)
        features[t_index[sim_time], n_index[junction], base:base + 4] = (
            vehicles or 0,
            queue or 0,
            speed or 0.0,
            1.0 if str(signal).upper() == "GREEN" else 0.0,
        )
    return np.asarray(times, dtype=np.float32), features


def windows(features: np.ndarray, history: int, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    queue_columns = [d * len(PER_APPROACH) + 1 for d in range(len(DIRECTIONS))]
    xs, ys = [], []
    for start in range(0, features.shape[0] - history - horizon + 1):
        xs.append(features[start:start + history])
        ys.append(features[start + history:start + history + horizon][:, :, queue_columns])
    if not xs:
        n, f = features.shape[1], features.shape[2]
        return np.zeros((0, history, n, f), np.float32), np.zeros((0, horizon, n, 4), np.float32)
    return np.stack(xs), np.stack(ys)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", nargs="*", type=Path, help="run directories")
    parser.add_argument("--latest", type=int, default=0, help="use the N most recent runs")
    parser.add_argument("--history", type=int, default=12, help="input steps (5 s each); 12 = 1 minute")
    parser.add_argument("--horizon", type=int, default=60, help="output steps; 60 = 5 minutes")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "datasets" / "corridor")
    args = parser.parse_args(argv)

    runs = list(args.runs)
    if args.latest:
        found = sorted(
            (p for p in (ROOT / "data" / "runs").iterdir() if (p / "run.db").exists()),
            key=lambda p: p.stat().st_mtime,
        )
        runs += found[-args.latest:]
    if not runs:
        parser.error("give run directories or --latest N")

    settings = Settings.load()
    g = graph(settings)
    node_ids = [node["id"] for node in g["nodes"]]
    xs, ys, used = [], [], []
    for run in runs:
        series = run_series(run, node_ids)
        if series is None:
            print(f"  skip {run.name}: no snapshots")
            continue
        times, features = series
        x, y = windows(features, args.history, args.horizon)
        xs.append(x)
        ys.append(y)
        meta = {}
        summary = run / "summary.json"
        if summary.exists():
            s = json.loads(summary.read_text(encoding="utf-8"))
            meta = {k: s.get(k) for k in ("scenario_id", "mode", "seed")}
            meta["policy"] = (s.get("policy") or {}).get("name")
        used.append({"run": run.name, "steps": int(features.shape[0]), "samples": int(x.shape[0]), **meta})
        print(f"  {run.name}: {features.shape[0]} steps -> {x.shape[0]} windows")
    if not xs:
        print("No snapshots found.")
        return 1

    X = np.concatenate(xs)
    Y = np.concatenate(ys)
    adjacency = np.zeros((len(node_ids), len(node_ids)), dtype=np.float32)
    for edge in g["edges"]:
        adjacency[edge["source_index"], edge["target_index"]] = 1.0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out.with_suffix(".npz"), X=X, Y=Y, adjacency=adjacency)
    feature_names = [f"{d}.{name}" for d in DIRECTIONS for name in PER_APPROACH]
    args.out.with_suffix(".json").write_text(
        json.dumps(
            {
                "graph": g,
                "features": feature_names,
                "targets": [f"{d}.queue" for d in DIRECTIONS],
                "step_s": 5,
                "history": args.history,
                "horizon": args.horizon,
                "shapes": {"X": list(X.shape), "Y": list(Y.shape), "adjacency": list(adjacency.shape)},
                "runs": used,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote {args.out.with_suffix('.npz')}: X {X.shape}, Y {Y.shape}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
