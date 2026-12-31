import argparse
import json
from pathlib import Path

REPORT_EVALUATION = {
    "repository": "PUMA2422/aemtis",
    "corridor": "Wardha Road, Nagpur (J5 Variety Square, J6 Jhansi Rani Square, J7 Panchsheel Talkies Square)",
    "evaluation": {
        "paired_runs": 200,
        "verification_runs": 27,
        "scenarios": ["S2", "S3", "S4", "S8", "S13"],
        "seeds": "1001-1010",
        "weather": "clear",
        "collisions": 0,
        "explanation_audit_checks": 12278,
        "explanation_mismatches": 0,
    },
    "predictive_vs_fixed_pct": {
        "S2_uneven_demand": {"wait_pct": -18.3, "throughput_pct": 9.5, "peak_queue_pct": -20.0},
        "S3_downstream_congestion": {"wait_pct": -5.2, "throughput_pct": -5.1, "significant_95": False},
        "S4_emergency_vehicle": {"wait_pct": -10.0, "throughput_pct": 4.1, "ambulance_travel_pct": -66.6},
        "S8_lane_blocking": {"wait_pct": -11.1, "throughput_pct": 7.6, "spillback_events_pct": -86.3},
        "S13_corridor_platoons": {"wait_pct": -47.4, "throughput_pct": 25.9, "stops_per_vehicle_pct": -44.8},
    },
    "hardware_and_limits": {
        "signal_nodes": ["J5", "J6", "J7"],
        "auto_failover": "software twin on disconnect; ALL_RED after 15 s without host commands",
        "calibrated_to_field_counts": False,
        "ml_control_used": False,
    },
}


def collect_run_summaries(runs_dir: Path) -> list[dict]:
    if not runs_dir.exists():
        return []
    summaries = []
    for summary_path in sorted(runs_dir.glob("*/summary.json")):
        try:
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        summaries.append({"run_id": summary_path.parent.name, "summary": payload})
    return summaries


def render_markdown(payload: dict) -> str:
    rows = payload["predictive_vs_fixed_pct"]
    ev = payload["evaluation"]
    lines = [
        "# AEMTIS Evaluation & Audit Snapshot",
        "",
        f"- **Runs:** {ev['paired_runs']} paired evaluation runs + {ev['verification_runs']} verification runs",
        f"- **Safety:** {ev['collisions']} collisions",
        f"- **XAI log audit:** {ev['explanation_mismatches']} mismatches across {ev['explanation_audit_checks']} checks",
        f"- **Local `data/runs/` summaries detected:** {len(payload['local_run_summaries'])}",
        "",
        "| Scenario | Wait Delta | Throughput Delta | Extra Note |",
        "| --- | ---: | ---: | --- |",
    ]
    notes = {
        "S2_uneven_demand": "Peak queue -20.0%",
        "S3_downstream_congestion": "Not significant at 95%",
        "S4_emergency_vehicle": "Ambulance travel -66.6%",
        "S8_lane_blocking": "Spillback events -86.3%",
        "S13_corridor_platoons": "Stops/veh -44.8%",
    }
    for key, vals in rows.items():
        lines.append(
            f"| {key} | {vals['wait_pct']}% | +{vals['throughput_pct']}% | {notes[key]} |"
            if vals["throughput_pct"] >= 0
            else f"| {key} | {vals['wait_pct']}% | {vals['throughput_pct']}% | {notes[key]} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Export AEMTIS resume/audit snapshot.")
    parser.add_argument("--runs-dir", type=Path, default=Path("data/runs"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/resume_metrics"))
    args = parser.parse_args()

    payload = dict(REPORT_EVALUATION)
    payload["local_run_summaries"] = collect_run_summaries(args.runs_dir)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "snapshot.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "snapshot.md").write_text(render_markdown(payload), encoding="utf-8")
    print(f"Exported {len(payload['local_run_summaries'])} local run summaries to {args.out_dir}")


if __name__ == "__main__":
    main()