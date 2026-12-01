"""Dev-set B3 candidate comparison runner (up to 3 bounded session-closure candidates).

Evaluates B2 alongside bounded B3 candidates on the 80 dev trajectories only (`data/window_v2/dev/`).

Default candidates:
  1. B3_span_1200 : max_span_seconds=1200, max_gap_seconds=None
  2. B3_span_1800 : max_span_seconds=1800, max_gap_seconds=None
  3. B3_gap_180   : max_span_seconds=None, max_gap_seconds=180

Usage:
    .\\.venv\\Scripts\\python.exe scripts\\window_v2\\run_s5_b3_candidates.py --save-report
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from window_v2.aggregate import aggregate_b2_naive, aggregate_b3_bounded
from window_v2.detectors import detect_b1_sliding_window
from window_v2.evaluation import ScenarioEvaluation, aggregate_micro_metrics, evaluate_scenario
from window_v2.preprocess import preprocess_csv
from window_v2.synthetic_generator import FAMILIES, load_split_dataset

DEFAULT_CANDIDATES: list[dict[str, Any]] = [
    {"id": "C1", "name": "B3_span_1200", "max_span_seconds": 1200, "max_gap_seconds": None},
    {"id": "C2", "name": "B3_span_1800", "max_span_seconds": 1800, "max_gap_seconds": None},
    {"id": "C3", "name": "B3_gap_180", "max_span_seconds": None, "max_gap_seconds": 180},
]


def _parse_candidates_arg(raw: str | None) -> list[dict[str, Any]]:
    if not raw:
        return list(DEFAULT_CANDIDATES)
    # Format: "name:span:gap,name2:span2:gap2" where None is "-" or "none"
    parsed: list[dict[str, Any]] = []
    for idx, token in enumerate(raw.split(","), start=1):
        parts = [p.strip() for p in token.split(":")]
        if len(parts) != 3:
            raise ValueError(f"Invalid candidate spec '{token}', expected 'name:span:gap'")
        name, span_s, gap_s = parts
        span_val = None if span_s.lower() in ("", "-", "none") else int(span_s)
        gap_val = None if gap_s.lower() in ("", "-", "none") else int(gap_s)
        parsed.append(
            {
                "id": f"C{idx}",
                "name": name,
                "max_span_seconds": span_val,
                "max_gap_seconds": gap_val,
            }
        )
    if len(parsed) > 3:
        raise ValueError("D4/v6 protocol allows at most 3 B3 candidates on dev set.")
    return parsed


def _summarize(evals: list[ScenarioEvaluation], meta_by_sid: dict[str, dict[str, Any]]) -> dict[str, Any]:
    overall = aggregate_micro_metrics(evals)
    by_fam: dict[str, list[ScenarioEvaluation]] = defaultdict(list)
    for ev in evals:
        by_fam[meta_by_sid[ev.scenario_id]["family"]].append(ev)
    fam_out = {fam: asdict(aggregate_micro_metrics(by_fam[fam])) for fam, _ in FAMILIES}
    overmerge_sids = [ev.scenario_id for ev in evals if ev.overmerge_candidates]
    split_sids = [ev.scenario_id for ev in evals if ev.split_diagnostics]
    return {
        "overall": asdict(overall),
        "by_family": fam_out,
        "overmerge_scenario_ids": overmerge_sids,
        "split_scenario_ids": split_sids,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare B2 vs up to 3 B3 candidates on S5 80 dev scenarios.")
    parser.add_argument(
        "--candidates",
        type=str,
        default=None,
        help="Optional custom up to 3 candidates: 'name:span:gap,...' (use '-' for None)",
    )
    parser.add_argument("--save-report", action="store_true", help="Save JSON comparison report under reports/window_v2/s5_dev_diagnosis/")
    args = parser.parse_args()

    candidates = _parse_candidates_arg(args.candidates)
    dev_dir = ROOT_DIR / "data" / "window_v2" / "dev"
    scenarios_meta, gold_by_sid = load_split_dataset(dev_dir)
    meta_by_sid = {item["scenario_id"]: item for item in scenarios_meta}

    # Precompute B1 signals once per dev scenario
    b1_by_sid = {}
    for item in scenarios_meta:
        sid = item["scenario_id"]
        prep = preprocess_csv(dev_dir / "scenarios" / f"{sid}.csv")
        b1_by_sid[sid] = detect_b1_sliding_window(prep.failed_records)

    # Evaluate B2 baseline
    b2_050, b2_030, b2_070 = [], [], []
    for item in scenarios_meta:
        sid = item["scenario_id"]
        golds = gold_by_sid[sid]
        b2_preds = aggregate_b2_naive(b1_by_sid[sid])
        b2_050.append(evaluate_scenario(sid, golds, b2_preds, iou_threshold=0.50))
        b2_030.append(evaluate_scenario(sid, golds, b2_preds, iou_threshold=0.30))
        b2_070.append(evaluate_scenario(sid, golds, b2_preds, iou_threshold=0.70))

    results: dict[str, Any] = {
        "B2": {
            "config": {"max_span_seconds": None, "max_gap_seconds": None},
            "iou_050": _summarize(b2_050, meta_by_sid),
            "iou_030": asdict(aggregate_micro_metrics(b2_030)),
            "iou_070": asdict(aggregate_micro_metrics(b2_070)),
        }
    }

    for cand in candidates:
        c050, c030, c070 = [], [], []
        for item in scenarios_meta:
            sid = item["scenario_id"]
            golds = gold_by_sid[sid]
            preds = aggregate_b3_bounded(
                b1_by_sid[sid],
                max_span_seconds=cand["max_span_seconds"],
                max_gap_seconds=cand["max_gap_seconds"],
            )
            c050.append(evaluate_scenario(sid, golds, preds, iou_threshold=0.50))
            c030.append(evaluate_scenario(sid, golds, preds, iou_threshold=0.30))
            c070.append(evaluate_scenario(sid, golds, preds, iou_threshold=0.70))
        results[cand["name"]] = {
            "config": cand,
            "iou_050": _summarize(c050, meta_by_sid),
            "iou_030": asdict(aggregate_micro_metrics(c030)),
            "iou_070": asdict(aggregate_micro_metrics(c070)),
        }

    # Rank candidates strictly by D4 tie-breaking rule:
    # 1) higher micro-F1 (IoU>=0.50), 2) fewer overmerge candidates, 3) fewer split gold events, 4) preset order
    def _rank_key(idx_cand: tuple[int, dict[str, Any]]):
        idx, cand = idx_cand
        ov = results[cand["name"]]["iou_050"]["overall"]
        return (
            -round(ov["micro_f1"], 12),
            ov["total_overmerge_candidates"],
            ov["total_split_gold_events"],
            idx,
        )

    ranked = [cand["name"] for _, cand in sorted(enumerate(candidates), key=_rank_key)]
    b2_f1 = results["B2"]["iou_050"]["overall"]["micro_f1"]
    top_name = ranked[0]
    top_f1 = results[top_name]["iou_050"]["overall"]["micro_f1"]

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "split": "dev",
        "scenario_count": len(scenarios_meta),
        "candidates": candidates,
        "d4_ranked_candidates": ranked,
        "top_candidate": top_name,
        "top_minus_b2_micro_f1": top_f1 - b2_f1,
        "strictly_beats_b2_on_dev": top_f1 > b2_f1 + 1e-12,
        "results": results,
    }

    print("=== S5 Dev (80 scenarios, IoU >= 0.50) B2 vs B3 Candidates ===")
    header = f"{'Config':<15} {'micro-F1':>8} {'P':>7} {'R':>7} {'TP/FP/FN':>12} {'OverM':>6} {'Split':>6} {'F5-F1':>7} {'F6-F1':>7} {'F1@0.30':>8} {'F1@0.70':>8}"
    print(header)
    print("-" * len(header))
    for name in ["B2"] + [c["name"] for c in candidates]:
        r = results[name]
        ov = r["iou_050"]["overall"]
        f5 = r["iou_050"]["by_family"]["F5"]["micro_f1"]
        f6 = r["iou_050"]["by_family"]["F6"]["micro_f1"]
        print(
            f"{name:<15} {ov['micro_f1']:>8.4f} {ov['micro_precision']:>7.4f} {ov['micro_recall']:>7.4f} "
            f"{ov['tp']:>3}/{ov['fp']:<3}/{ov['fn']:<4} {ov['total_overmerge_candidates']:>6d} "
            f"{ov['total_split_gold_events']:>6d} {f5:>7.4f} {f6:>7.4f} "
            f"{r['iou_030']['micro_f1']:>8.4f} {r['iou_070']['micro_f1']:>8.4f}"
        )
    print(f"\nD4 ranked order: {' > '.join(ranked)}")
    print(f"Top candidate vs B2 delta micro-F1: {top_f1 - b2_f1:+.4f} (strictly beats B2: {report['strictly_beats_b2_on_dev']})")

    if args.save_report:
        out_path = ROOT_DIR / "reports" / "window_v2" / "s5_dev_diagnosis" / "b3_candidates_dev_comparison.json"
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved report -> {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
