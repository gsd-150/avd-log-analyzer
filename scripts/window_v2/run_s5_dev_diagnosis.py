"""Dev-set diagnosis runner: generate 80 dev trajectories, audit specs, evaluate B0/B1/B2,
and export a 24-scenario stratified manual review summary.

Strict dev/test isolation: touches only `data/window_v2/dev/`.

Usage:
    python scripts/window_v2/run_s5_dev_diagnosis.py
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

from window_v2.aggregate import aggregate_b2_naive, signals_to_unaggregated_events
from window_v2.detectors import detect_b0_fixed_buckets, detect_b1_sliding_window
from window_v2.evaluation import (
    ScenarioEvaluation,
    aggregate_micro_metrics,
    evaluate_scenario,
)
from window_v2.preprocess import preprocess_csv
from window_v2.synthetic_generator import (
    FAMILIES,
    audit_dataset_with_oracle,
    load_split_dataset,
    write_split_dataset,
)


def _summarize_config(evals: list[ScenarioEvaluation], meta_by_sid: dict[str, dict[str, Any]]) -> dict[str, Any]:
    overall = aggregate_micro_metrics(evals)
    by_fam: dict[str, list[ScenarioEvaluation]] = defaultdict(list)
    for ev in evals:
        by_fam[meta_by_sid[ev.scenario_id]["family"]].append(ev)

    family_table: dict[str, dict[str, Any]] = {}
    for fam_code, _ in FAMILIES:
        fam_summary = aggregate_micro_metrics(by_fam[fam_code])
        family_table[fam_code] = asdict(fam_summary)

    overmerge_cases = [
        {
            "scenario_id": ev.scenario_id,
            "family": meta_by_sid[ev.scenario_id]["family"],
            "pattern_tag": meta_by_sid[ev.scenario_id]["pattern_tag"],
            "candidates": [
                {
                    "pred_event_id": c.pred_event_id,
                    "group_key": list(c.group_key),
                    "covered_gold_ids": list(c.covered_gold_ids),
                    "per_gold_overlap": [list(x) for x in c.per_gold_overlap],
                }
                for c in ev.overmerge_candidates
            ],
        }
        for ev in evals
        if ev.overmerge_candidates
    ]

    split_cases = [
        {
            "scenario_id": ev.scenario_id,
            "family": meta_by_sid[ev.scenario_id]["family"],
            "pattern_tag": meta_by_sid[ev.scenario_id]["pattern_tag"],
            "splits": [
                {
                    "gold_event_id": s.gold_event_id,
                    "overlapping_pred_ids": list(s.overlapping_pred_ids),
                }
                for s in ev.split_diagnostics
            ],
        }
        for ev in evals
        if ev.split_diagnostics
    ]

    return {
        "overall": asdict(overall),
        "by_family": family_table,
        "overmerge_cases": overmerge_cases,
        "split_cases": split_cases,
    }


def _write_review_packet_24(
    out_path: Path,
    scenarios_meta: list[dict[str, Any]],
    evals_by_cfg: dict[str, dict[str, ScenarioEvaluation]],
) -> list[str]:
    """Export 24 representative and boundary dev scenarios (3 per family) for manual review."""
    by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in scenarios_meta:
        by_fam[item["family"]].append(item)

    # Pick indices 0, 4, 9 (spanning start/mid/end variants of each family) -> 24 total
    selected: list[dict[str, Any]] = []
    for fam_code, _ in FAMILIES:
        items = by_fam[fam_code]
        for idx in (0, 4, 9):
            selected.append(items[idx])

    lines: list[str] = [
        "# Dev-Set Stratified Scenario Review Packet (24 Cases: 3 per Family)",
        "",
        f"Generated (UTC): {datetime.now(timezone.utc).isoformat()}.",
        "",
        "Stratified sample of 24 scenarios (indices 1, 5, 10 per family) from `data/window_v2/dev/` "
        "for reference-spec verification and B0/B1/B2 trade-off inspection.",
        "",
        "---",
        "",
    ]

    fam_desc_map = dict(FAMILIES)
    current_fam = ""
    for item in selected:
        sid = item["scenario_id"]
        fam = item["family"]
        if fam != current_fam:
            current_fam = fam
            lines.append(f"## {fam}：{fam_desc_map[fam]}")
            lines.append("")
        b0 = evals_by_cfg["B0"][sid]
        b1 = evals_by_cfg["B1"][sid]
        b2 = evals_by_cfg["B2"][sid]

        lines.append(f"### {sid} (`{item['pattern_tag']}`)")
        lines.append(f"- **Scenario**: {item['description']} ({item['row_count']} rows, CSV: `data/window_v2/dev/scenarios/{sid}.csv`)")
        if item["reference_events"]:
            ref_parts = [
                f"`{ev['event_id']}` ({ev['group_key'][0]}/{ev['group_key'][1]}, {len(ev['support_log_ids'])} failed)"
                for ev in item["reference_events"]
            ]
            lines.append(f"- **Reference events**: {'; '.join(ref_parts)}")
        else:
            lines.append("- **Reference events**: None (negative scenario)")
        lines.append(
            f"- **Metrics (`IoU >= 0.50`)**: "
            f"B0 `(TP={b0.tp}, FP={b0.fp}, FN={b0.fn}, F1={b0.f1:.3f}, split={len(b0.split_diagnostics)})` ｜ "
            f"B1 `(TP={b1.tp}, FP={b1.fp}, FN={b1.fn}, F1={b1.f1:.3f}, dup={b1.duplicate_alerts})` ｜ "
            f"B2 `(TP={b2.tp}, FP={b2.fp}, FN={b2.fn}, F1={b2.f1:.3f}, overmerge={len(b2.overmerge_candidates)}, split={len(b2.split_diagnostics)})`"
        )
        if b2.overmerge_candidates:
            om = b2.overmerge_candidates[0]
            lines.append(f"- **B2 overmerge candidate**: `{om.pred_event_id}` covers `{', '.join(om.covered_gold_ids)}`")
        lines.append("- **Review status**: [ ] OK / [ ] Flagged (notes: __________)")
        lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return [item["scenario_id"] for item in selected]


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate and diagnose S5 80 dev scenarios.")
    parser.add_argument("--rebuild", action="store_true", help="Regenerate data/window_v2/dev/")
    args = parser.parse_args()

    dev_dir = ROOT_DIR / "data" / "window_v2" / "dev"
    if args.rebuild or not (dev_dir / "manifest.json").exists():
        manifest = write_split_dataset("dev", dev_dir)
        print(f"Generated dev dataset: {manifest['scenario_count']} scenarios, {manifest['total_rows']} rows, {manifest['total_reference_events']} reference events")

    audit = audit_dataset_with_oracle(dev_dir)
    if not audit["pass"]:
        print("ORACLE AUDIT FAILED:", json.dumps(audit, indent=2, ensure_ascii=False))
        return 1

    scenarios_meta, gold_by_sid = load_split_dataset(dev_dir)
    meta_by_sid = {item["scenario_id"]: item for item in scenarios_meta}

    evals_050: dict[str, list[ScenarioEvaluation]] = {"B0": [], "B1": [], "B2": []}
    evals_030: dict[str, list[ScenarioEvaluation]] = {"B0": [], "B1": [], "B2": []}
    evals_070: dict[str, list[ScenarioEvaluation]] = {"B0": [], "B1": [], "B2": []}

    for item in scenarios_meta:
        sid = item["scenario_id"]
        prep = preprocess_csv(dev_dir / "scenarios" / f"{sid}.csv")
        golds = gold_by_sid[sid]

        b0_events = signals_to_unaggregated_events(detect_b0_fixed_buckets(prep.failed_records), aggregator_label="B0")
        b1_sigs = detect_b1_sliding_window(prep.failed_records)
        b1_events = signals_to_unaggregated_events(b1_sigs, aggregator_label="B1")
        b2_events = aggregate_b2_naive(b1_sigs)

        for cfg, preds in (("B0", b0_events), ("B1", b1_events), ("B2", b2_events)):
            evals_050[cfg].append(evaluate_scenario(sid, golds, preds, iou_threshold=0.50))
            evals_030[cfg].append(evaluate_scenario(sid, golds, preds, iou_threshold=0.30))
            evals_070[cfg].append(evaluate_scenario(sid, golds, preds, iou_threshold=0.70))

    out_dir = ROOT_DIR / "reports" / "window_v2" / "s5_dev_diagnosis"
    out_dir.mkdir(parents=True, exist_ok=True)

    evals_by_cfg_map = {
        cfg: {ev.scenario_id: ev for ev in lst}
        for cfg, lst in evals_050.items()
    }
    review_sids = _write_review_packet_24(out_dir / "dev_review_sample_24.md", scenarios_meta, evals_by_cfg_map)

    b0_s = _summarize_config(evals_050["B0"], meta_by_sid)
    b1_s = _summarize_config(evals_050["B1"], meta_by_sid)
    b2_s = _summarize_config(evals_050["B2"], meta_by_sid)

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "split": "dev",
        "oracle_audit": audit,
        "review_sample_24_ids": review_sids,
        "primary_iou_050": {
            "B0": b0_s,
            "B1": b1_s,
            "B2": b2_s,
            "primary_diff_B2_minus_B0_micro_f1": b2_s["overall"]["micro_f1"] - b0_s["overall"]["micro_f1"],
        },
        "sensitivity_iou_030": {
            cfg: asdict(aggregate_micro_metrics(lst)) for cfg, lst in evals_030.items()
        },
        "sensitivity_iou_070": {
            cfg: asdict(aggregate_micro_metrics(lst)) for cfg, lst in evals_070.items()
        },
    }

    summary_path = out_dir / "dev_baseline_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Concise console printout
    print(f"Oracle audit PASS: {audit['scenario_count']} dev scenarios, 0 failures")
    print(f"Saved diagnosis -> {summary_path}")
    print(f"Saved 24-case review packet -> {out_dir / 'dev_review_sample_24.md'}")
    for cfg, s in (("B0", b0_s), ("B1", b1_s), ("B2", b2_s)):
        ov = s["overall"]
        print(
            f"  {cfg} (IoU>=0.50): micro-F1={ov['micro_f1']:.4f} "
            f"(P={ov['micro_precision']:.4f}, R={ov['micro_recall']:.4f}, "
            f"TP={ov['tp']}, FP={ov['fp']}, FN={ov['fn']}, "
            f"dup={ov['total_duplicate_alerts']}, overmerge={ov['total_overmerge_candidates']}, "
            f"split={ov['total_split_gold_events']}, normal_FAR={ov['normal_false_alarm_rate']:.4f})"
        )
    print(f"  Primary B2 - B0 on dev: {summary['primary_iou_050']['primary_diff_B2_minus_B0_micro_f1']:+.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
