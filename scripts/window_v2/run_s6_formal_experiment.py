"""Formal Frozen Experiment Runner (160 test trajectories + 100 behavioral invariance variants).

Pre-flight guardrails:
- Refuses to execute unless `data/window_v2/test/manifest.json` has `"frozen": true`.
- Verifies SHA-256 of ALL 160 test CSVs, `scenario_specs.json`, and core source files
  (`contracts.py`, `preprocess.py`, `detectors.py`, `aggregate.py`, `evaluation.py`).

Executes:
1. Main frozen evaluation across all 160 test trajectories for B0, B1, B2, and frozen B3 (`B3_gap_180`):
   - Primary threshold `IoU >= 0.50` + sensitivity `IoU >= 0.30` and `IoU >= 0.70`;
   - Overall + per-family (F1–F8) micro-F1, P, R, TP/FP/FN, duplicate alerts, overmerge candidates,
     split gold events, normal scenario FAR, and match-free mean support coverage.
2. 10,000 stratified paired bootstrap resamples (stratified by F1–F8, preserving multiplicity weights,
   fixed seed `20261206`) for primary `B2 - B0` and auxiliary `B1 - B0`, `B2 - B1`, `B3 - B2`, `B3 - B0`.
3. 100 Behavioral Invariance Variants (20 fixed stratified source scenarios x 5 transformations:
   `shuffle_rows`, `time_shift_plus_3m`, `valid_retransmission`, `bijective_identity_rename`,
   `add_unrelated_background`), reported strictly separately from the 160 main trajectories.
4. Exports:
   - `reports/window_v2/s6_formal_experiment/summary.json`
   - `reports/window_v2/s6_formal_experiment/per_scenario.csv`
   - `reports/window_v2/s6_formal_experiment/behavior_results.jsonl`
   - `reports/window_v2/s6_formal_experiment/casebook.md`

Usage:
    .\\.venv\\Scripts\\python.exe scripts\\window_v2\\run_s6_formal_experiment.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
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

from window_v2.aggregate import (
    aggregate_b2_naive,
    aggregate_b3_bounded,
    signals_to_unaggregated_events,
)
from window_v2.contracts import IncidentEvent, format_utc_iso, parse_utc_second
from window_v2.detectors import detect_b0_fixed_buckets, detect_b1_sliding_window
from window_v2.evaluation import (
    ReferenceEvent,
    ScenarioEvaluation,
    aggregate_micro_metrics,
    evaluate_scenario,
)
from window_v2.preprocess import preprocess_csv, preprocess_rows
from window_v2.synthetic_generator import FAMILIES, load_split_dataset

BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20261206
BEHAVIOR_SEED = 20261207

# Fixed 20 stratified source scenarios across F1-F8 (20 x 5 = 100 behavioral variants)
BEHAVIOR_SOURCE_INDICES: dict[str, tuple[int, ...]] = {
    "F1": (1, 11),
    "F2": (1, 8, 15),
    "F3": (1, 8, 15),
    "F4": (1, 11),
    "F5": (1, 8, 15),
    "F6": (1, 8, 15),
    "F7": (1, 11),
    "F8": (1, 11),
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_frozen_manifest(test_dir: Path) -> dict[str, Any]:
    manifest_path = test_dir / "manifest.json"
    if not manifest_path.exists():
        raise RuntimeError(f"Missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("frozen") is not True:
        raise RuntimeError("REFUSED: test manifest is NOT frozen (frozen != true). Complete S5 freeze first.")

    for rel, expected in manifest["sha256"].items():
        actual = _sha256_file(test_dir / rel)
        if actual != expected:
            raise RuntimeError(f"FROZEN DATA TAMPERED: {rel} expected {expected}, got {actual}")

    for rel, expected in manifest.get("code_sha256", {}).items():
        actual = _sha256_file(ROOT_DIR / rel)
        if actual != expected:
            raise RuntimeError(f"FROZEN CODE CHANGED: {rel} expected {expected}, got {actual}")

    return manifest


def _run_four_configs(
    failed_records,
    *,
    b3_max_gap: int | None,
    b3_max_span: int | None,
) -> dict[str, list[IncidentEvent]]:
    b0_events = signals_to_unaggregated_events(
        detect_b0_fixed_buckets(failed_records),
        aggregator_label="B0",
    )
    b1_sigs = detect_b1_sliding_window(failed_records)
    b1_events = signals_to_unaggregated_events(b1_sigs, aggregator_label="B1")
    b2_events = aggregate_b2_naive(b1_sigs)
    b3_events = aggregate_b3_bounded(
        b1_sigs,
        max_span_seconds=b3_max_span,
        max_gap_seconds=b3_max_gap,
    )
    return {"B0": b0_events, "B1": b1_events, "B2": b2_events, "B3": b3_events}


def _micro_f1_from_counts(tp: int, fp: int, fn: int) -> float:
    denom = 2 * tp + fp + fn
    return (2.0 * tp / denom) if denom > 0 else 0.0


def _stratified_paired_bootstrap(
    evals_by_cfg: dict[str, list[ScenarioEvaluation]],
    meta_by_sid: dict[str, dict[str, Any]],
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """10,000 stratified paired bootstrap resamples (by F1–F8, preserving multiplicity weights)."""
    rng = random.Random(seed)
    cfgs = ("B0", "B1", "B2", "B3")
    pairs = (("B2", "B0"), ("B1", "B0"), ("B2", "B1"), ("B3", "B2"), ("B3", "B0"))

    # Group scenario indices by family
    sids = [ev.scenario_id for ev in evals_by_cfg["B0"]]
    fam_indices: dict[str, list[int]] = defaultdict(list)
    for idx, sid in enumerate(sids):
        fam_indices[meta_by_sid[sid]["family"]].append(idx)

    # Pre-extract lightweight (tp, fp, fn) tuples for fast exact resampling
    counts: dict[str, list[tuple[int, int, int]]] = {
        cfg: [(ev.tp, ev.fp, ev.fn) for ev in evals_by_cfg[cfg]]
        for cfg in cfgs
    }

    # Point estimates
    point_f1: dict[str, float] = {}
    for cfg in cfgs:
        tp = sum(x[0] for x in counts[cfg])
        fp = sum(x[1] for x in counts[cfg])
        fn = sum(x[2] for x in counts[cfg])
        point_f1[cfg] = _micro_f1_from_counts(tp, fp, fn)

    f1_samples: dict[str, list[float]] = {cfg: [] for cfg in cfgs}
    diff_samples: dict[str, list[float]] = {f"{a}_minus_{b}": [] for a, b in pairs}

    ordered_fams = [fam for fam, _ in FAMILIES]
    fam_lists = [fam_indices[f] for f in ordered_fams]

    for _ in range(n_resamples):
        sampled_indices: list[int] = []
        for idxs in fam_lists:
            sampled_indices.extend(rng.choices(idxs, k=len(idxs)))

        cur_f1: dict[str, float] = {}
        for cfg in cfgs:
            arr = counts[cfg]
            tp = fp = fn = 0
            for i in sampled_indices:
                t, p, n = arr[i]
                tp += t
                fp += p
                fn += n
            val = _micro_f1_from_counts(tp, fp, fn)
            cur_f1[cfg] = val
            f1_samples[cfg].append(val)

        for a, b in pairs:
            diff_samples[f"{a}_minus_{b}"].append(cur_f1[a] - cur_f1[b])

    def _ci_stats(vals: list[float], point: float) -> dict[str, Any]:
        s = sorted(vals)
        n = len(s)
        lo = s[int(0.025 * (n - 1))]
        hi = s[int(0.975 * (n - 1))]
        med = s[n // 2]
        return {
            "point": round(point, 6),
            "bootstrap_median": round(med, 6),
            "ci95_low": round(lo, 6),
            "ci95_high": round(hi, 6),
            "crosses_zero": bool(lo <= 0.0 <= hi),
        }

    return {
        "resamples": n_resamples,
        "seed": seed,
        "stratified_by": "family_F1_to_F8",
        "configs": {cfg: _ci_stats(f1_samples[cfg], point_f1[cfg]) for cfg in cfgs},
        "paired_differences": {
            f"{a}_minus_{b}": _ci_stats(diff_samples[f"{a}_minus_{b}"], point_f1[a] - point_f1[b])
            for a, b in pairs
        },
    }


def _summarize_config(
    evals: list[ScenarioEvaluation],
    meta_by_sid: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    overall = aggregate_micro_metrics(evals)
    by_fam: dict[str, list[ScenarioEvaluation]] = defaultdict(list)
    for ev in evals:
        by_fam[meta_by_sid[ev.scenario_id]["family"]].append(ev)
    family_table = {fam: asdict(aggregate_micro_metrics(by_fam[fam])) for fam, _ in FAMILIES}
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


def _canonical_event_signature(
    events: list[IncidentEvent],
    *,
    time_shift_sec: int = 0,
    ignore_group_names: bool = False,
) -> list[tuple[Any, ...]]:
    """Extract canonical event signatures for invariance comparison."""
    sigs = []
    for ev in events:
        gk = ("*", "*") if ignore_group_names else ev.group_key
        anchors = tuple(a - time_shift_sec for a in ev.signal_anchors_sec)
        sigs.append((gk, anchors, ev.support_log_ids))
    sigs.sort()
    return sigs


def _run_behavioral_invariance(
    test_dir: Path,
    scenarios_meta: list[dict[str, Any]],
    gold_by_sid: dict[str, list[ReferenceEvent]],
    *,
    b3_max_gap: int | None,
    b3_max_span: int | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run 20 fixed source scenarios x 5 transformations = 100 behavioral invariance variants."""
    by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in scenarios_meta:
        by_fam[item["family"]].append(item)

    selected_meta: list[dict[str, Any]] = []
    for fam, _ in FAMILIES:
        for idx in BEHAVIOR_SOURCE_INDICES[fam]:
            selected_meta.append(by_fam[fam][idx])

    rng = random.Random(BEHAVIOR_SEED)
    records: list[dict[str, Any]] = []
    summary_counts: dict[str, dict[str, dict[str, int]]] = defaultdict(
        lambda: defaultdict(lambda: {"pass": 0, "total": 0})
    )

    for item in selected_meta:
        sid = item["scenario_id"]
        fam = item["family"]
        csv_path = test_dir / "scenarios" / f"{sid}.csv"
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            orig_rows = list(csv.DictReader(fh))

        base_prep = preprocess_rows(orig_rows)
        base_out = _run_four_configs(base_prep.failed_records, b3_max_gap=b3_max_gap, b3_max_span=b3_max_span)
        golds = gold_by_sid[sid]
        base_eval = {cfg: evaluate_scenario(sid, golds, base_out[cfg], iou_threshold=0.50) for cfg in ("B0", "B1", "B2", "B3")}

        # Build the 5 transformations
        # 1) shuffle_rows
        v_shuffle = [dict(r) for r in orig_rows]
        rng.shuffle(v_shuffle)

        # 2) time_shift_plus_3m (+180s)
        v_shift = []
        for r in orig_rows:
            nr = dict(r)
            nr["timestamp"] = format_utc_iso(parse_utc_second(r["timestamp"]) + 180)
            v_shift.append(nr)

        # 3) valid_retransmission (duplicate ~25% of rows, min 2, with new row_ids)
        v_retrans = [dict(r) for r in orig_rows]
        k_dup = min(len(orig_rows), max(2, len(orig_rows) // 4))
        for j, r in enumerate(rng.sample(orig_rows, k=k_dup), start=1):
            dup = dict(r)
            dup["row_id"] = f"{r['row_id']}-RETX{j:02d}"
            v_retrans.append(dup)
        rng.shuffle(v_retrans)

        # 4) bijective_identity_rename
        users = sorted({r["username"] for r in orig_rows})
        ips = sorted({r["source_ip"] for r in orig_rows})
        u_map = {u: f"user_alias_{i:02d}" for i, u in enumerate(users, start=1)}
        ip_map = {ip: f"198.18.0.{i}" for i, ip in enumerate(ips, start=1)}
        v_rename = []
        for r in orig_rows:
            nr = dict(r)
            nr["username"] = u_map[r["username"]]
            nr["source_ip"] = ip_map[r["source_ip"]]
            v_rename.append(nr)
        renamed_golds = [
            ReferenceEvent(
                scenario_id=g.scenario_id,
                event_id=g.event_id,
                group_key=(u_map[g.group_key[0]], ip_map[g.group_key[1]]),
                support_log_ids=g.support_log_ids,
            )
            for g in golds
        ]

        # 5) add_unrelated_background (2 unrelated identities, each with 3 Failed + 2 Success -> strictly < K=5)
        min_ts = min(parse_utc_second(r["timestamp"]) for r in orig_rows)
        v_bg = [dict(r) for r in orig_rows]
        for u_idx, (bg_u, bg_ip) in enumerate((("bg_noise_a", "198.19.1.10"), ("bg_noise_b", "198.19.1.20")), start=1):
            for step in range(5):
                v_bg.append(
                    {
                        "row_id": f"{sid}-BGINJ-R{u_idx}{step}",
                        "log_id": f"{sid}-BGINJ-L{u_idx}{step}",
                        "timestamp": format_utc_iso(min_ts + step * 45 + u_idx * 10),
                        "username": bg_u,
                        "source_ip": bg_ip,
                        "status": "Failed" if step < 3 else "Success",
                        "device": "Linux",
                    }
                )
        rng.shuffle(v_bg)

        variants = (
            ("shuffle_rows", v_shuffle, golds, 0, False),
            ("time_shift_plus_3m", v_shift, golds, 180, False),
            ("valid_retransmission", v_retrans, golds, 0, False),
            ("bijective_identity_rename", v_rename, renamed_golds, 0, True),
            ("add_unrelated_background", v_bg, golds, 0, False),
        )

        for v_name, v_rows, v_golds, shift_sec, ignore_gk in variants:
            v_prep = preprocess_rows(v_rows)
            v_out = _run_four_configs(v_prep.failed_records, b3_max_gap=b3_max_gap, b3_max_span=b3_max_span)
            cfg_checks: dict[str, Any] = {}
            for cfg in ("B0", "B1", "B2", "B3"):
                v_ev = evaluate_scenario(sid, v_golds, v_out[cfg], iou_threshold=0.50)
                base_sig = _canonical_event_signature(base_out[cfg], time_shift_sec=0, ignore_group_names=ignore_gk)
                var_sig = _canonical_event_signature(v_out[cfg], time_shift_sec=shift_sec, ignore_group_names=ignore_gk)
                exact_inv = (var_sig == base_sig)
                metric_inv = (
                    v_ev.tp == base_eval[cfg].tp
                    and v_ev.fp == base_eval[cfg].fp
                    and v_ev.fn == base_eval[cfg].fn
                )
                # For time_shift_plus_3m, B0 buckets naturally change on boundary shifts; B1/B2/B3 must match exact_inv
                cfg_checks[cfg] = {
                    "exact_invariant": exact_inv,
                    "metric_invariant": metric_inv,
                    "base_tp_fp_fn": [base_eval[cfg].tp, base_eval[cfg].fp, base_eval[cfg].fn],
                    "variant_tp_fp_fn": [v_ev.tp, v_ev.fp, v_ev.fn],
                }
                summary_counts[v_name][cfg]["total"] += 1
                if exact_inv:
                    summary_counts[v_name][cfg]["pass"] += 1

            records.append(
                {
                    "variant_id": f"{sid}__{v_name}",
                    "source_scenario_id": sid,
                    "family": fam,
                    "pattern_tag": item["pattern_tag"],
                    "transformation": v_name,
                    "checks": cfg_checks,
                }
            )

    summary_out = {
        "source_scenario_count": len(selected_meta),
        "source_scenario_ids": [m["scenario_id"] for m in selected_meta],
        "total_variants": len(records),
        "by_transformation": {
            t_name: {
                cfg: {
                    "exact_invariant_count": d["pass"],
                    "total": d["total"],
                    "exact_invariant_rate": round(d["pass"] / d["total"], 4) if d["total"] else 0.0,
                }
                for cfg, d in cfg_map.items()
            }
            for t_name, cfg_map in summary_counts.items()
        },
    }
    return records, summary_out


def _write_casebook(
    out_path: Path,
    scenarios_meta: list[dict[str, Any]],
    evals_050: dict[str, dict[str, ScenarioEvaluation]],
    evals_070: dict[str, dict[str, ScenarioEvaluation]],
    preds_by_sid: dict[str, dict[str, list[IncidentEvent]]],
    gold_by_sid: dict[str, list[ReferenceEvent]],
) -> None:
    meta_by_sid = {m["scenario_id"]: m for m in scenarios_meta}

    # Pick representative cases deterministically from actual frozen test outcomes
    f3_case = next((m["scenario_id"] for m in scenarios_meta if m["family"] == "F3" and evals_050["B0"][m["scenario_id"]].fn > 0 and evals_050["B2"][m["scenario_id"]].tp > 0), None)
    f5_case = next((m["scenario_id"] for m in scenarios_meta if m["family"] == "F5" and len(evals_050["B0"][m["scenario_id"]].split_diagnostics) > 0 and evals_050["B2"][m["scenario_id"]].tp == 1), None)
    f5_b3_split = next((m["scenario_id"] for m in scenarios_meta if m["family"] == "F5" and len(evals_050["B3"][m["scenario_id"]].split_diagnostics) > 0), None)
    f6_bridge = next((m["scenario_id"] for m in scenarios_meta if m["family"] == "F6" and len(evals_050["B2"][m["scenario_id"]].overmerge_candidates) > 0), None)
    f6_b3_still_fn = next((m["scenario_id"] for m in scenarios_meta if m["family"] == "F6" and evals_050["B3"][m["scenario_id"]].fn > 0), None)
    f6_b3_iou70_drop = next(
        (
            m["scenario_id"]
            for m in scenarios_meta
            if m["family"] == "F6"
            and evals_050["B3"][m["scenario_id"]].tp == 2
            and evals_070["B3"][m["scenario_id"]].tp < 2
        ),
        None,
    )

    picks = [
        ("案例 1：F3 跨桶漏检（B0 失效 vs B2 检出）", f3_case),
        ("案例 2：F5 长活动拆分（B0 切碎 vs B2/B3 完整还原）", f5_case),
        ("案例 3：F6 邻近双活动桥接（B2 误合并 vs B3_gap_180 切分与回看污染权衡）", f6_b3_iou70_drop or f6_bridge),
    ]
    if f5_b3_split:
        picks.append(("案例 4：F5 长活动上 B3 拆分代价案例", f5_b3_split))
    if f6_b3_still_fn and f6_b3_still_fn != (f6_b3_iou70_drop or f6_bridge):
        picks.append(("案例 5：F6 上 B3 仍未完全解决的边界案例", f6_b3_still_fn))

    lines = [
        "# S6 冻结正式测试代表性案例账本（Casebook）",
        "",
        "以下案例全部来自已冻结的 160 条独立测试轨迹（`data/window_v2/test/`），用于直观解释 B0 / B1 / B2 / B3 (`B3_gap_180`) 在检出、重复告警、长活动拆分、桥接误合并与窗口层 600s 回看污染上的真实机制与权衡。",
        "",
    ]

    for title, sid in picks:
        if not sid:
            continue
        m = meta_by_sid[sid]
        golds = gold_by_sid[sid]
        lines.append(f"## {title} — `{sid}` (`{m['pattern_tag']}`)")
        lines.append("")
        lines.append(f"- **场景说明**：{m['description']}（CSV：`data/window_v2/test/scenarios/{sid}.csv`，共 {m['row_count']} 行）")
        ref_str = "; ".join(f"`{g.event_id}` ({g.group_key[0]}/{g.group_key[1]}, {len(g.support_log_ids)} 条失败)" for g in golds)
        lines.append(f"- **独立预设参考活动**：{ref_str}")
        lines.append("")
        lines.append("| 配置 | 预测事件数 | TP / FP / FN (`IoU≥0.50`) | F1 (`≥0.50`) | F1 (`≥0.70`) | 重复告警 | 误合并候选 | 拆分数 | 支持覆盖率 |")
        lines.append("|---|---:|---|---:|---:|---:|---:|---:|---:|")
        for cfg in ("B0", "B1", "B2", "B3"):
            e50 = evals_050[cfg][sid]
            e70 = evals_070[cfg][sid]
            cov = (
                sum(e50.support_coverage_by_gold.values()) / len(e50.support_coverage_by_gold)
                if e50.support_coverage_by_gold
                else 0.0
            )
            lines.append(
                f"| **{cfg}** | {e50.pred_count} | `{e50.tp} / {e50.fp} / {e50.fn}` | "
                f"`{e50.f1:.4f}` | `{e70.f1:.4f}` | {e50.duplicate_alerts} | "
                f"{len(e50.overmerge_candidates)} | {len(e50.split_diagnostics)} | `{cov:.3f}` |"
            )
        lines.append("")
        for cfg in ("B2", "B3"):
            e50 = evals_050[cfg][sid]
            pair_desc = ", ".join(f"{p.gold_event_id.split('-')[-1]}↔{p.pred_event_id} (IoU={p.iou:.3f})" for p in e50.matched_pairs) or "无匹配"
            om_desc = "; ".join(
                f"{c.pred_event_id} 覆盖 {[x[0].split('-')[-1] + ':' + str(x[1]) + '/' + str(x[2]) for x in c.per_gold_overlap]}"
                for c in e50.overmerge_candidates
            ) or "无"
            lines.append(f"- **{cfg} 配对与诊断**：配对 `[{pair_desc}]`；误合并候选：`{om_desc}`。")
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    test_dir = ROOT_DIR / "data" / "window_v2" / "test"
    manifest = _verify_frozen_manifest(test_dir)
    d5 = manifest["frozen_parameters"]["D5"]
    b3_max_gap = d5["max_gap_seconds"]
    b3_max_span = d5["max_span_seconds"]

    scenarios_meta, gold_by_sid = load_split_dataset(test_dir)
    meta_by_sid = {item["scenario_id"]: item for item in scenarios_meta}

    evals_050: dict[str, list[ScenarioEvaluation]] = {c: [] for c in ("B0", "B1", "B2", "B3")}
    evals_030: dict[str, list[ScenarioEvaluation]] = {c: [] for c in ("B0", "B1", "B2", "B3")}
    evals_070: dict[str, list[ScenarioEvaluation]] = {c: [] for c in ("B0", "B1", "B2", "B3")}
    preds_by_sid: dict[str, dict[str, list[IncidentEvent]]] = {}

    per_scenario_rows: list[dict[str, Any]] = []

    for item in scenarios_meta:
        sid = item["scenario_id"]
        fam = item["family"]
        prep = preprocess_csv(test_dir / "scenarios" / f"{sid}.csv")
        golds = gold_by_sid[sid]
        out = _run_four_configs(prep.failed_records, b3_max_gap=b3_max_gap, b3_max_span=b3_max_span)
        preds_by_sid[sid] = out

        for cfg in ("B0", "B1", "B2", "B3"):
            e50 = evaluate_scenario(sid, golds, out[cfg], iou_threshold=0.50)
            e30 = evaluate_scenario(sid, golds, out[cfg], iou_threshold=0.30)
            e70 = evaluate_scenario(sid, golds, out[cfg], iou_threshold=0.70)
            evals_050[cfg].append(e50)
            evals_030[cfg].append(e30)
            evals_070[cfg].append(e70)
            cov = (
                sum(e50.support_coverage_by_gold.values()) / len(e50.support_coverage_by_gold)
                if e50.support_coverage_by_gold
                else 0.0
            )
            per_scenario_rows.append(
                {
                    "scenario_id": sid,
                    "family": fam,
                    "pattern_tag": item["pattern_tag"],
                    "config": cfg,
                    "gold_count": e50.gold_count,
                    "pred_count": e50.pred_count,
                    "tp_050": e50.tp,
                    "fp_050": e50.fp,
                    "fn_050": e50.fn,
                    "f1_050": round(e50.f1, 6),
                    "f1_030": round(e30.f1, 6),
                    "f1_070": round(e70.f1, 6),
                    "duplicate_alerts": e50.duplicate_alerts,
                    "overmerge_candidates": len(e50.overmerge_candidates),
                    "split_gold_events": len(e50.split_diagnostics),
                    "normal_false_alarm": int(e50.gold_count == 0 and e50.pred_count > 0),
                    "mean_support_coverage": round(cov, 6),
                }
            )

    bootstrap = _stratified_paired_bootstrap(evals_050, meta_by_sid)
    behavior_records, behavior_summary = _run_behavioral_invariance(
        test_dir,
        scenarios_meta,
        gold_by_sid,
        b3_max_gap=b3_max_gap,
        b3_max_span=b3_max_span,
    )

    out_dir = ROOT_DIR / "reports" / "window_v2" / "s6_formal_experiment"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save per_scenario.csv
    csv_path = out_dir / "per_scenario.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(per_scenario_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_scenario_rows)

    # Save behavior_results.jsonl
    beh_path = out_dir / "behavior_results.jsonl"
    beh_path.write_text(
        "\n".join(json.dumps(rec, ensure_ascii=False) for rec in behavior_records) + "\n",
        encoding="utf-8",
    )

    # Save casebook.md
    evals_050_map = {cfg: {ev.scenario_id: ev for ev in lst} for cfg, lst in evals_050.items()}
    evals_070_map = {cfg: {ev.scenario_id: ev for ev in lst} for cfg, lst in evals_070.items()}
    casebook_path = out_dir / "casebook.md"
    _write_casebook(casebook_path, scenarios_meta, evals_050_map, evals_070_map, preds_by_sid, gold_by_sid)

    # Save summary.json
    primary_out = {cfg: _summarize_config(evals_050[cfg], meta_by_sid) for cfg in ("B0", "B1", "B2", "B3")}
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "split": "test_frozen",
        "manifest_frozen_at_utc": manifest["frozen_at_utc"],
        "scenario_count": len(scenarios_meta),
        "frozen_parameters": manifest["frozen_parameters"],
        "primary_iou_050": primary_out,
        "sensitivity_iou_030": {cfg: asdict(aggregate_micro_metrics(evals_030[cfg])) for cfg in ("B0", "B1", "B2", "B3")},
        "sensitivity_iou_070": {cfg: asdict(aggregate_micro_metrics(evals_070[cfg])) for cfg in ("B0", "B1", "B2", "B3")},
        "stratified_paired_bootstrap_10000": bootstrap,
        "behavioral_invariance_100": behavior_summary,
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Console report
    print("=== S6 Frozen Formal Experiment (160 test trajectories, IoU >= 0.50) ===")
    header = f"{'Config':<8} {'micro-F1':>8} {'95% CI':>19} {'P':>7} {'R':>7} {'TP/FP/FN':>13} {'Dup':>5} {'OverM':>6} {'Split':>6} {'FAR':>6} {'F1@0.30':>8} {'F1@0.70':>8}"
    print(header)
    print("-" * len(header))
    for cfg in ("B0", "B1", "B2", "B3"):
        ov = primary_out[cfg]["overall"]
        ci = bootstrap["configs"][cfg]
        ci_s = f"[{ci['ci95_low']:.4f}, {ci['ci95_high']:.4f}]"
        print(
            f"{cfg:<8} {ov['micro_f1']:>8.4f} {ci_s:>19} {ov['micro_precision']:>7.4f} {ov['micro_recall']:>7.4f} "
            f"{ov['tp']:>3}/{ov['fp']:<3}/{ov['fn']:<5} {ov['total_duplicate_alerts']:>5d} "
            f"{ov['total_overmerge_candidates']:>6d} {ov['total_split_gold_events']:>6d} "
            f"{ov['normal_false_alarm_rate']:>6.4f} "
            f"{summary['sensitivity_iou_030'][cfg]['micro_f1']:>8.4f} "
            f"{summary['sensitivity_iou_070'][cfg]['micro_f1']:>8.4f}"
        )
    print("\n=== Paired Differences (10,000 Stratified Bootstrap) ===")
    for k, v in bootstrap["paired_differences"].items():
        print(f"  {k:<12}: {v['point']:+.4f}  95% CI [{v['ci95_low']:+.4f}, {v['ci95_high']:+.4f}]  crosses_zero={v['crosses_zero']}")

    print("\n=== Behavioral Invariance (20 sources x 5 transforms = 100 variants) ===")
    for t_name, cfg_map in behavior_summary["by_transformation"].items():
        parts = [f"{c}={cfg_map[c]['exact_invariant_count']}/{cfg_map[c]['total']}" for c in ("B0", "B1", "B2", "B3")]
        print(f"  {t_name:<26}: " + "  ".join(parts))

    print(f"\nSaved -> {summary_path}")
    print(f"Saved -> {csv_path}")
    print(f"Saved -> {beh_path}")
    print(f"Saved -> {casebook_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
