"""Mutation Testing Runner (M1-M8) for `window_v2`.

Runs 8 isolated single-point fault injections in memory without altering source files,
verifies baseline reachability and mutant kill rate, and optionally writes
`reports/window_v2/s4_mutation_checks/mutation_checks.csv`.

Usage:
    python scripts/window_v2/run_mutation_checks.py --save-report
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Callable, Iterable

ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from window_v2.aggregate import aggregate_b2_naive
from window_v2.contracts import (
    DEFAULT_THRESHOLD,
    DEFAULT_WINDOW_SECONDS,
    DetectionSignal,
    IncidentEvent,
    NormalizedLogRow,
    PreprocessResult,
    format_utc_iso,
)
from window_v2.detectors import detect_b1_sliding_window
from window_v2.evaluation import (
    MatchedPair,
    ReferenceEvent,
    compute_iou,
    evaluate_scenario,
)
from window_v2.oracle import (
    diff_events,
    diff_signals,
    oracle_b1_brute_force,
    oracle_b2_pairwise,
)
from window_v2.preprocess import load_csv_rows, preprocess_csv, preprocess_rows
from window_v2.s3_cases import build_trial_scenarios


@dataclass
class MutationOutcome:
    mutation_id: str
    target_module: str
    fault_description: str
    probe_name: str
    baseline_passed: bool
    mutant_killed: bool
    status: str  # KILLED | SURVIVED | PENDING_IMPL | BASELINE_FAILED
    evidence: str


# --- Isolated mutant implementations (never modify real source files) ---


def _mutant_b1_strict_gt_k(
    failed_records: Iterable[NormalizedLogRow],
    *,
    window_seconds: int = DEFAULT_WINDOW_SECONDS,
    threshold: int = DEFAULT_THRESHOLD,
) -> list[DetectionSignal]:
    """M1: count > K instead of count >= K."""
    return detect_b1_sliding_window(
        failed_records,
        window_seconds=window_seconds,
        threshold=threshold + 1,
    )


def _mutant_b1_exclude_exact_600(
    failed_records: Iterable[NormalizedLogRow],
    *,
    window_seconds: int = DEFAULT_WINDOW_SECONDS,
    threshold: int = DEFAULT_THRESHOLD,
) -> list[DetectionSignal]:
    """M2: exclude exact 600s boundary (effective window W - 1)."""
    return detect_b1_sliding_window(
        failed_records,
        window_seconds=window_seconds - 1,
        threshold=threshold,
    )


def _mutant_b1_ignore_source_ip(
    failed_records: Iterable[NormalizedLogRow],
    *,
    window_seconds: int = DEFAULT_WINDOW_SECONDS,
    threshold: int = DEFAULT_THRESHOLD,
) -> list[DetectionSignal]:
    """M3: ignore source_ip by collapsing all IPs per username into one bucket."""
    collapsed = [
        NormalizedLogRow(
            row_id=r.row_id,
            log_id=r.log_id,
            timestamp_sec=r.timestamp_sec,
            timestamp_iso=r.timestamp_iso,
            username=r.username,
            source_ip="*",
            status=r.status,
            device=r.device,
        )
        for r in failed_records
    ]
    return detect_b1_sliding_window(
        collapsed, window_seconds=window_seconds, threshold=threshold
    )


def _mutant_b1_row_by_row_same_ts(
    failed_records: Iterable[NormalizedLogRow],
    *,
    window_seconds: int = DEFAULT_WINDOW_SECONDS,
    threshold: int = DEFAULT_THRESHOLD,
) -> list[DetectionSignal]:
    """M4: row-by-row counting at identical timestamps (no same-second grouping)."""
    grouped: dict[tuple[str, str], list[NormalizedLogRow]] = defaultdict(list)
    for row in failed_records:
        if row.status == "Failed":
            grouped[row.group_key].append(row)
    signals: list[DetectionSignal] = []
    for gk in sorted(grouped.keys()):
        rows = sorted(grouped[gk], key=lambda r: (r.timestamp_sec, r.log_id))
        left = 0
        for right, cur in enumerate(rows):
            while rows[left].timestamp_sec < cur.timestamp_sec - window_seconds:
                left += 1
            win_rows = rows[left : right + 1]
            if len(win_rows) >= threshold:
                support = tuple(sorted(r.log_id for r in win_rows))
                signals.append(
                    DetectionSignal(
                        detector="M4_MUTANT",
                        group_key=gk,
                        anchor_time_sec=cur.timestamp_sec,
                        anchor_time_iso=format_utc_iso(cur.timestamp_sec),
                        window_start_sec=cur.timestamp_sec - window_seconds,
                        window_end_sec=cur.timestamp_sec,
                        count=len(support),
                        support_log_ids=support,
                    )
                )
    return signals


def _mutant_preprocess_no_retrans_dedup(rows: list[dict[str, str]]) -> PreprocessResult:
    """M5: disable exact retransmission deduplication by rewriting duplicate log_ids."""
    seen: dict[str, int] = defaultdict(int)
    mutated: list[dict[str, str]] = []
    for r in rows:
        item = dict(r)
        lid = item["log_id"]
        seen[lid] += 1
        if seen[lid] > 1:
            item["log_id"] = f"{lid}__dup{seen[lid]}"
        mutated.append(item)
    return preprocess_rows(mutated)


def _mutant_preprocess_dedup_by_content(rows: list[dict[str, str]]) -> PreprocessResult:
    """M6: erroneously deduplicate distinct log_ids sharing identical payload."""
    seen_payloads: set[tuple[str, str, str, str, str]] = set()
    filtered: list[dict[str, str]] = []
    for r in rows:
        key = (r["timestamp"], r["username"], r["source_ip"], r["status"], r.get("device", ""))
        if key in seen_payloads:
            continue
        seen_payloads.add(key)
        filtered.append(r)
    return preprocess_rows(filtered)


def _mutant_b2_force_merge_disjoint(signals: Iterable[DetectionSignal]) -> list[IncidentEvent]:
    """M7: merge ALL B1 signals of the same identity even when support sets are disjoint."""
    by_group: dict[tuple[str, str], list[DetectionSignal]] = defaultdict(list)
    for sig in signals:
        by_group[sig.group_key].append(sig)
    events: list[IncidentEvent] = []
    idx = 1
    for gk in sorted(by_group.keys()):
        sigs = by_group[gk]
        anchors = tuple(sorted({s.anchor_time_sec for s in sigs}))
        support = tuple(sorted({lid for s in sigs for lid in s.support_log_ids}))
        events.append(
            IncidentEvent(
                aggregator="M7_MUTANT",
                event_id=f"M7-{idx:04d}",
                group_key=gk,
                start_time_sec=anchors[0],
                end_time_sec=anchors[-1],
                signal_anchors_sec=anchors,
                support_log_ids=support,
            )
        )
        idx += 1
    return events


def _mutant_matcher_double_count_tp(
    gold_events: list[ReferenceEvent],
    pred_events: list[IncidentEvent],
    iou_threshold: Fraction = Fraction(1, 2),
) -> int:
    """M8: buggy matcher that counts every eligible (gold, pred) pair without 1-to-1 cap."""
    tp = 0
    for g in gold_events:
        for p in pred_events:
            if g.group_key != p.group_key:
                continue
            inter, _, iou = compute_iou(p.support_log_ids, g.support_log_ids)
            if inter > 0 and iou >= iou_threshold:
                tp += 1
    return tp


# --- Mutation probes M1–M8 ---


def run_all_mutations() -> list[MutationOutcome]:
    scenarios_dir = ROOT_DIR / "data" / "window_v2" / "verification" / "a01" / "scenarios"
    trials = dict(build_trial_scenarios())
    outcomes: list[MutationOutcome] = []

    def check_b1_probe(
        mid: str,
        desc: str,
        probe_name: str,
        rows: list[dict[str, str]],
        mutant_fn: Callable[[Iterable[NormalizedLogRow]], list[DetectionSignal]],
    ) -> MutationOutcome:
        prep = preprocess_rows(rows)
        oracle = oracle_b1_brute_force(prep.failed_records)
        base_diff = diff_signals(detect_b1_sliding_window(prep.failed_records), oracle)
        mut_diff = diff_signals(mutant_fn(prep.failed_records), oracle)
        baseline_ok = bool(base_diff["equal"])
        killed = not bool(mut_diff["equal"])
        status = "KILLED" if (baseline_ok and killed) else ("BASELINE_FAILED" if not baseline_ok else "SURVIVED")
        evidence = (
            f"baseline_equal={baseline_ok}; mutant_missing={len(mut_diff['missing'])}, "
            f"mutant_extra={len(mut_diff['extra'])}, duplicate_actual={mut_diff['duplicate_actual']}"
        )
        return MutationOutcome(mid, "detectors.py (B1)", desc, probe_name, baseline_ok, killed, status, evidence)

    # M1: count > K on A01-01 (exact K=5)
    outcomes.append(
        check_b1_probe(
            "M1",
            "B1 threshold mutated from `count >= K` to `count > K`",
            "A01-01 (exact 5 failures)",
            load_csv_rows(scenarios_dir / "A01-01.csv"),
            _mutant_b1_strict_gt_k,
        )
    )

    # M2: exclude exact 600s on A01-03
    outcomes.append(
        check_b1_probe(
            "M2",
            "B1 boundary mutated to exclude exact 600s (`<= t - W`)",
            "A01-03 (exact 600s span)",
            load_csv_rows(scenarios_dir / "A01-03.csv"),
            _mutant_b1_exclude_exact_600,
        )
    )

    # M3: ignore source_ip on A01-04 (alice has 4 from .10 and 1 from .11)
    outcomes.append(
        check_b1_probe(
            "M3",
            "B1 identity grouping ignores `source_ip` (username only)",
            "A01-04 (4 fails ip1 + 1 fail ip2)",
            load_csv_rows(scenarios_dir / "A01-04.csv"),
            _mutant_b1_ignore_source_ip,
        )
    )

    # M4: same-second row-by-row counting on A01-03 bonus ② (6th fail at 09:10:00)
    a01_03_bonus2 = load_csv_rows(scenarios_dir / "A01-03.csv") + [
        {
            "row_id": "A01-03-R06",
            "log_id": "A01-03-L06",
            "timestamp": "2026-10-28T09:10:00Z",
            "username": "alice",
            "source_ip": "192.0.2.10",
            "status": "Failed",
            "device": "Windows",
        }
    ]
    outcomes.append(
        check_b1_probe(
            "M4",
            "B1 counts same-second records row-by-row instead of grouping by timestamp",
            "A01-03 bonus ② (same-second 6th failure)",
            a01_03_bonus2,
            _mutant_b1_row_by_row_same_ts,
        )
    )

    # M5: disable exact retransmission deduplication
    retrans_rows = [
        {"row_id": "R1", "log_id": "L1", "timestamp": "2026-10-28T09:00:00Z", "username": "alice", "source_ip": "192.0.2.10", "status": "Failed", "device": "Win"},
        {"row_id": "R2", "log_id": "L1", "timestamp": "2026-10-28T09:00:00Z", "username": "alice", "source_ip": "192.0.2.10", "status": "Failed", "device": "Win"},
        {"row_id": "R3", "log_id": "L2", "timestamp": "2026-10-28T09:01:00Z", "username": "alice", "source_ip": "192.0.2.10", "status": "Failed", "device": "Win"},
        {"row_id": "R4", "log_id": "L3", "timestamp": "2026-10-28T09:02:00Z", "username": "alice", "source_ip": "192.0.2.10", "status": "Failed", "device": "Win"},
        {"row_id": "R5", "log_id": "L4", "timestamp": "2026-10-28T09:03:00Z", "username": "alice", "source_ip": "192.0.2.10", "status": "Failed", "device": "Win"},
    ]
    base_m5 = preprocess_rows(retrans_rows)
    mut_m5 = _mutant_preprocess_no_retrans_dedup(retrans_rows)
    m5_base_ok = (base_m5.counters.accepted_unique_logs == 4 and base_m5.counters.duplicate_retransmissions_dropped == 1)
    m5_killed = not (mut_m5.counters.accepted_unique_logs == 4 and mut_m5.counters.duplicate_retransmissions_dropped == 1)
    outcomes.append(
        MutationOutcome(
            "M5",
            "preprocess.py",
            "Disable exact retransmission deduplication on identical `log_id`",
            "4 unique logs + 1 exact retransmission (must not reach K=5)",
            m5_base_ok,
            m5_killed,
            "KILLED" if (m5_base_ok and m5_killed) else "SURVIVED",
            f"baseline_unique={base_m5.counters.accepted_unique_logs}, mutant_unique={mut_m5.counters.accepted_unique_logs}",
        )
    )

    # M6: erroneously deduplicate distinct log_ids with identical payload
    distinct_same_payload = [
        {"row_id": f"R{i}", "log_id": f"L{i}", "timestamp": "2026-10-28T09:00:00Z", "username": "alice", "source_ip": "192.0.2.10", "status": "Failed", "device": "Win"}
        for i in range(1, 6)
    ]
    base_m6 = preprocess_rows(distinct_same_payload)
    mut_m6 = _mutant_preprocess_dedup_by_content(distinct_same_payload)
    m6_base_ok = base_m6.counters.accepted_unique_logs == 5
    m6_killed = mut_m6.counters.accepted_unique_logs != 5
    outcomes.append(
        MutationOutcome(
            "M6",
            "preprocess.py",
            "Deduplicate distinct `log_id`s by identical business payload",
            "5 distinct log_ids at identical second (must keep all 5)",
            m6_base_ok,
            m6_killed,
            "KILLED" if (m6_base_ok and m6_killed) else "SURVIVED",
            f"baseline_unique={base_m6.counters.accepted_unique_logs}, mutant_unique={mut_m6.counters.accepted_unique_logs}",
        )
    )

    # M7: B2 force-merge disjoint signals of same identity (T08 two bursts 601s apart)
    t08_sigs = detect_b1_sliding_window(preprocess_rows(trials["T08_two_bursts_gap_601s"]).failed_records)
    t08_oracle = oracle_b2_pairwise(t08_sigs)
    mut_m7 = _mutant_b2_force_merge_disjoint(t08_sigs)
    m7_mut_diff = diff_events(mut_m7, t08_oracle)
    try:
        base_b2 = aggregate_b2_naive(t08_sigs)
        m7_base_ok = bool(diff_events(base_b2, t08_oracle)["equal"])
        m7_killed = not bool(m7_mut_diff["equal"])
        m7_status = "KILLED" if (m7_base_ok and m7_killed) else ("BASELINE_FAILED" if not m7_base_ok else "SURVIVED")
        m7_evidence = f"baseline_events={len(base_b2)}, oracle_events={len(t08_oracle)}, mutant_events={len(mut_m7)}"
    except NotImplementedError:
        m7_base_ok = False
        m7_killed = not bool(m7_mut_diff["equal"])
        m7_status = "PENDING_IMPL"
        m7_evidence = f"aggregate_b2_naive raised NotImplementedError (oracle={len(t08_oracle)} vs mutant={len(mut_m7)})"
    outcomes.append(
        MutationOutcome(
            "M7",
            "aggregate.py (B2)",
            "B2 force-merges disjoint B1 signals of the same identity",
            "T08_two_bursts_gap_601s (2 disjoint bursts -> must stay 2 events)",
            m7_base_ok,
            m7_killed,
            m7_status,
            m7_evidence,
        )
    )

    # M8: matcher double-counts TP on A01-06 (1 pred P1 overlaps E1 and E2 at IoU=0.50 each)
    golds_a01_06 = [
        ReferenceEvent("A01-06", "A01-06-E1", ("alice", "192.0.2.10"), tuple(f"A01-06-L{i:02d}" for i in range(1, 6))),
        ReferenceEvent("A01-06", "A01-06-E2", ("alice", "192.0.2.10"), tuple(f"A01-06-L{i:02d}" for i in range(6, 11))),
    ]
    preds_a01_06 = [
        IncidentEvent(
            aggregator="B2",
            event_id="B2-0001",
            group_key=("alice", "192.0.2.10"),
            start_time_sec=0,
            end_time_sec=540,
            signal_anchors_sec=(0, 540),
            support_log_ids=tuple(f"A01-06-L{i:02d}" for i in range(1, 11)),
        )
    ]
    base_m8 = evaluate_scenario("A01-06", golds_a01_06, preds_a01_06, iou_threshold=Fraction(1, 2))
    mut_m8_tp = _mutant_matcher_double_count_tp(golds_a01_06, preds_a01_06, Fraction(1, 2))
    m8_base_ok = (base_m8.tp == 1 and base_m8.fp == 0 and base_m8.fn == 1)
    m8_killed = (mut_m8_tp != 1)
    outcomes.append(
        MutationOutcome(
            "M8",
            "evaluation.py (D4 matcher)",
            "Matcher double-counts TP when 1 prediction overlaps 2 gold events at IoU >= 0.50",
            "A01-06 overmerge (1 pred vs 2 gold at IoU=0.50 -> must cap at TP=1)",
            m8_base_ok,
            m8_killed,
            "KILLED" if (m8_base_ok and m8_killed) else "SURVIVED",
            f"baseline_tp={base_m8.tp} (fp={base_m8.fp}, fn={base_m8.fn}), mutant_tp={mut_m8_tp}",
        )
    )

    return outcomes


def main() -> int:
    parser = argparse.ArgumentParser(description="Run V4 mutation checks M1–M8.")
    parser.add_argument("--save-report", action="store_true")
    args = parser.parse_args()

    outcomes = run_all_mutations()
    killed_count = sum(1 for o in outcomes if o.status == "KILLED")
    pending_count = sum(1 for o in outcomes if o.status == "PENDING_IMPL")
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_mutations": len(outcomes),
        "killed": killed_count,
        "pending_impl": pending_count,
        "all_8_killed": killed_count == len(outcomes),
        "outcomes": [asdict(o) for o in outcomes],
    }

    if args.save_report:
        out_dir = ROOT_DIR / "reports" / "window_v2" / "s4_mutation_checks"
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_path = out_dir / "mutation_checks.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "mutation_id",
                    "target_module",
                    "fault_description",
                    "probe_name",
                    "baseline_passed",
                    "mutant_killed",
                    "status",
                    "evidence",
                ],
            )
            writer.writeheader()
            for o in outcomes:
                writer.writerow(asdict(o))
        json_path = out_dir / "mutation_checks_summary.json"
        json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved mutation report -> {csv_path}")

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if pending_count > 0:
        return 2
    return 0 if summary["all_8_killed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
