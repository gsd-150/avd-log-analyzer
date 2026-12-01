"""S4 harness and frozen D4 evaluation unit tests (Option C, IoU >= 0.50, micro-F1).

Verifies:
1. Independent `oracle_b2_pairwise` matches A01 6/6 `expected_windows.json` (`b2_components`).
2. D4 Option C exact 1-to-1 optimal matcher on:
   - A01-05 (B0 two 5-log buckets vs 13-log gold at 0.50 and 0.30 sensitivity; B2 13/13);
   - A01-06 (B2 single 10-log pred vs E1 & E2 at >=0.50 and >=0.70, plus 100% coverage & 1 overmerge);
   - Greedy failure counterexample (`A={a,b}`, `B={c,d}`, `P1={a,b,c,d}`, `P2={a}` -> 2 pairs);
   - Max-total-IoU selection (`0.8 + 0.7` beats `0.6 + 0.6`) and deterministic lex tie-break;
   - `100 gold / 20 pred` worked example (`IoU = 0.20` unmatched, `coverage = 20%`);
   - Two-scenario micro-F1 (`(1,0,0)` + `(0,0,9)` -> `micro-F1 = 2/11`, NOT macro 50%).
3. `aggregate_b2_naive` entrypoint is exposed and callable.
"""

from __future__ import annotations

import json
import sys
import unittest
from fractions import Fraction
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from window_v2.aggregate import aggregate_b2_naive, signals_to_unaggregated_events
from window_v2.contracts import IncidentEvent, format_utc_iso
from window_v2.detectors import detect_b0_fixed_buckets, detect_b1_sliding_window
from window_v2.evaluation import (
    ReferenceEvent,
    aggregate_micro_metrics,
    compute_iou,
    evaluate_scenario,
)
from window_v2.oracle import oracle_b2_pairwise
from window_v2.preprocess import preprocess_csv


class TestEvaluationAndS4Harness(unittest.TestCase):
    def test_oracle_b2_pairwise_matches_a01_expected_components(self) -> None:
        expected_path = ROOT_DIR / "reports" / "window_v2" / "a01_preparation" / "expected_windows.json"
        expected_doc = json.loads(expected_path.read_text(encoding="utf-8"))
        scenarios_dir = ROOT_DIR / "data" / "window_v2" / "verification" / "a01" / "scenarios"

        for spec in expected_doc["results"]:
            sid = spec["scenario_id"]
            prep = preprocess_csv(scenarios_dir / f"{sid}.csv")
            b1_sigs = detect_b1_sliding_window(prep.failed_records)
            oracle_b2 = oracle_b2_pairwise(b1_sigs)
            exp_comps = spec["b2_components"]

            self.assertEqual(len(oracle_b2), len(exp_comps), msg=f"{sid} B2 component count mismatch")
            for actual, exp in zip(oracle_b2, exp_comps):
                self.assertEqual(list(actual.group_key), exp["group_key"])
                self.assertEqual(
                    [format_utc_iso(ts) for ts in actual.signal_anchors_sec],
                    exp["input_anchor_times"],
                )
                self.assertEqual(list(actual.support_log_ids), exp["support_log_ids"])

    def test_d4_a01_05_b0_and_b2_at_050_and_030(self) -> None:
        scenarios_dir = ROOT_DIR / "data" / "window_v2" / "verification" / "a01" / "scenarios"
        prep = preprocess_csv(scenarios_dir / "A01-05.csv")
        gold = [
            ReferenceEvent(
                "A01-05",
                "A01-05-E1",
                ("alice", "192.0.2.10"),
                tuple(f"A01-05-L{i:02d}" for i in range(1, 14)),
            )
        ]

        # B0 produces two 5-log buckets -> IoU = 5/13 (~38.5%) each
        b0_events = signals_to_unaggregated_events(detect_b0_fixed_buckets(prep.failed_records))
        ev_b0_050 = evaluate_scenario("A01-05", gold, b0_events, iou_threshold=0.50)
        self.assertEqual((ev_b0_050.tp, ev_b0_050.fp, ev_b0_050.fn), (0, 2, 1))
        self.assertEqual(len(ev_b0_050.split_diagnostics), 1)
        self.assertAlmostEqual(ev_b0_050.support_coverage_by_gold["A01-05-E1"], 10 / 13)

        # At 0.30 sensitivity, both buckets qualify (5/13 >= 0.30), but strict 1-to-1 caps TP at 1
        ev_b0_030 = evaluate_scenario("A01-05", gold, b0_events, iou_threshold=0.30)
        self.assertEqual((ev_b0_030.tp, ev_b0_030.fp, ev_b0_030.fn), (1, 1, 0))
        self.assertEqual(ev_b0_030.duplicate_alerts, 1)

        # B2 (via oracle) produces 1 event with all 13 logs -> IoU = 1.0
        b2_events = oracle_b2_pairwise(detect_b1_sliding_window(prep.failed_records))
        ev_b2_050 = evaluate_scenario("A01-05", gold, b2_events, iou_threshold=0.50)
        self.assertEqual((ev_b2_050.tp, ev_b2_050.fp, ev_b2_050.fn), (1, 0, 0))
        self.assertAlmostEqual(ev_b2_050.f1, 1.0)

    def test_d4_a01_06_boundary_050_vs_070_and_overmerge(self) -> None:
        scenarios_dir = ROOT_DIR / "data" / "window_v2" / "verification" / "a01" / "scenarios"
        prep = preprocess_csv(scenarios_dir / "A01-06.csv")
        golds = [
            ReferenceEvent("A01-06", "A01-06-E1", ("alice", "192.0.2.10"), tuple(f"A01-06-L{i:02d}" for i in range(1, 6))),
            ReferenceEvent("A01-06", "A01-06-E2", ("alice", "192.0.2.10"), tuple(f"A01-06-L{i:02d}" for i in range(6, 11))),
        ]
        b2_events = oracle_b2_pairwise(detect_b1_sliding_window(prep.failed_records))

        # Inclusive >= 0.50: 1 TP (deterministic lex tie-break picks E1), 0 FP, 1 FN
        ev_050 = evaluate_scenario("A01-06", golds, b2_events, iou_threshold=0.50)
        self.assertEqual((ev_050.tp, ev_050.fp, ev_050.fn), (1, 0, 1))
        self.assertEqual(ev_050.matched_pairs[0].gold_event_id, "A01-06-E1")
        self.assertEqual(ev_050.matched_pairs[0].iou_exact, Fraction(1, 2))
        self.assertAlmostEqual(ev_050.precision, 1.0)
        self.assertAlmostEqual(ev_050.recall, 0.5)
        self.assertAlmostEqual(ev_050.f1, 2 / 3)
        self.assertAlmostEqual(ev_050.support_coverage_by_gold["A01-06-E1"], 1.0)
        self.assertAlmostEqual(ev_050.support_coverage_by_gold["A01-06-E2"], 1.0)
        self.assertEqual(len(ev_050.overmerge_candidates), 1)
        self.assertEqual(ev_050.overmerge_candidates[0].covered_gold_ids, ("A01-06-E1", "A01-06-E2"))
        self.assertEqual(ev_050.overmerge_candidates[0].review_status, "pending_manual_review")

        # Sensitivity >= 0.70: 0 TP, 1 FP, 2 FN
        ev_070 = evaluate_scenario("A01-06", golds, b2_events, iou_threshold=0.70)
        self.assertEqual((ev_070.tp, ev_070.fp, ev_070.fn), (0, 1, 2))

    def test_d4_option_c_beats_greedy_and_maximizes_total_iou(self) -> None:
        gk = ("alice", "192.0.2.10")
        # Example from avd_evaluation_decisions.mdx: greedy picks (P1, A) -> 1 pair; Option C finds 2 pairs!
        golds = [
            ReferenceEvent("S", "A", gk, ("a", "b")),
            ReferenceEvent("S", "B", gk, ("c", "d")),
        ]
        preds = [
            IncidentEvent("B2", "P1", gk, 0, 10, (0,), ("a", "b", "c", "d")),
            IncidentEvent("B2", "P2", gk, 0, 10, (0,), ("a",)),
        ]
        res = evaluate_scenario("S", golds, preds, iou_threshold=0.50)
        self.assertEqual((res.tp, res.fp, res.fn), (2, 0, 0))
        pairs = {(p.gold_event_id, p.pred_event_id) for p in res.matched_pairs}
        self.assertEqual(pairs, {("A", "P2"), ("B", "P1")})

        # Same cardinality (2 pairs), higher total exact IoU must win (0.8+0.8=1.6 vs 0.5+0.5=1.0)
        golds4 = [
            ReferenceEvent("S4", "G1", gk, ("1", "2", "3", "4")),
            ReferenceEvent("S4", "G2", gk, ("3", "4", "5", "6")),
        ]
        preds4 = [
            IncidentEvent("B2", "P1", gk, 0, 0, (0,), ("1", "2", "3", "4", "5")),
            IncidentEvent("B2", "P2", gk, 0, 0, (0,), ("2", "3", "4", "5", "6")),
        ]
        res4 = evaluate_scenario("S4", golds4, preds4, iou_threshold=0.50)
        self.assertEqual((res4.tp, res4.fp, res4.fn), (2, 0, 0))
        pairs4 = {(p.gold_event_id, p.pred_event_id) for p in res4.matched_pairs}
        self.assertEqual(pairs4, {("G1", "P1"), ("G2", "P2")})

        # Exact tie on cardinality AND total IoU -> deterministic lex tie-break picks (G1, P1) + (G2, P2)
        golds_tie = [
            ReferenceEvent("ST", "G1", gk, ("a", "b")),
            ReferenceEvent("ST", "G2", gk, ("a", "b")),
        ]
        preds_tie = [
            IncidentEvent("B2", "P1", gk, 0, 0, (0,), ("a", "b")),
            IncidentEvent("B2", "P2", gk, 0, 0, (0,), ("a", "b")),
        ]
        res_tie = evaluate_scenario("ST", golds_tie, preds_tie, iou_threshold=0.50)
        self.assertEqual(
            [(p.gold_event_id, p.pred_event_id) for p in res_tie.matched_pairs],
            [("G1", "P1"), ("G2", "P2")],
        )

    def test_v6_worked_example_100_gold_20_pred_and_micro_f1(self) -> None:
        gk = ("alice", "192.0.2.10")
        gold_100 = [ReferenceEvent("W", "G1", gk, tuple(f"L{i:03d}" for i in range(1, 101)))]
        pred_20 = [IncidentEvent("B2", "P1", gk, 0, 0, (0,), tuple(f"L{i:03d}" for i in range(1, 21)))]
        inter, union, iou = compute_iou(pred_20[0].support_log_ids, gold_100[0].support_log_ids)
        self.assertEqual((inter, union, iou), (20, 100, Fraction(1, 5)))
        ev = evaluate_scenario("W", gold_100, pred_20, iou_threshold=0.50)
        self.assertEqual((ev.tp, ev.fp, ev.fn), (0, 1, 1))
        self.assertAlmostEqual(ev.support_coverage_by_gold["G1"], 0.20)

        # Two-scenario micro-F1 worked example: (1,0,0) + (0,0,9) -> 2/11 (not macro 0.5)
        sc_a = evaluate_scenario(
            "SA",
            [ReferenceEvent("SA", "GA1", gk, ("a",))],
            [IncidentEvent("B2", "PA1", gk, 0, 0, (0,), ("a",))],
        )
        sc_b = evaluate_scenario(
            "SB",
            [ReferenceEvent("SB", f"GB{i}", gk, (f"b{i}",)) for i in range(1, 10)],
            [],
        )
        summary = aggregate_micro_metrics([sc_a, sc_b])
        self.assertEqual((summary.tp, summary.fp, summary.fn), (1, 0, 9))
        self.assertAlmostEqual(summary.micro_f1, 2 / 11)

    def test_b2_entrypoint_is_exposed(self) -> None:
        self.assertTrue(callable(aggregate_b2_naive))
        try:
            res = aggregate_b2_naive([])
        except NotImplementedError:
            return
        self.assertEqual(res, [])


if __name__ == "__main__":
    unittest.main()
