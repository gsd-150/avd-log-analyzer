"""Differential equivalence suite for `aggregate_b2_opt_interval` vs `B1 + B2_naive`.

Verifies 100% exact event-for-event, anchor-for-anchor, and support-log-ID equivalence
between `aggregate_b2_opt_interval(failed_records)` (O(n) interval sweep-line) and
`aggregate_b2_naive(detect_b1_sliding_window(failed_records))` across:
- Empty input & illegal parameter guards (`window_seconds <= 0`, `threshold <= 0`);
- A01 6/6 scenarios (including `aggregator == "B2_opt"` and `event_id == "B2_opt-XXXX"`);
- 8 edge trial scenarios (`T01..T08`, including 600s/601s boundaries & same-second grouping);
- 200 fixed deterministic valid scenarios + shuffled `failed_records` order invariance;
- ALL 160 frozen test trajectories (`data/window_v2/test/`);
- Optional Hypothesis 1,000-example property test on local host.

Run:
    pytest tests/window_v2/test_b2_opt_equivalence.py -v
"""

from __future__ import annotations

import os
import random
import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from window_v2.aggregate import aggregate_b2_naive, aggregate_b2_opt_interval
from window_v2.contracts import format_utc_iso
from window_v2.detectors import detect_b1_sliding_window
from window_v2.oracle import diff_events
from window_v2.preprocess import preprocess_csv, preprocess_rows
from window_v2.s3_cases import (
    BASE_EPOCH_SEC,
    build_trial_scenarios,
    generate_fixed_valid_scenarios,
)
from window_v2.synthetic_generator import load_split_dataset


def _try_import_hypothesis():
    if os.environ.get("AVD_SKIP_HYPOTHESIS") == "1":
        return None
    try:
        from hypothesis import given, settings, strategies as st  # type: ignore

        return given, settings, st
    except Exception:
        return None


class TestB2OptEquivalence(unittest.TestCase):
    def test_empty_and_parameter_guards(self) -> None:
        self.assertEqual(aggregate_b2_opt_interval([]), [])
        with self.assertRaises(ValueError):
            aggregate_b2_opt_interval([], window_seconds=0)
        with self.assertRaises(ValueError):
            aggregate_b2_opt_interval([], window_seconds=-10)
        with self.assertRaises(ValueError):
            aggregate_b2_opt_interval([], threshold=0)
        with self.assertRaises(ValueError):
            aggregate_b2_opt_interval([], threshold=-1)

    def test_a01_six_scenarios_match_b2_naive(self) -> None:
        a01_dir = ROOT_DIR / "data" / "window_v2" / "verification" / "a01" / "scenarios"
        for csv_path in sorted(a01_dir.glob("A01-*.csv")):
            prep = preprocess_csv(csv_path)
            ref_b2 = aggregate_b2_naive(detect_b1_sliding_window(prep.failed_records))
            opt_b2 = aggregate_b2_opt_interval(prep.failed_records)

            diff = diff_events(opt_b2, ref_b2)
            self.assertTrue(diff["equal"], msg=f"{csv_path.name} B2_opt != B2_naive: {diff}")
            for idx, ev in enumerate(opt_b2, start=1):
                self.assertEqual(ev.aggregator, "B2_opt")
                self.assertEqual(ev.event_id, f"B2_opt-{idx:04d}")
                self.assertEqual(ev.start_time_sec, ev.signal_anchors_sec[0])
                self.assertEqual(ev.end_time_sec, ev.signal_anchors_sec[-1])

    def test_trials_and_200_fixed_cases_match_b2_naive_and_order_invariant(self) -> None:
        rng = random.Random(20261127)
        all_cases = build_trial_scenarios() + generate_fixed_valid_scenarios(count=200, seed=20261127)

        for name, raw_rows in all_cases:
            prep = preprocess_rows(raw_rows)
            ref_b2 = aggregate_b2_naive(detect_b1_sliding_window(prep.failed_records))
            opt_b2 = aggregate_b2_opt_interval(prep.failed_records)
            diff = diff_events(opt_b2, ref_b2)
            self.assertTrue(diff["equal"], msg=f"{name} B2_opt != B2_naive: {diff}")

            shuffled = list(prep.failed_records)
            rng.shuffle(shuffled)
            self.assertEqual(aggregate_b2_opt_interval(shuffled), opt_b2, msg=f"{name} B2_opt order-dependent")

    def test_all_160_frozen_test_trajectories_match_b2_naive(self) -> None:
        test_dir = ROOT_DIR / "data" / "window_v2" / "test"
        scenarios_meta, _ = load_split_dataset(test_dir)
        self.assertEqual(len(scenarios_meta), 160)

        for item in scenarios_meta:
            sid = item["scenario_id"]
            prep = preprocess_csv(test_dir / "scenarios" / f"{sid}.csv")
            ref_b2 = aggregate_b2_naive(detect_b1_sliding_window(prep.failed_records))
            opt_b2 = aggregate_b2_opt_interval(prep.failed_records)
            diff = diff_events(opt_b2, ref_b2)
            self.assertTrue(diff["equal"], msg=f"Frozen test {sid} B2_opt != B2_naive: {diff}")

            # Verify exact event-by-event anchor & support alignment in deterministic order
            self.assertEqual(len(opt_b2), len(ref_b2))
            for ev_opt, ev_ref in zip(opt_b2, ref_b2):
                self.assertEqual(ev_opt.group_key, ev_ref.group_key)
                self.assertEqual(ev_opt.start_time_sec, ev_ref.start_time_sec)
                self.assertEqual(ev_opt.end_time_sec, ev_ref.end_time_sec)
                self.assertEqual(ev_opt.signal_anchors_sec, ev_ref.signal_anchors_sec)
                self.assertEqual(ev_opt.support_log_ids, ev_ref.support_log_ids)

    def test_non_default_window_and_threshold(self) -> None:
        all_cases = build_trial_scenarios()[:4]
        for name, raw_rows in all_cases:
            prep = preprocess_rows(raw_rows)
            for w, k in ((300, 3), (600, 4), (900, 6)):
                ref_b2 = aggregate_b2_naive(
                    detect_b1_sliding_window(prep.failed_records, window_seconds=w, threshold=k)
                )
                opt_b2 = aggregate_b2_opt_interval(
                    prep.failed_records, window_seconds=w, threshold=k
                )
                diff = diff_events(opt_b2, ref_b2)
                self.assertTrue(diff["equal"], msg=f"{name} (W={w}, K={k}) B2_opt != B2_naive: {diff}")


_HYP = _try_import_hypothesis()
if _HYP is not None:
    _given, _settings, _st = _HYP
    _IDENTITIES = [
        ("alice", "192.0.2.10"),
        ("bob", "192.0.2.11"),
        ("carol", "192.0.2.12"),
    ]
    _event_st = _st.tuples(
        _st.sampled_from(_IDENTITIES),
        _st.integers(min_value=0, max_value=2400),
        _st.sampled_from(["Failed", "Failed", "Failed", "Failed", "Success"]),
    )

    class TestB2OptHypothesis(unittest.TestCase):
        @_settings(max_examples=1000, derandomize=True, deadline=None)
        @_given(events=_st.lists(_event_st, min_size=0, max_size=80))
        def test_b2_opt_matches_b2_naive_1000_examples(self, events) -> None:
            rows = [
                {
                    "row_id": f"HB2O-R{idx:03d}",
                    "log_id": f"HB2O-L{idx:03d}",
                    "timestamp": format_utc_iso(BASE_EPOCH_SEC + offset),
                    "username": ident[0],
                    "source_ip": ident[1],
                    "status": status,
                    "device": "Windows",
                }
                for idx, (ident, offset, status) in enumerate(events, start=1)
            ]
            prep = preprocess_rows(rows)
            ref_b2 = aggregate_b2_naive(detect_b1_sliding_window(prep.failed_records))
            opt_b2 = aggregate_b2_opt_interval(prep.failed_records)
            self.assertTrue(diff_events(opt_b2, ref_b2)["equal"])
            self.assertEqual(aggregate_b2_opt_interval(list(reversed(prep.failed_records))), opt_b2)


if __name__ == "__main__":
    unittest.main()
