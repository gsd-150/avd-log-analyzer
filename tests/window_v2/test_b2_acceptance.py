"""Acceptance test suite for B2 connected-component aggregation (`aggregate_b2_naive`).

Covers:
- V1: A01 6/6 scenarios (exact match vs `expected_windows.json` and `oracle_b2_pairwise`);
- 8 edge trial scenarios (`T01..T08`, including `T08_two_bursts_gap_601s` non-merging check)
  + 200 fixed deterministic inputs vs `oracle_b2_pairwise`;
- Order-invariance on shuffled input signals;
- Optional Hypothesis property suite (1,000 examples, fixed seed) checking exact equivalence
  between inverted-index/DSU B2 and the independent pairwise B2 Oracle, plus
  signal-order invariance and no-phantom-log invariant.

Run:
    pytest tests/window_v2/test_b2_acceptance.py -v
"""

from __future__ import annotations

import json
import random
import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from window_v2.aggregate import aggregate_b2_naive
from window_v2.contracts import format_utc_iso
from window_v2.detectors import detect_b1_sliding_window
from window_v2.oracle import diff_events, oracle_b2_pairwise
from window_v2.preprocess import preprocess_csv, preprocess_rows
from window_v2.s3_cases import (
    BASE_EPOCH_SEC,
    build_trial_scenarios,
    generate_fixed_valid_scenarios,
)


def _try_import_hypothesis():
    try:
        from hypothesis import given, settings, strategies as st  # type: ignore

        return given, settings, st
    except Exception:
        return None


class TestB2Acceptance(unittest.TestCase):
    def test_a01_six_scenarios_match_expected_and_oracle_b2(self) -> None:
        expected_path = ROOT_DIR / "reports" / "window_v2" / "a01_preparation" / "expected_windows.json"
        expected_doc = json.loads(expected_path.read_text(encoding="utf-8"))
        scenarios_dir = ROOT_DIR / "data" / "window_v2" / "verification" / "a01" / "scenarios"

        for spec in expected_doc["results"]:
            sid = spec["scenario_id"]
            prep = preprocess_csv(scenarios_dir / f"{sid}.csv")
            b1_sigs = detect_b1_sliding_window(prep.failed_records)
            actual_b2 = aggregate_b2_naive(b1_sigs)
            oracle_b2 = oracle_b2_pairwise(b1_sigs)

            diff = diff_events(actual_b2, oracle_b2)
            self.assertTrue(diff["equal"], msg=f"A01 {sid} B2 != pairwise Oracle: {diff}")

            # Verify event_id sequence and aggregator tag
            for idx, ev in enumerate(actual_b2, start=1):
                self.assertEqual(ev.aggregator, "B2")
                self.assertEqual(ev.event_id, f"B2-{idx:04d}")
                self.assertEqual(ev.start_time_sec, ev.signal_anchors_sec[0])
                self.assertEqual(ev.end_time_sec, ev.signal_anchors_sec[-1])

    def test_trials_and_200_fixed_cases_match_pairwise_oracle(self) -> None:
        rng = random.Random(20261126)
        all_cases = build_trial_scenarios() + generate_fixed_valid_scenarios(count=200, seed=20261126)

        for name, raw_rows in all_cases:
            prep = preprocess_rows(raw_rows)
            b1_sigs = detect_b1_sliding_window(prep.failed_records)
            actual = aggregate_b2_naive(b1_sigs)
            oracle = oracle_b2_pairwise(b1_sigs)
            diff = diff_events(actual, oracle)
            self.assertTrue(diff["equal"], msg=f"{name} B2 != pairwise Oracle: {diff}")

            # Signal-order invariance
            shuffled = list(b1_sigs)
            rng.shuffle(shuffled)
            actual_shuf = aggregate_b2_naive(shuffled)
            self.assertEqual(actual_shuf, actual, msg=f"{name} B2 depends on signal order")

            # No-phantom-log invariant: every event log must come from input signals
            signal_logs = {lid for sig in b1_sigs for lid in sig.support_log_ids}
            for ev in actual:
                self.assertTrue(set(ev.support_log_ids).issubset(signal_logs))

        # Explicitly check T08 (two bursts separated by 601s MUST stay 2 separate events)
        t08_rows = dict(build_trial_scenarios())["T08_two_bursts_gap_601s"]
        t08_events = aggregate_b2_naive(detect_b1_sliding_window(preprocess_rows(t08_rows).failed_records))
        self.assertEqual(len(t08_events), 2)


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

    class TestB2Hypothesis(unittest.TestCase):
        @_settings(max_examples=1000, derandomize=True, deadline=None)
        @_given(events=_st.lists(_event_st, min_size=0, max_size=80))
        def test_b2_matches_pairwise_oracle_1000_examples(self, events) -> None:
            rows = [
                {
                    "row_id": f"HB2-R{idx:03d}",
                    "log_id": f"HB2-L{idx:03d}",
                    "timestamp": format_utc_iso(BASE_EPOCH_SEC + offset),
                    "username": ident[0],
                    "source_ip": ident[1],
                    "status": status,
                    "device": "Windows",
                }
                for idx, (ident, offset, status) in enumerate(events, start=1)
            ]
            prep = preprocess_rows(rows)
            b1_sigs = detect_b1_sliding_window(prep.failed_records)
            actual = aggregate_b2_naive(b1_sigs)
            oracle = oracle_b2_pairwise(b1_sigs)
            self.assertTrue(diff_events(actual, oracle)["equal"])
            # Reverse signal order invariance
            self.assertEqual(aggregate_b2_naive(list(reversed(b1_sigs))), actual)


if __name__ == "__main__":
    unittest.main()
