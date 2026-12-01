"""S2 unit tests: unified preprocessing contract (D1/D2) and B0 fixed-bucket baseline.

Uses standard-library `unittest` so tests run cleanly under both `python -m unittest`
and `pytest`.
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

from window_v2.contracts import parse_utc_second
from window_v2.detectors import detect_b0_fixed_buckets, detect_b1_sliding_window
from window_v2.preprocess import load_csv_rows, preprocess_csv, preprocess_rows


class TestPreprocessAndB0(unittest.TestCase):
    def test_parse_utc_second_contract(self) -> None:
        self.assertEqual(parse_utc_second("2026-10-28T09:00:00Z"), parse_utc_second("2026-10-28T09:00:00+00:00"))
        self.assertEqual(parse_utc_second("2026-10-28T09:00:00-00:00"), parse_utc_second("2026-10-28T09:00:00Z"))
        for bad in (
            "",
            "2026-10-28",
            "2026-10-28T09:00:00",        # naive timestamp forbidden
            "2026-10-28T09:00:00+08:00",  # non-UTC offset forbidden
            "2026-10-28T09:00:00.500Z",   # sub-second forbidden
            "not-a-timestamp",
        ):
            with self.assertRaises(ValueError, msg=f"Should reject {bad!r}"):
                parse_utc_second(bad)

    def test_a01_six_scenarios_match_expected_b0(self) -> None:
        expected_path = ROOT_DIR / "reports" / "window_v2" / "a01_preparation" / "expected_windows.json"
        expected_doc = json.loads(expected_path.read_text(encoding="utf-8"))
        scenarios = expected_doc["results"]
        scenarios_dir = ROOT_DIR / "data" / "window_v2" / "verification" / "a01" / "scenarios"

        self.assertEqual(len(scenarios), 6)
        for spec in scenarios:
            scenario_id = spec["scenario_id"]
            csv_path = scenarios_dir / f"{scenario_id}.csv"
            prep = preprocess_csv(csv_path)
            self.assertEqual(prep.counters.invalid_missing_field, 0)
            self.assertEqual(prep.counters.invalid_timestamp, 0)
            self.assertEqual(prep.counters.invalid_status, 0)
            self.assertEqual(prep.counters.conflicted_log_ids_quarantined, 0)

            b0_signals = detect_b0_fixed_buckets(prep.failed_records)
            expected_b0 = [b for b in spec["b0_buckets"] if b["qualified"]]
            self.assertEqual(len(b0_signals), len(expected_b0), msg=f"{scenario_id} B0 count mismatch")

            for actual_sig, exp_sig in zip(b0_signals, expected_b0):
                self.assertEqual(list(actual_sig.group_key), exp_sig["group_key"])
                self.assertEqual(actual_sig.anchor_time_iso, exp_sig["bucket_start"])
                self.assertEqual(actual_sig.count, exp_sig["count"])
                self.assertEqual(list(actual_sig.support_log_ids), exp_sig["support_log_ids"])

    def test_order_invariance_on_a01_and_b0(self) -> None:
        csv_path = ROOT_DIR / "data" / "window_v2" / "verification" / "a01" / "scenarios" / "A01-05.csv"
        raw_rows = load_csv_rows(csv_path)
        baseline_prep = preprocess_rows(raw_rows)
        baseline_b0 = detect_b0_fixed_buckets(baseline_prep.failed_records)

        reversed_prep = preprocess_rows(list(reversed(raw_rows)))
        self.assertEqual(baseline_prep, reversed_prep)
        self.assertEqual(baseline_b0, detect_b0_fixed_buckets(reversed_prep.failed_records))

        rng = random.Random(20261126)
        shuffled = list(raw_rows)
        rng.shuffle(shuffled)
        shuffled_prep = preprocess_rows(shuffled)
        self.assertEqual(baseline_prep, shuffled_prep)
        self.assertEqual(baseline_b0, detect_b0_fixed_buckets(shuffled_prep.failed_records))

    def test_d2_retransmission_dedup_vs_distinct_log_ids(self) -> None:
        rows = [
            # Exact retransmission of L1 with two different row_ids -> keep 1
            {
                "row_id": "R02",
                "log_id": "L1",
                "timestamp": "2026-10-28T09:01:00Z",
                "username": "alice",
                "source_ip": "192.0.2.10",
                "status": "Failed",
                "device": "Windows",
            },
            {
                "row_id": "R01",
                "log_id": "L1",
                "timestamp": "2026-10-28T09:01:00+00:00",
                "username": "alice",
                "source_ip": "192.0.2.10",
                "status": "Failed",
                "device": "Windows",
            },
            # Distinct log_id L2 with identical payload -> MUST NOT deduplicate by content
            {
                "row_id": "R03",
                "log_id": "L2",
                "timestamp": "2026-10-28T09:01:00Z",
                "username": "alice",
                "source_ip": "192.0.2.10",
                "status": "Failed",
                "device": "Windows",
            },
        ]
        res_forward = preprocess_rows(rows)
        res_reverse = preprocess_rows(list(reversed(rows)))
        self.assertEqual(res_forward, res_reverse)

        self.assertEqual(res_forward.counters.accepted_unique_logs, 2)
        self.assertEqual(res_forward.counters.duplicate_retransmissions_dropped, 1)
        self.assertEqual(res_forward.counters.conflicted_log_ids_quarantined, 0)
        self.assertEqual([r.log_id for r in res_forward.failed_records], ["L1", "L2"])
        self.assertEqual(res_forward.failed_records[0].row_id, "R01")

    def test_d2_conflicting_log_id_quarantines_all_versions(self) -> None:
        rows = [
            {
                "row_id": "R01",
                "log_id": "L_CONFLICT",
                "timestamp": "2026-10-28T09:01:00Z",
                "username": "alice",
                "source_ip": "192.0.2.10",
                "status": "Failed",
                "device": "Windows",
            },
            {
                "row_id": "R02",
                "log_id": "L_CONFLICT",
                "timestamp": "2026-10-28T09:02:00Z",  # conflicting timestamp
                "username": "alice",
                "source_ip": "192.0.2.10",
                "status": "Failed",
                "device": "Windows",
            },
            {
                "row_id": "R03",
                "log_id": "L_OK",
                "timestamp": "2026-10-28T09:03:00Z",
                "username": "alice",
                "source_ip": "192.0.2.10",
                "status": "Failed",
                "device": "Windows",
            },
        ]
        res = preprocess_rows(rows)
        res_rev = preprocess_rows(list(reversed(rows)))
        self.assertEqual(res, res_rev)
        self.assertEqual(res.quarantined_log_ids, ("L_CONFLICT",))
        self.assertEqual(res.counters.conflicted_log_ids_quarantined, 1)
        self.assertEqual(res.counters.conflicted_rows_quarantined, 2)
        self.assertEqual([r.log_id for r in res.records], ["L_OK"])

    def test_d2_invalid_rows_counted_by_reason_without_dropping_valid_rows(self) -> None:
        rows = [
            {"row_id": "R1", "log_id": "L1", "timestamp": "2026-10-28T09:00:00Z", "username": "", "source_ip": "192.0.2.10", "status": "Failed", "device": "Win"},
            {"row_id": "R2", "log_id": "L2", "timestamp": "2026-10-28T09:00:00", "username": "alice", "source_ip": "192.0.2.10", "status": "Failed", "device": "Win"},
            {"row_id": "R3", "log_id": "L3", "timestamp": "2026-10-28T09:00:00Z", "username": "alice", "source_ip": "192.0.2.10", "status": "Pending", "device": "Win"},
            {"row_id": "R4", "log_id": "L4", "timestamp": "2026-10-28T09:00:00Z", "username": "alice", "source_ip": "192.0.2.10", "status": "Success", "device": "Win"},
            {"row_id": "R5", "log_id": "L5", "timestamp": "2026-10-28T09:01:00Z", "username": "alice", "source_ip": "192.0.2.10", "status": "Failed", "device": "Win"},
        ]
        res = preprocess_rows(rows)
        self.assertEqual(res.counters.total_rows, 5)
        self.assertEqual(res.counters.invalid_missing_field, 1)
        self.assertEqual(res.counters.invalid_timestamp, 1)
        self.assertEqual(res.counters.invalid_status, 1)
        self.assertEqual(res.counters.accepted_unique_logs, 2)
        self.assertEqual(res.counters.accepted_failed_logs, 1)
        self.assertEqual(res.counters.accepted_success_logs, 1)

    def test_d2_forbidden_label_column_raises(self) -> None:
        rows = [
            {
                "row_id": "R1",
                "log_id": "L1",
                "timestamp": "2026-10-28T09:00:00Z",
                "username": "alice",
                "source_ip": "192.0.2.10",
                "status": "Failed",
                "device": "Windows",
                "episode_id": "E1",
            }
        ]
        with self.assertRaises(ValueError):
            preprocess_rows(rows)

    def test_b0_half_open_boundary_and_identity_isolation(self) -> None:
        # 4 fails in [09:00, 09:10) + 1 fail at exactly 09:10:00Z (belongs to [09:10, 09:20))
        # + 1 fail from different IP + 1 Success -> B0 must emit 0 signals.
        rows = [
            {"row_id": f"R{i}", "log_id": f"L{i}", "timestamp": f"2026-10-28T09:0{i}:00Z", "username": "alice", "source_ip": "192.0.2.10", "status": "Failed", "device": "Win"}
            for i in range(1, 5)
        ] + [
            {"row_id": "R5", "log_id": "L5", "timestamp": "2026-10-28T09:10:00Z", "username": "alice", "source_ip": "192.0.2.10", "status": "Failed", "device": "Win"},
            {"row_id": "R6", "log_id": "L6", "timestamp": "2026-10-28T09:05:00Z", "username": "alice", "source_ip": "192.0.2.11", "status": "Failed", "device": "Win"},
            {"row_id": "R7", "log_id": "L7", "timestamp": "2026-10-28T09:06:00Z", "username": "alice", "source_ip": "192.0.2.10", "status": "Success", "device": "Win"},
        ]
        res = preprocess_rows(rows)
        self.assertEqual(detect_b0_fixed_buckets(res.failed_records), [])

    def test_b1_entrypoint_is_exposed(self) -> None:
        self.assertTrue(callable(detect_b1_sliding_window))
        try:
            result = detect_b1_sliding_window([])
        except NotImplementedError:
            return
        self.assertEqual(result, [])


if __name__ == "__main__":
    unittest.main()
