"""Self-checks for the S3 verification harness (Oracle + SQL sqlite3/duckdb).

These tests verify that the independent Oracle and SQL verifiers agree with each other
and with A01 `expected_windows.json`.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from window_v2.oracle import diff_signals, oracle_b1_brute_force
from window_v2.preprocess import load_csv_rows, preprocess_csv, preprocess_rows
from window_v2.s3_cases import build_trial_scenarios, generate_fixed_valid_scenarios
from window_v2.sql_verifier import sql_b1_sqlite3


class TestS3HarnessSelfCheck(unittest.TestCase):
    def test_oracle_and_sqlite_match_a01_expected_b1(self) -> None:
        expected_path = ROOT_DIR / "reports" / "window_v2" / "a01_preparation" / "expected_windows.json"
        expected_doc = json.loads(expected_path.read_text(encoding="utf-8"))
        scenarios_dir = ROOT_DIR / "data" / "window_v2" / "verification" / "a01" / "scenarios"

        for spec in expected_doc["results"]:
            sid = spec["scenario_id"]
            prep = preprocess_csv(scenarios_dir / f"{sid}.csv")
            oracle_sigs = oracle_b1_brute_force(prep.failed_records)
            sql_sigs = sql_b1_sqlite3(prep.failed_records)

            expected_b1 = [a for a in spec["b1_all_anchors"] if a["qualified"]]
            self.assertEqual(len(oracle_sigs), len(expected_b1), msg=f"{sid} Oracle count mismatch")
            self.assertTrue(diff_signals(sql_sigs, oracle_sigs)["equal"], msg=f"{sid} SQL vs Oracle mismatch")

            for actual, exp in zip(oracle_sigs, expected_b1):
                self.assertEqual(list(actual.group_key), exp["group_key"])
                self.assertEqual(actual.anchor_time_iso, exp["anchor_time"])
                self.assertEqual(actual.count, exp["count"])
                self.assertEqual(list(actual.support_log_ids), exp["support_log_ids"])

    def test_a01_03_bonus_questions_in_oracle_and_sqlite(self) -> None:
        base_rows = load_csv_rows(
            ROOT_DIR / "data" / "window_v2" / "verification" / "a01" / "scenarios" / "A01-03.csv"
        )
        # Bonus 1: move L05 from 09:10:00Z to 09:10:01Z (601s gap -> 0 signals)
        bonus1 = [dict(r) for r in base_rows]
        for r in bonus1:
            if r["log_id"] == "A01-03-L05":
                r["timestamp"] = "2026-10-28T09:10:01Z"
        prep1 = preprocess_rows(bonus1)
        self.assertEqual(oracle_b1_brute_force(prep1.failed_records), [])
        self.assertEqual(sql_b1_sqlite3(prep1.failed_records), [])

        # Bonus 2: restore L05 to 09:10:00Z and add L06 at 09:10:00Z (1 signal, 6 IDs)
        bonus2 = [dict(r) for r in base_rows] + [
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
        prep2 = preprocess_rows(bonus2)
        o2 = oracle_b1_brute_force(prep2.failed_records)
        s2 = sql_b1_sqlite3(prep2.failed_records)
        self.assertEqual(len(o2), 1)
        self.assertEqual(o2[0].count, 6)
        self.assertEqual(
            o2[0].support_log_ids,
            ("A01-03-L01", "A01-03-L02", "A01-03-L03", "A01-03-L04", "A01-03-L05", "A01-03-L06"),
        )
        self.assertTrue(diff_signals(s2, o2)["equal"])

    def test_oracle_equals_sqlite_on_8_trials_and_200_fixed_cases(self) -> None:
        all_cases = build_trial_scenarios() + generate_fixed_valid_scenarios(count=200, seed=20261126)
        self.assertEqual(len(all_cases), 208)
        for name, raw_rows in all_cases:
            prep = preprocess_rows(raw_rows)
            oracle_sigs = oracle_b1_brute_force(prep.failed_records)
            sql_sigs = sql_b1_sqlite3(prep.failed_records)
            diff = diff_signals(sql_sigs, oracle_sigs)
            self.assertTrue(diff["equal"], msg=f"Case {name} mismatch: {diff}")


if __name__ == "__main__":
    unittest.main()
