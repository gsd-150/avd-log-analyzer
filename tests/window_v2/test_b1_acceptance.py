"""Acceptance test suite for B1 sliding window (`detect_b1_sliding_window`).

Covers:
- V1: A01 6/6 + A01-03 bonus ①/② + 8 trial scenarios vs independent brute-force Oracle;
- V2: Hypothesis property tests (2,000 valid + 500 dirty, fixed seed) checking Oracle equivalence,
      order invariance, retransmission invariance, bijective rename reversibility,
      cross-identity isolation, and conflict quarantine;
- V3: Independent SQL RANGE verification (`sqlite3` + optional `duckdb`) across
      6 A01 + 8 trial + 200 fixed valid inputs.

Run:
    pytest tests/window_v2/test_b1_acceptance.py -v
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

from window_v2.contracts import format_utc_iso
from window_v2.detectors import detect_b1_sliding_window
from window_v2.oracle import diff_signals, oracle_b1_brute_force
from window_v2.preprocess import load_csv_rows, preprocess_csv, preprocess_rows
from window_v2.s3_cases import (
    BASE_EPOCH_SEC,
    build_trial_scenarios,
    generate_fixed_valid_scenarios,
)
from window_v2.sql_verifier import sql_b1_duckdb, sql_b1_sqlite3


def _try_import_hypothesis():
    try:
        from hypothesis import given, settings, strategies as st  # type: ignore

        return given, settings, st
    except Exception:
        return None


def _try_duckdb_available() -> bool:
    try:
        import duckdb  # noqa: F401

        return True
    except Exception:
        return False


class TestB1AcceptanceV1AndV3(unittest.TestCase):
    def test_v1_a01_six_scenarios_and_bonus(self) -> None:
        expected_path = ROOT_DIR / "reports" / "window_v2" / "a01_preparation" / "expected_windows.json"
        expected_doc = json.loads(expected_path.read_text(encoding="utf-8"))
        scenarios_dir = ROOT_DIR / "data" / "window_v2" / "verification" / "a01" / "scenarios"

        for spec in expected_doc["results"]:
            sid = spec["scenario_id"]
            prep = preprocess_csv(scenarios_dir / f"{sid}.csv")
            actual = detect_b1_sliding_window(prep.failed_records)
            oracle = oracle_b1_brute_force(prep.failed_records)
            diff = diff_signals(actual, oracle)
            self.assertTrue(diff["equal"], msg=f"A01 {sid} B1 != Oracle: {diff}")

        # A01-03 bonus ① (601s -> 0 signals) & ② (same-second 6th failure -> 1 signal, 6 IDs)
        base_rows = load_csv_rows(scenarios_dir / "A01-03.csv")
        bonus1 = [dict(r) for r in base_rows]
        for r in bonus1:
            if r["log_id"] == "A01-03-L05":
                r["timestamp"] = "2026-10-28T09:10:01Z"
        p1 = preprocess_rows(bonus1)
        self.assertEqual(detect_b1_sliding_window(p1.failed_records), [])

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
        p2 = preprocess_rows(bonus2)
        b1_bonus2 = detect_b1_sliding_window(p2.failed_records)
        self.assertTrue(diff_signals(b1_bonus2, oracle_b1_brute_force(p2.failed_records))["equal"])
        self.assertEqual(len(b1_bonus2), 1)
        self.assertEqual(b1_bonus2[0].count, 6)

    def test_v1_and_v3_sqlite_on_8_trials_and_200_fixed(self) -> None:
        cases = build_trial_scenarios() + generate_fixed_valid_scenarios(count=200, seed=20261126)
        for name, raw_rows in cases:
            prep = preprocess_rows(raw_rows)
            b1 = detect_b1_sliding_window(prep.failed_records)
            oracle = oracle_b1_brute_force(prep.failed_records)
            sql = sql_b1_sqlite3(prep.failed_records)
            self.assertTrue(diff_signals(b1, oracle)["equal"], msg=f"{name} B1 != Oracle")
            self.assertTrue(diff_signals(b1, sql)["equal"], msg=f"{name} B1 != SQLite")

    @unittest.skipUnless(_try_duckdb_available(), "duckdb unavailable in current runtime")
    def test_v3_duckdb_on_a01_trials_and_200_fixed(self) -> None:
        scenarios_dir = ROOT_DIR / "data" / "window_v2" / "verification" / "a01" / "scenarios"
        for i in range(1, 7):
            prep = preprocess_csv(scenarios_dir / f"A01-0{i}.csv")
            b1 = detect_b1_sliding_window(prep.failed_records)
            duck = sql_b1_duckdb(prep.failed_records)
            self.assertTrue(diff_signals(b1, duck)["equal"], msg=f"A01-0{i} B1 != DuckDB")

        cases = build_trial_scenarios() + generate_fixed_valid_scenarios(count=200, seed=20261126)
        for name, raw_rows in cases:
            prep = preprocess_rows(raw_rows)
            b1 = detect_b1_sliding_window(prep.failed_records)
            duck = sql_b1_duckdb(prep.failed_records)
            self.assertTrue(diff_signals(b1, duck)["equal"], msg=f"{name} B1 != DuckDB")


_HYP = _try_import_hypothesis()
if _HYP is not None:
    _given, _settings, _st = _HYP

    _IDENTITIES = [
        ("alice", "192.0.2.10"),
        ("bob", "192.0.2.11"),
        ("carol", "192.0.2.12"),
    ]
    _RENAME_MAP = {
        ("alice", "192.0.2.10"): ("u_alpha", "198.51.100.1"),
        ("bob", "192.0.2.11"): ("u_beta", "198.51.100.2"),
        ("carol", "192.0.2.12"): ("u_gamma", "198.51.100.3"),
    }
    _REV_RENAME = {v: k for k, v in _RENAME_MAP.items()}

    _valid_event_st = _st.tuples(
        _st.sampled_from(_IDENTITIES),
        _st.integers(min_value=0, max_value=2400),
        _st.sampled_from(["Failed", "Failed", "Failed", "Failed", "Success"]),
        _st.sampled_from(["Windows", "macOS"]),
    )

    class TestB1HypothesisV2(unittest.TestCase):
        @_settings(max_examples=2000, derandomize=True, deadline=None)
        @_given(events=_st.lists(_valid_event_st, min_size=0, max_size=80))
        def test_v2_valid_inputs_2000_examples(self, events) -> None:
            rows = [
                {
                    "row_id": f"H-R{idx:03d}",
                    "log_id": f"H-L{idx:03d}",
                    "timestamp": format_utc_iso(BASE_EPOCH_SEC + offset),
                    "username": ident[0],
                    "source_ip": ident[1],
                    "status": status,
                    "device": device,
                }
                for idx, (ident, offset, status, device) in enumerate(events, start=1)
            ]
            prep = preprocess_rows(rows)
            b1 = detect_b1_sliding_window(prep.failed_records)
            oracle = oracle_b1_brute_force(prep.failed_records)
            self.assertTrue(diff_signals(b1, oracle)["equal"])

            # Invariant 1: Order invariance
            rev_prep = preprocess_rows(list(reversed(rows)))
            self.assertTrue(diff_signals(detect_b1_sliding_window(rev_prep.failed_records), b1)["equal"])

            # Invariant 2: Exact retransmission invariance
            if rows:
                dup = dict(rows[0])
                dup["row_id"] = "H-RETRANS-001"
                retrans_prep = preprocess_rows(rows + [dup])
                self.assertTrue(
                    diff_signals(detect_b1_sliding_window(retrans_prep.failed_records), b1)["equal"]
                )

            # Invariant 3: Bijective rename reversibility
            renamed_rows = [
                {
                    **r,
                    "username": _RENAME_MAP[(r["username"], r["source_ip"])][0],
                    "source_ip": _RENAME_MAP[(r["username"], r["source_ip"])][1],
                }
                for r in rows
            ]
            renamed_prep = preprocess_rows(renamed_rows)
            renamed_b1 = detect_b1_sliding_window(renamed_prep.failed_records)
            mapped_back = sorted(
                (_REV_RENAME[s.group_key], s.anchor_time_sec, s.count, s.support_log_ids)
                for s in renamed_b1
            )
            original_canon = sorted(
                (s.group_key, s.anchor_time_sec, s.count, s.support_log_ids) for s in b1
            )
            self.assertEqual(mapped_back, original_canon)

            # Invariant 4: Cross-identity isolation (unrelated identity burst cannot change original signals)
            extra = [
                {
                    "row_id": f"ISO-R{k}",
                    "log_id": f"ISO-L{k}",
                    "timestamp": format_utc_iso(BASE_EPOCH_SEC + k * 10),
                    "username": "outsider",
                    "source_ip": "203.0.113.99",
                    "status": "Failed",
                    "device": "Windows",
                }
                for k in range(1, 7)
            ]
            iso_prep = preprocess_rows(rows + extra)
            iso_b1 = [
                s
                for s in detect_b1_sliding_window(iso_prep.failed_records)
                if s.group_key != ("outsider", "203.0.113.99")
            ]
            self.assertTrue(diff_signals(iso_b1, b1)["equal"])

        @_settings(max_examples=500, derandomize=True, deadline=None)
        @_given(
            events=_st.lists(_valid_event_st, min_size=1, max_size=60),
            conflict_idx=_st.integers(min_value=0, max_value=59),
            bad_mode=_st.sampled_from(["naive_ts", "bad_status", "missing_user"]),
        )
        def test_v2_dirty_inputs_500_examples(self, events, conflict_idx, bad_mode) -> None:
            rows = [
                {
                    "row_id": f"D-R{idx:03d}",
                    "log_id": f"D-L{idx:03d}",
                    "timestamp": format_utc_iso(BASE_EPOCH_SEC + offset),
                    "username": ident[0],
                    "source_ip": ident[1],
                    "status": status,
                    "device": device,
                }
                for idx, (ident, offset, status, device) in enumerate(events, start=1)
            ]
            target = rows[conflict_idx % len(rows)]
            conflicting = dict(target)
            conflicting["row_id"] = "D-CONFLICT-ROW"
            conflicting["status"] = "Success" if target["status"] == "Failed" else "Failed"
            rows.append(conflicting)

            bad_row = {
                "row_id": "D-BAD-ROW",
                "log_id": "D-BAD-LOG",
                "timestamp": "2026-10-28T09:00:00" if bad_mode == "naive_ts" else "2026-10-28T09:00:00Z",
                "username": "" if bad_mode == "missing_user" else "alice",
                "source_ip": "192.0.2.10",
                "status": "Invalid" if bad_mode == "bad_status" else "Failed",
                "device": "Windows",
            }
            rows.append(bad_row)

            prep = preprocess_rows(rows)
            b1 = detect_b1_sliding_window(prep.failed_records)
            oracle = oracle_b1_brute_force(prep.failed_records)
            self.assertTrue(diff_signals(b1, oracle)["equal"])

            # Conflicted log_id MUST be completely quarantined and never appear in support_log_ids
            quarantined = set(prep.quarantined_log_ids)
            self.assertIn(target["log_id"], quarantined)
            for sig in b1:
                self.assertTrue(quarantined.isdisjoint(sig.support_log_ids))

            # Order invariance under dirty inputs
            rng = random.Random(20261126)
            shuffled = list(rows)
            rng.shuffle(shuffled)
            prep_shuf = preprocess_rows(shuffled)
            self.assertTrue(
                diff_signals(detect_b1_sliding_window(prep_shuf.failed_records), b1)["equal"]
            )


if __name__ == "__main__":
    unittest.main()
