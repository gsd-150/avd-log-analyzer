"""CLI runner for B1 multi-path verification (brute-force Oracle, Hypothesis, and SQL RANGE).

Usage (from repository root):
    python scripts/window_v2/verify_b1.py --sql-engine both --save-report
"""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from window_v2.detectors import detect_b1_sliding_window
from window_v2.oracle import diff_signals, oracle_b1_brute_force
from window_v2.preprocess import load_csv_rows, preprocess_csv, preprocess_rows
from window_v2.s3_cases import (
    build_trial_scenarios,
    generate_dirty_scenarios,
    generate_fixed_valid_scenarios,
)
from window_v2.sql_verifier import sql_b1_duckdb, sql_b1_sqlite3


def run_verification(sql_engine: str, valid_budget: int, dirty_budget: int) -> dict[str, Any]:
    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "sqlite3_version": sqlite3.sqlite_version,
        "sql_engine_requested": sql_engine,
        "b1_implemented": True,
        "v1_a01_and_trials": {},
        "v2_property_checks": {},
        "v3_sql_cross_check": {},
        "overall_pass": False,
    }

    # Check if B1 implementation is available
    try:
        detect_b1_sliding_window([])
    except NotImplementedError as exc:
        report["b1_implemented"] = False
        report["message"] = str(exc)
        return report

    # V1: A01 6/6 + bonus + 8 trial scenarios
    scenarios_dir = ROOT_DIR / "data" / "window_v2" / "verification" / "a01" / "scenarios"
    v1_failures: list[dict[str, Any]] = []
    a01_cases: list[tuple[str, list[dict[str, str]]]] = []
    for i in range(1, 7):
        sid = f"A01-0{i}"
        raw = load_csv_rows(scenarios_dir / f"{sid}.csv")
        a01_cases.append((sid, raw))

    trial_cases = build_trial_scenarios()
    for name, raw in a01_cases + trial_cases:
        prep = preprocess_rows(raw)
        diff = diff_signals(
            detect_b1_sliding_window(prep.failed_records),
            oracle_b1_brute_force(prep.failed_records),
        )
        if not diff["equal"]:
            v1_failures.append({"case": name, "diff": diff})

    report["v1_a01_and_trials"] = {
        "total_cases": len(a01_cases) + len(trial_cases),
        "mismatches": len(v1_failures),
        "samples": v1_failures[:5],
        "pass": len(v1_failures) == 0,
    }

    # V3: SQL RANGE cross-check on 6 A01 + 8 trials + 200 fixed valid
    fixed_200 = generate_fixed_valid_scenarios(count=200, seed=20261126)
    v3_cases = a01_cases + trial_cases + fixed_200
    engines_to_run: list[str] = []
    if sql_engine in ("sqlite3", "both"):
        engines_to_run.append("sqlite3")
    if sql_engine in ("duckdb", "both"):
        engines_to_run.append("duckdb")

    sql_summary: dict[str, Any] = {}
    v3_pass = True
    for engine in engines_to_run:
        mismatches: list[dict[str, Any]] = []
        if engine == "duckdb":
            try:
                import duckdb

                duckdb_ver = duckdb.__version__
            except Exception as exc:
                sql_summary["duckdb"] = {"available": False, "error": str(exc)}
                if sql_engine == "duckdb":
                    v3_pass = False
                continue
        for name, raw in v3_cases:
            prep = preprocess_rows(raw)
            b1 = detect_b1_sliding_window(prep.failed_records)
            sql_sigs = (
                sql_b1_sqlite3(prep.failed_records)
                if engine == "sqlite3"
                else sql_b1_duckdb(prep.failed_records)
            )
            diff = diff_signals(b1, sql_sigs)
            if not diff["equal"]:
                mismatches.append({"case": name, "diff": diff})
        entry: dict[str, Any] = {
            "available": True,
            "total_cases": len(v3_cases),
            "mismatches": len(mismatches),
            "samples": mismatches[:5],
            "pass": len(mismatches) == 0,
        }
        if engine == "duckdb":
            entry["version"] = duckdb_ver
        sql_summary[engine] = entry
        if mismatches:
            v3_pass = False

    report["v3_sql_cross_check"] = {"engines": sql_summary, "pass": v3_pass}

    # V2: Deterministic valid + dirty invariants (plus note on Hypothesis pytest suite)
    valid_cases = generate_fixed_valid_scenarios(count=valid_budget, seed=20261128)
    dirty_cases = generate_dirty_scenarios(count=dirty_budget, seed=20261129)
    v2_failures: list[dict[str, Any]] = []
    rng = random.Random(20261130)

    for name, raw in valid_cases:
        prep = preprocess_rows(raw)
        b1 = detect_b1_sliding_window(prep.failed_records)
        oracle = oracle_b1_brute_force(prep.failed_records)
        d1 = diff_signals(b1, oracle)
        if not d1["equal"]:
            v2_failures.append({"case": name, "check": "oracle", "diff": d1})
            continue
        shuf = list(raw)
        rng.shuffle(shuf)
        d2 = diff_signals(detect_b1_sliding_window(preprocess_rows(shuf).failed_records), b1)
        if not d2["equal"]:
            v2_failures.append({"case": name, "check": "order_invariance", "diff": d2})

    for name, raw in dirty_cases:
        prep = preprocess_rows(raw)
        b1 = detect_b1_sliding_window(prep.failed_records)
        oracle = oracle_b1_brute_force(prep.failed_records)
        d1 = diff_signals(b1, oracle)
        if not d1["equal"]:
            v2_failures.append({"case": name, "check": "dirty_oracle", "diff": d1})
            continue
        quarantined = set(prep.quarantined_log_ids)
        if any(not quarantined.isdisjoint(sig.support_log_ids) for sig in b1):
            v2_failures.append({"case": name, "check": "conflict_quarantine_leak"})

    report["v2_property_checks"] = {
        "valid_cases": len(valid_cases),
        "dirty_cases": len(dirty_cases),
        "mismatches": len(v2_failures),
        "samples": v2_failures[:5],
        "pass": len(v2_failures) == 0,
        "hypothesis_note": "Run `pytest tests/window_v2/test_b1_acceptance.py -v` on local host for full Hypothesis 2000+500 shrinking suite.",
    }

    report["overall_pass"] = (
        report["v1_a01_and_trials"]["pass"]
        and report["v2_property_checks"]["pass"]
        and report["v3_sql_cross_check"]["pass"]
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify hand-written B1 against V1/V2/V3.")
    parser.add_argument(
        "--sql-engine",
        choices=("sqlite3", "duckdb", "both"),
        default="both",
        help="SQL backend(s) for V3 RANGE verification.",
    )
    parser.add_argument("--valid-budget", type=int, default=2000)
    parser.add_argument("--dirty-budget", type=int, default=500)
    parser.add_argument("--save-report", action="store_true")
    args = parser.parse_args()

    report = run_verification(
        sql_engine=args.sql_engine,
        valid_budget=args.valid_budget,
        dirty_budget=args.dirty_budget,
    )

    if args.save_report:
        out_path = ROOT_DIR / "reports" / "window_v2" / "s3_b1_verification" / "b1_verification_report.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved report -> {out_path}")

    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["b1_implemented"]:
        print("\n[INFO] detect_b1_sliding_window raised NotImplementedError.")
        return 2
    return 0 if report["overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
