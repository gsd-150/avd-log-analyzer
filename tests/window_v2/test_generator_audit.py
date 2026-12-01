"""Unit tests verifying detector-independence and Oracle auditability of synthetic_generator."""

from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from window_v2.contracts import FORBIDDEN_LABEL_COLUMNS
from window_v2.synthetic_generator import CSV_COLUMNS, audit_dataset_with_oracle, generate_split


class TestSyntheticGeneratorAudit(unittest.TestCase):
    def test_generator_source_never_imports_detectors_or_aggregators(self) -> None:
        source_path = SRC_DIR / "window_v2" / "synthetic_generator.py"
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn("detectors", node.module)
                self.assertNotIn("aggregate", node.module)
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn("detectors", alias.name)
                    self.assertNotIn("aggregate", alias.name)

    def test_csv_columns_contain_zero_forbidden_label_columns(self) -> None:
        self.assertTrue(FORBIDDEN_LABEL_COLUMNS.isdisjoint(CSV_COLUMNS))

    def test_dev_and_test_specs_are_disjoint_in_ids_and_dates(self) -> None:
        dev = generate_split("dev")
        test = generate_split("test")
        self.assertEqual(len(dev), 80)
        self.assertEqual(len(test), 160)
        self.assertTrue({s.scenario_id for s in dev}.isdisjoint({s.scenario_id for s in test}))
        # All dev timestamps in Nov 2026, all test timestamps in Dec 2026+
        self.assertTrue(all(r["timestamp"].startswith("2026-11-") for s in dev for r in s.rows))
        self.assertTrue(all(r["timestamp"].startswith("2026-12-") for s in test for r in s.rows))

    def test_dev_dataset_passes_independent_oracle_audit(self) -> None:
        dev_dir = ROOT_DIR / "data" / "window_v2" / "dev"
        if not (dev_dir / "manifest.json").exists():
            self.skipTest("data/window_v2/dev not generated yet")
        audit = audit_dataset_with_oracle(dev_dir)
        self.assertTrue(audit["pass"], msg=f"Dev oracle audit failed: {audit}")


if __name__ == "__main__":
    unittest.main()
