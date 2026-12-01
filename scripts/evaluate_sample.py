"""Run the rules against the labeled sample and print honest row-level metrics."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation import evaluate_labeled_rows
from src.log_loader import load_and_clean_logs
from src.rules import detect_all_rules


def main() -> None:
    labeled_path = ROOT / "data" / "test_logs_labeled.csv"
    labeled = pd.read_csv(labeled_path)
    cleaned, _ = load_and_clean_logs(labeled_path)
    detections = detect_all_rules(cleaned, trusted_ips={"10.10.10.10"})
    metrics = evaluate_labeled_rows(labeled, detections)
    for name, value in metrics.items():
        if isinstance(value, float):
            print(f"{name}: {value:.2%}")
        else:
            print(f"{name}: {value}")


if __name__ == "__main__":
    main()
