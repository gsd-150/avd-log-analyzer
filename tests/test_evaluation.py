from pathlib import Path

import pandas as pd

from src.evaluation import evaluate_labeled_rows
from src.log_loader import load_and_clean_logs
from src.rules import detect_all_rules


def test_labeled_sample_has_no_missed_positive_rows():
    path = Path(__file__).resolve().parents[1] / "data" / "test_logs_labeled.csv"
    labeled = pd.read_csv(path)
    cleaned, _ = load_and_clean_logs(path)
    detections = detect_all_rules(cleaned, trusted_ips={"10.10.10.10"})
    metrics = evaluate_labeled_rows(labeled, detections)
    assert metrics["positive_rows"] > 0
    assert metrics["false_negative"] == 0
    assert metrics["recall"] == 1.0
