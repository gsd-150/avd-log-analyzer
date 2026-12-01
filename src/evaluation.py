"""Evaluation helpers for the row-labeled demonstration dataset."""

from __future__ import annotations

import pandas as pd


def _expected_rules(value: object) -> set[str]:
    if pd.isna(value):
        return set()
    return {part.strip() for part in str(value).split("|") if part.strip()}


def _event_matches_row(event: pd.Series, row: pd.Series, rule_id: str) -> bool:
    timestamp = pd.Timestamp(row["timestamp"])
    if not (pd.Timestamp(event["start_time"]) <= timestamp <= pd.Timestamp(event["end_time"])):
        return False
    if rule_id == "R003":
        return str(event["source_ip"]) == str(row["source_ip"])
    event_users = {part.strip() for part in str(event["username"]).split(",")}
    return str(row["username"]) in event_users


def evaluate_labeled_rows(
    labeled_logs: pd.DataFrame, detections: pd.DataFrame
) -> dict[str, float | int]:
    """Compute transparent row-level precision/recall against expected_rule labels.

    A positive row counts as detected when at least one of its expected rules covers
    its timestamp and identity. A normal row counts as a false positive when a rule
    event covers its timestamp and matching user or IP. This is a small synthetic
    benchmark, not a production quality estimate.
    """

    required = {"timestamp", "username", "source_ip", "expected_anomaly", "expected_rule"}
    missing = required - set(labeled_logs.columns)
    if missing:
        raise ValueError(f"标注数据缺少字段：{', '.join(sorted(missing))}")

    data = labeled_logs.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce", format="mixed")
    data = data.loc[data["timestamp"].notna()].copy()
    positives = 0
    negatives = 0
    true_positive = 0
    false_positive = 0

    for _, row in data.iterrows():
        expected = _expected_rules(row["expected_rule"])
        is_positive = bool(row["expected_anomaly"]) and bool(expected)
        if is_positive:
            positives += 1
            matched = any(
                _event_matches_row(event, row, rule_id)
                for rule_id in expected
                for _, event in detections.loc[detections["rule_id"].eq(rule_id)].iterrows()
            )
            true_positive += int(matched)
            continue

        negatives += 1
        matched_normal = any(
            _event_matches_row(event, row, str(event["rule_id"]))
            for _, event in detections.iterrows()
        )
        false_positive += int(matched_normal)

    false_negative = positives - true_positive
    true_negative = negatives - false_positive
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / positives if positives else 0.0
    accuracy = (true_positive + true_negative) / (positives + negatives) if positives + negatives else 0.0
    return {
        "rows_evaluated": positives + negatives,
        "positive_rows": positives,
        "negative_rows": negatives,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_negative": true_negative,
        "precision": precision,
        "recall": recall,
        "accuracy": accuracy,
    }
