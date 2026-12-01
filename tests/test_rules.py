from datetime import datetime, timedelta

import pandas as pd

from src.rules import RulesConfig, detect_all_rules, detect_r001, detect_r002, detect_r003, detect_r004, detect_r005


def frame(rows):
    result = pd.DataFrame(rows, columns=["timestamp", "username", "source_ip", "status", "device"])
    result["timestamp"] = pd.to_datetime(result["timestamp"])
    return result


def row(time, user="alice", ip="45.1.1.1", status="Failed"):
    return (time, user, ip, status, "Windows")


def test_normal_office_login_does_not_trigger():
    data = frame([row(datetime(2026, 7, 10, 9), status="Success")])
    assert detect_all_rules(data).empty


def test_r001_five_failures_in_bucket_and_documents_bucket_boundary():
    base = datetime(2026, 7, 10, 9, 1)
    within_bucket = frame([row(base + timedelta(minutes=i)) for i in range(5)])
    assert len(detect_r001(within_bucket, RulesConfig())) == 1

    split_bucket = frame(
        [row(datetime(2026, 7, 10, 9, minute)) for minute in (8, 9, 10, 11, 12)]
    )
    assert detect_r001(split_bucket, RulesConfig()).empty


def test_r002_first_pair_is_medium_repeat_pair_is_low():
    data = frame(
        [
            row(datetime(2026, 7, 9, 9), "known", "10.0.0.1", "Success"),
            row(datetime(2026, 7, 10, 2), "known", "10.0.0.1", "Success"),
            row(datetime(2026, 7, 10, 3), "new", "20.0.0.1", "Success"),
        ]
    )
    detections = detect_r002(data, RulesConfig())
    risks = dict(zip(detections["username"], detections["risk_level"]))
    assert risks == {"known": "Low", "new": "Medium"}


def test_r003_requires_failed_ratio_and_honors_trusted_ip():
    base = datetime(2026, 7, 10, 12)
    malicious = frame(
        [row(base + timedelta(minutes=i), f"u{i}", "30.0.0.1", "Failed") for i in range(4)]
    )
    assert len(detect_r003(malicious, RulesConfig())) == 1

    gateway = frame(
        [row(base + timedelta(minutes=i), f"u{i}", "10.10.10.10", "Success") for i in range(4)]
    )
    assert detect_r003(gateway, RulesConfig()).empty

    trusted_but_failed = frame(
        [row(base + timedelta(minutes=i), f"u{i}", "10.10.10.10", "Failed") for i in range(4)]
    )
    config = RulesConfig(trusted_ips=frozenset({"10.10.10.10"}))
    assert detect_r003(trusted_but_failed, config).empty


def test_r004_failure_run_followed_by_success():
    base = datetime(2026, 7, 10, 9)
    data = frame(
        [row(base + timedelta(minutes=i), status="Failed") for i in range(3)]
        + [row(base + timedelta(minutes=5), status="Success")]
    )
    detection = detect_r004(data, RulesConfig()).iloc[0]
    assert detection["rule_id"] == "R004"
    assert detection["risk_level"] == "High"
    assert detection["count"] == 4
    assert "来源相同" in detection["evidence"]


def test_r005_different_slash_8_successes_in_short_window():
    base = datetime(2026, 7, 10, 11)
    data = frame(
        [
            row(base, "traveler", "10.20.30.40", "Success"),
            row(base + timedelta(minutes=20), "traveler", "45.80.12.9", "Success"),
        ]
    )
    detection = detect_r005(data, RulesConfig())
    assert list(detection["rule_id"]) == ["R005"]


def test_all_sample_rules_are_detected(sample_cleaned):
    detections = detect_all_rules(sample_cleaned, trusted_ips={"10.10.10.10"})
    assert set(detections["rule_id"]) == {"R001", "R002", "R003", "R004", "R005"}
