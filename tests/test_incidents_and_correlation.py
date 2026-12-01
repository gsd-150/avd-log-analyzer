from datetime import datetime

import pandas as pd

from src.correlation import correlate_incidents
from src.incident_builder import build_incidents


def detections():
    base = datetime(2026, 7, 10, 9)
    return pd.DataFrame(
        [
            {
                "rule_id": "R001",
                "rule_name": "短时间连续登录失败",
                "risk_level": "High",
                "username": "alice",
                "source_ip": "45.1.1.1",
                "start_time": base,
                "end_time": datetime(2026, 7, 10, 9, 4),
                "count": 5,
                "evidence": "失败 5 次",
            },
            {
                "rule_id": "R003",
                "rule_name": "同一 IP 尝试多个账户",
                "risk_level": "High",
                "username": "alice, bob, carol",
                "source_ip": "45.1.1.1",
                "start_time": base,
                "end_time": datetime(2026, 7, 10, 9, 5),
                "count": 6,
                "evidence": "尝试 3 个账户",
            },
        ]
    )


def test_incident_id_is_deterministic():
    first = build_incidents(detections())
    second = build_incidents(detections())
    assert first["incident_id"].tolist() == second["incident_id"].tolist()
    assert all(value.startswith("INC-") for value in first["incident_id"])


def test_related_rules_are_correlated_and_raise_confidence():
    events = correlate_incidents(build_incidents(detections()))
    assert len(events) == 1
    assert events.iloc[0]["rule_id"] == "R001+R003"
    assert events.iloc[0]["confidence"] == "High"
    assert events.iloc[0]["matched_rule_count"] == 2
