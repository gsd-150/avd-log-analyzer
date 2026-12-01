"""Lightweight cross-rule correlation and confidence scoring."""

from __future__ import annotations

import hashlib
from datetime import timedelta

import pandas as pd


CORRELATED_COLUMNS = [
    "incident_id",
    "rule_id",
    "rule_name",
    "risk_level",
    "confidence",
    "matched_rule_count",
    "username",
    "source_ip",
    "start_time",
    "end_time",
    "count",
    "evidence",
    "child_incident_ids",
]


def _user_set(value: object) -> set[str]:
    return {part.strip() for part in str(value).split(",") if part.strip()}


def _compatible(group: list[dict], candidate: dict, window: timedelta) -> bool:
    if str(group[0]["source_ip"]) != str(candidate["source_ip"]):
        return False
    latest_end = max(pd.Timestamp(item["end_time"]) for item in group)
    if pd.Timestamp(candidate["start_time"]) - latest_end > window:
        return False
    candidate_users = _user_set(candidate["username"])
    group_users = set().union(*(_user_set(item["username"]) for item in group))
    includes_multi_account_rule = candidate["rule_id"] == "R003" or any(
        item["rule_id"] == "R003" for item in group
    )
    return bool(candidate_users & group_users) or includes_multi_account_rule


def _composite_id(child_ids: list[str]) -> str:
    digest = hashlib.sha256("|".join(sorted(child_ids)).encode("utf-8")).hexdigest()
    return f"INC-{digest[:8].upper()}"


def _merge_group(group: list[dict]) -> dict:
    if len(group) == 1:
        item = group[0]
        return {
            **item,
            "confidence": "High" if item["rule_id"] == "R004" else "Medium",
            "matched_rule_count": 1,
            "child_incident_ids": item["incident_id"],
        }

    child_ids = [str(item["incident_id"]) for item in group]
    rule_ids = sorted({str(item["rule_id"]) for item in group})
    rule_names = [str(item["rule_name"]) for item in group]
    users = sorted(set().union(*(_user_set(item["username"]) for item in group)))
    evidence_parts = [f"{item['rule_id']}：{item['evidence']}" for item in group]
    return {
        "incident_id": _composite_id(child_ids),
        "rule_id": "+".join(rule_ids),
        "rule_name": "跨规则关联：" + "；".join(dict.fromkeys(rule_names)),
        "risk_level": "High",
        "confidence": "High",
        "matched_rule_count": len(rule_ids),
        "username": ", ".join(users),
        "source_ip": str(group[0]["source_ip"]),
        "start_time": min(pd.Timestamp(item["start_time"]) for item in group),
        "end_time": max(pd.Timestamp(item["end_time"]) for item in group),
        "count": max(int(item["count"]) for item in group),
        "evidence": " | ".join(evidence_parts),
        "child_incident_ids": ", ".join(child_ids),
    }


def correlate_incidents(
    incidents: pd.DataFrame, window_minutes: int = 15
) -> pd.DataFrame:
    """Merge nearby same-source incidents when their users/rules are compatible."""

    if incidents.empty:
        return pd.DataFrame(columns=CORRELATED_COLUMNS)

    records = incidents.sort_values(["source_ip", "start_time"], kind="stable").to_dict(
        orient="records"
    )
    groups: list[list[dict]] = []
    window = timedelta(minutes=window_minutes)
    for record in records:
        target = next(
            (group for group in reversed(groups) if _compatible(group, record, window)),
            None,
        )
        if target is None:
            groups.append([record])
        else:
            target.append(record)

    correlated = pd.DataFrame([_merge_group(group) for group in groups])
    return correlated[CORRELATED_COLUMNS].sort_values(
        ["start_time", "incident_id"], kind="stable"
    ).reset_index(drop=True)
