"""Turn normalized rule detections into stable security incidents."""

from __future__ import annotations

import hashlib

import pandas as pd


INCIDENT_COLUMNS = [
    "incident_id",
    "rule_id",
    "rule_name",
    "risk_level",
    "username",
    "source_ip",
    "start_time",
    "end_time",
    "count",
    "evidence",
]


def _stable_incident_id(row: pd.Series) -> str:
    start = pd.Timestamp(row["start_time"]).floor("min").isoformat()
    identity = "|".join(
        [str(row["rule_id"]), str(row["username"]), str(row["source_ip"]), start]
    )
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:8].upper()
    return f"INC-{digest}"


def build_incidents(detections: pd.DataFrame) -> pd.DataFrame:
    """Assign deterministic IDs; re-running identical input produces identical IDs."""

    if detections.empty:
        return pd.DataFrame(columns=INCIDENT_COLUMNS)
    incidents = detections.copy()
    incidents.insert(
        0, "incident_id", incidents.apply(_stable_incident_id, axis=1)
    )
    incidents = incidents.drop_duplicates(subset="incident_id", keep="first")
    return incidents[INCIDENT_COLUMNS].reset_index(drop=True)
