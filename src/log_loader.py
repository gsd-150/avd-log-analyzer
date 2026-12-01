"""CSV loading and normalization for remote desktop login logs."""

from __future__ import annotations

from pathlib import Path
from typing import BinaryIO, TextIO

import pandas as pd

REQUIRED_COLUMNS = ("timestamp", "username", "source_ip", "status", "device")


class LogValidationError(ValueError):
    """Raised when an uploaded log does not satisfy the input contract."""


def _read_csv(source: str | Path | BinaryIO | TextIO) -> pd.DataFrame:
    try:
        return pd.read_csv(source)
    except (OSError, UnicodeDecodeError, pd.errors.ParserError) as exc:
        raise LogValidationError(f"无法读取 CSV：{exc}") from exc


def load_and_clean_logs(
    source: str | Path | BinaryIO | TextIO,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Read a CSV, validate its schema, and return cleaned rows plus statistics.

    All timestamps are treated as UTC-naive values. The project deliberately does
    not infer or convert time zones because the sample data contract requires one
    consistent UTC time zone.
    """

    frame = _read_csv(source)
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise LogValidationError(f"日志缺少必要字段：{', '.join(missing)}")

    original_count = len(frame)
    cleaned = frame.copy()

    # format="mixed" is supported by Pandas 2.x/3.x and handles realistic CSVs
    # containing more than one timestamp representation.
    cleaned["timestamp"] = pd.to_datetime(
        cleaned["timestamp"], errors="coerce", format="mixed"
    )
    invalid_time_mask = cleaned["timestamp"].isna()
    invalid_time_count = int(invalid_time_mask.sum())
    cleaned = cleaned.loc[~invalid_time_mask].copy()

    for column in ("username", "source_ip", "status", "device"):
        cleaned[column] = cleaned[column].astype("string").str.strip()

    missing_identity_mask = (
        cleaned["username"].isna()
        | cleaned["source_ip"].isna()
        | cleaned["username"].eq("")
        | cleaned["source_ip"].eq("")
    )
    invalid_identity_count = int(missing_identity_mask.sum())
    cleaned = cleaned.loc[~missing_identity_mask].copy()

    status_map = {"success": "Success", "failed": "Failed"}
    normalized = cleaned["status"].str.lower().map(status_map)
    cleaned["status"] = normalized.fillna(cleaned["status"])

    cleaned = cleaned.sort_values("timestamp", kind="stable").reset_index(drop=True)
    valid_count = len(cleaned)
    stats = {
        "original_count": original_count,
        "valid_count": valid_count,
        "deleted_count": original_count - valid_count,
        "invalid_time_count": invalid_time_count,
        "invalid_identity_count": invalid_identity_count,
    }
    return cleaned, stats
