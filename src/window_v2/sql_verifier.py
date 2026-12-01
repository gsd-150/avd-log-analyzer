"""Independent SQL RANGE window verifier for cross-checking B1 against SQLite and DuckDB.

Scope note: SQL operates on the shared preprocessed failed_records
table; window framing (`RANGE BETWEEN W PRECEDING AND CURRENT ROW`), anchor deduplication,
and support `log_id` materialization are executed completely independently inside SQL.
"""

from __future__ import annotations

import sqlite3
from collections import OrderedDict
from typing import Iterable

from .contracts import (
    DEFAULT_THRESHOLD,
    DEFAULT_WINDOW_SECONDS,
    DetectionSignal,
    NormalizedLogRow,
    format_utc_iso,
)


def _build_b1_sql_query(window_seconds: int) -> str:
    """Build standard SQL RANGE window query (compatible with SQLite 3.50+ and DuckDB 2.0+)."""
    w = int(window_seconds)
    if w <= 0:
        raise ValueError("window_seconds must be positive")
    return f"""
    WITH windowed AS (
        SELECT
            username,
            source_ip,
            timestamp_sec AS anchor_time_sec,
            COUNT(*) OVER (
                PARTITION BY username, source_ip
                ORDER BY timestamp_sec
                RANGE BETWEEN {w} PRECEDING AND CURRENT ROW
            ) AS win_count
        FROM failed_logs
    ),
    qualified_anchors AS (
        SELECT DISTINCT
            username,
            source_ip,
            anchor_time_sec,
            win_count
        FROM windowed
        WHERE win_count >= ?
    )
    SELECT
        a.username,
        a.source_ip,
        a.anchor_time_sec,
        a.win_count,
        f.log_id
    FROM qualified_anchors a
    JOIN failed_logs f
      ON f.username = a.username
     AND f.source_ip = a.source_ip
     AND f.timestamp_sec BETWEEN a.anchor_time_sec - ? AND a.anchor_time_sec
    ORDER BY a.username, a.source_ip, a.anchor_time_sec, f.log_id
    """


def _rows_to_signals(
    joined_rows: Iterable[tuple[str, str, int, int, str]],
    *,
    detector_label: str,
    window_seconds: int,
) -> list[DetectionSignal]:
    grouped: OrderedDict[tuple[tuple[str, str], int, int], list[str]] = OrderedDict()
    for username, source_ip, anchor_sec, win_count, log_id in joined_rows:
        key = ((str(username), str(source_ip)), int(anchor_sec), int(win_count))
        grouped.setdefault(key, []).append(str(log_id))

    signals: list[DetectionSignal] = []
    for (group_key, anchor_sec, win_count), support_ids in grouped.items():
        if len(support_ids) != win_count:
            raise AssertionError(
                f"{detector_label} internal inconsistency at {group_key}@{anchor_sec}: "
                f"RANGE count={win_count} != joined support len={len(support_ids)}"
            )
        signals.append(
            DetectionSignal(
                detector=detector_label,
                group_key=group_key,
                anchor_time_sec=anchor_sec,
                anchor_time_iso=format_utc_iso(anchor_sec),
                window_start_sec=anchor_sec - window_seconds,
                window_end_sec=anchor_sec,
                count=win_count,
                support_log_ids=tuple(support_ids),
            )
        )
    return signals


def sql_b1_sqlite3(
    failed_records: Iterable[NormalizedLogRow],
    *,
    window_seconds: int = DEFAULT_WINDOW_SECONDS,
    threshold: int = DEFAULT_THRESHOLD,
) -> list[DetectionSignal]:
    """Independent V3 verifier using Python standard-library sqlite3 RANGE windows."""
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    query = _build_b1_sql_query(window_seconds)
    rows = [
        (row.log_id, row.username, row.source_ip, int(row.timestamp_sec))
        for row in failed_records
        if row.status == "Failed"
    ]

    conn = sqlite3.connect(":memory:")
    try:
        conn.execute(
            """
            CREATE TABLE failed_logs (
                log_id TEXT NOT NULL,
                username TEXT NOT NULL,
                source_ip TEXT NOT NULL,
                timestamp_sec INTEGER NOT NULL
            )
            """
        )
        conn.executemany(
            "INSERT INTO failed_logs (log_id, username, source_ip, timestamp_sec) VALUES (?, ?, ?, ?)",
            rows,
        )
        cursor = conn.execute(query, (int(threshold), int(window_seconds)))
        return _rows_to_signals(
            cursor.fetchall(),
            detector_label="SQL_SQLITE3_B1",
            window_seconds=window_seconds,
        )
    finally:
        conn.close()


def sql_b1_duckdb(
    failed_records: Iterable[NormalizedLogRow],
    *,
    window_seconds: int = DEFAULT_WINDOW_SECONDS,
    threshold: int = DEFAULT_THRESHOLD,
) -> list[DetectionSignal]:
    """Independent V3 verifier using DuckDB RANGE windows (runs on local host)."""
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    import duckdb  # Imported lazily so sqlite3 remains zero-dependency

    query = _build_b1_sql_query(window_seconds)
    rows = [
        (row.log_id, row.username, row.source_ip, int(row.timestamp_sec))
        for row in failed_records
        if row.status == "Failed"
    ]

    conn = duckdb.connect(":memory:")
    try:
        conn.execute(
            """
            CREATE TABLE failed_logs (
                log_id VARCHAR NOT NULL,
                username VARCHAR NOT NULL,
                source_ip VARCHAR NOT NULL,
                timestamp_sec BIGINT NOT NULL
            )
            """
        )
        if rows:
            conn.executemany(
                "INSERT INTO failed_logs (log_id, username, source_ip, timestamp_sec) VALUES (?, ?, ?, ?)",
                rows,
            )
        result = conn.execute(query, [int(threshold), int(window_seconds)]).fetchall()
        return _rows_to_signals(
            result,
            detector_label="SQL_DUCKDB_B1",
            window_seconds=window_seconds,
        )
    finally:
        conn.close()
