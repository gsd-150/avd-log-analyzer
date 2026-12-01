"""Unified input contract validation, deduplication, and conflict quarantine.

All study configurations (B0, B1, B2, B3, B2_opt) share this exact preprocessing layer.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

from .contracts import (
    FORBIDDEN_LABEL_COLUMNS,
    VALID_STATUSES,
    NormalizedLogRow,
    PreprocessCounters,
    PreprocessResult,
    format_utc_iso,
    parse_utc_second,
)


def load_csv_rows(csv_path: str | Path) -> list[dict[str, str]]:
    """Read a UTF-8 CSV file into raw row mappings without modifying values."""
    path = Path(csv_path)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            return []
        forbidden = FORBIDDEN_LABEL_COLUMNS.intersection(
            {name.strip() for name in reader.fieldnames if name}
        )
        if forbidden:
            raise ValueError(
                f"Forbidden label columns detected in {path.name}: {sorted(forbidden)}"
            )
        return [dict(row) for row in reader]


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def preprocess_rows(
    rows: Iterable[Mapping[str, Any]],
    *,
    reject_forbidden_columns: bool = True,
) -> PreprocessResult:
    """Clean, validate, deduplicate, and sort login log rows according to D1/D2.

    Order of operations (strictly order-independent):
    1. Reject inputs containing forbidden label/spec columns (label-leakage guardrail).
    2. Validate required fields, UTC second timestamp, and status; invalid rows are
       counted by reason and excluded without dropping the whole scenario.
    3. Group valid rows by `log_id`:
       - Identical payload across multiple `row_id`s -> keep one canonical copy
         (lexicographically smallest `row_id`) and increment `duplicate_retransmissions_dropped`.
       - Conflicting payloads for the same `log_id` -> quarantine ALL rows of that `log_id`
         (never silently overwrite by row order).
       - Distinct `log_id`s with identical payloads are kept as distinct attempts.
    4. Sort accepted records deterministically by `(username, source_ip, timestamp_sec, log_id)`.
    """
    total_rows = 0
    invalid_missing_field = 0
    invalid_timestamp = 0
    invalid_status = 0

    valid_by_log_id: dict[str, list[NormalizedLogRow]] = defaultdict(list)

    for raw in rows:
        total_rows += 1
        if reject_forbidden_columns:
            forbidden = FORBIDDEN_LABEL_COLUMNS.intersection(raw.keys())
            if forbidden:
                raise ValueError(
                    f"Forbidden label columns found in input row: {sorted(forbidden)}"
                )

        row_id = _clean_text(raw.get("row_id"))
        log_id = _clean_text(raw.get("log_id"))
        username = _clean_text(raw.get("username"))
        source_ip = _clean_text(raw.get("source_ip"))
        device = _clean_text(raw.get("device"))
        status = _clean_text(raw.get("status"))
        ts_raw = _clean_text(raw.get("timestamp"))

        if not row_id or not log_id or not username or not source_ip:
            invalid_missing_field += 1
            continue

        try:
            ts_sec = parse_utc_second(ts_raw)
        except ValueError:
            invalid_timestamp += 1
            continue

        if status not in VALID_STATUSES:
            invalid_status += 1
            continue

        valid_by_log_id[log_id].append(
            NormalizedLogRow(
                row_id=row_id,
                log_id=log_id,
                timestamp_sec=ts_sec,
                timestamp_iso=format_utc_iso(ts_sec),
                username=username,
                source_ip=source_ip,
                status=status,
                device=device,
            )
        )

    valid_rows_before_dedup = sum(len(group) for group in valid_by_log_id.values())
    accepted: list[NormalizedLogRow] = []
    quarantined_log_ids: list[str] = []
    duplicate_retransmissions_dropped = 0
    conflicted_rows_quarantined = 0

    for log_id, group in valid_by_log_id.items():
        fingerprints = {item.content_fingerprint for item in group}
        if len(fingerprints) == 1:
            canonical = min(group, key=lambda item: item.row_id)
            accepted.append(canonical)
            duplicate_retransmissions_dropped += len(group) - 1
        else:
            quarantined_log_ids.append(log_id)
            conflicted_rows_quarantined += len(group)

    accepted.sort(
        key=lambda item: (item.username, item.source_ip, item.timestamp_sec, item.log_id)
    )
    quarantined_log_ids.sort()

    failed = tuple(item for item in accepted if item.status == "Failed")
    success_count = len(accepted) - len(failed)

    counters = PreprocessCounters(
        total_rows=total_rows,
        valid_rows_before_dedup=valid_rows_before_dedup,
        accepted_unique_logs=len(accepted),
        accepted_failed_logs=len(failed),
        accepted_success_logs=success_count,
        duplicate_retransmissions_dropped=duplicate_retransmissions_dropped,
        conflicted_log_ids_quarantined=len(quarantined_log_ids),
        conflicted_rows_quarantined=conflicted_rows_quarantined,
        invalid_missing_field=invalid_missing_field,
        invalid_timestamp=invalid_timestamp,
        invalid_status=invalid_status,
    )

    return PreprocessResult(
        records=tuple(accepted),
        failed_records=failed,
        counters=counters,
        quarantined_log_ids=tuple(quarantined_log_ids),
    )


def preprocess_csv(csv_path: str | Path) -> PreprocessResult:
    """Load and preprocess a CSV scenario file under the unified D1/D2 contract."""
    return preprocess_rows(load_csv_rows(csv_path))
