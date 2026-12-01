"""Detection algorithms for `window_v2`: fixed-bucket baseline (B0) and sliding window (B1)."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

from .contracts import (
    DEFAULT_THRESHOLD,
    DEFAULT_WINDOW_SECONDS,
    DetectionSignal,
    NormalizedLogRow,
    format_utc_iso,
)


def detect_b0_fixed_buckets(
    failed_records: Iterable[NormalizedLogRow],
    *,
    window_seconds: int = DEFAULT_WINDOW_SECONDS,
    threshold: int = DEFAULT_THRESHOLD,
) -> list[DetectionSignal]:
    """B0 baseline: UTC-aligned half-open fixed buckets [bucket_start, bucket_start + W).

    Expects preprocessed records (any non-'Failed' record is defensively skipped).
    Emits one DetectionSignal per (username, source_ip, bucket_start) with count >= K,
    carrying the full sorted tuple of support `log_id`s.
    """
    if window_seconds <= 0:
        raise ValueError("window_seconds must be positive")
    if threshold <= 0:
        raise ValueError("threshold must be positive")

    buckets: dict[tuple[tuple[str, str], int], list[NormalizedLogRow]] = defaultdict(list)
    for row in failed_records:
        if row.status != "Failed":
            continue
        bucket_start = (row.timestamp_sec // window_seconds) * window_seconds
        buckets[(row.group_key, bucket_start)].append(row)

    signals: list[DetectionSignal] = []
    for (group_key, bucket_start) in sorted(buckets.keys()):
        bucket_rows = buckets[(group_key, bucket_start)]
        if len(bucket_rows) >= threshold:
            support_ids = tuple(sorted(item.log_id for item in bucket_rows))
            signals.append(
                DetectionSignal(
                    detector="B0",
                    group_key=group_key,
                    anchor_time_sec=bucket_start,
                    anchor_time_iso=format_utc_iso(bucket_start),
                    window_start_sec=bucket_start,
                    window_end_sec=bucket_start + window_seconds,
                    count=len(support_ids),
                    support_log_ids=support_ids,
                )
            )
    return signals


def detect_b1_sliding_window(
    failed_records: Iterable[NormalizedLogRow],
    *,
    window_seconds: int = DEFAULT_WINDOW_SECONDS,
    threshold: int = DEFAULT_THRESHOLD,
) -> list[DetectionSignal]:
    """B1 closed sliding-window detector over integer UTC seconds.

    Contract (D1):
    - Group `failed_records` by `(username, source_ip)` and sort by `(timestamp_sec, log_id)`.
    - Group records sharing the same `timestamp_sec` into one timestamp group (anchor `t`).
    - Maintain a closed sliding window `[t - window_seconds, t]` (600s included, 601s excluded)
      using two pointers / deque over timestamp groups.
    - When total failed count in `[t - W, t]` is `>= threshold`, emit ONE `DetectionSignal`
      with `detector="B1"`, `anchor_time_sec=t`, `anchor_time_iso=format_utc_iso(t)`,
      `window_start_sec=t - window_seconds`, `window_end_sec=t`, `count=len(support_ids)`,
      and `support_log_ids=tuple(sorted(...))`.
    - Return signals sorted by `(group_key, anchor_time_sec)`.
    """

    if window_seconds <= 0:
        raise ValueError("window_seconds must be positive")
    if threshold <= 0:
        raise ValueError("threshold must be positive")

    # 1. Group failed records by (username, source_ip)
    grouped: dict[tuple[str, str], list[NormalizedLogRow]] = defaultdict(list)
    for row in failed_records:
        if row.status != "Failed":
            continue
        grouped[row.group_key].append(row)

    signals: list[DetectionSignal] = []

    # 2. Process each identity independently in deterministic (timestamp_sec, log_id) order
    for group_key in sorted(grouped.keys()):
        rows = sorted(
            grouped[group_key],
            key=lambda r: (r.timestamp_sec, r.log_id),
        )

        # 3. Compress same-second records into timestamp groups: [(t, [log_id_1, ...]), ...]
        time_groups: list[tuple[int, list[str]]] = []
        for row in rows:
            if time_groups and time_groups[-1][0] == row.timestamp_sec:
                time_groups[-1][1].append(row.log_id)
            else:
                time_groups.append((row.timestamp_sec, [row.log_id]))

        # 4. Maintain closed sliding window [t - window_seconds, t] with two pointers
        left = 0
        win_count = 0
        for right, (t, ids) in enumerate(time_groups):
            win_count += len(ids)

            while time_groups[left][0] < t - window_seconds:
                win_count -= len(time_groups[left][1])
                left += 1

            # 5. Emit one signal with all supporting log IDs when window count reaches threshold
            if win_count >= threshold:
                support_ids = tuple(
                    sorted(
                        log_id
                        for _, group_ids in time_groups[left : right + 1]
                        for log_id in group_ids
                    )
                )
                signals.append(
                    DetectionSignal(
                        detector="B1",
                        group_key=group_key,
                        anchor_time_sec=t,
                        anchor_time_iso=format_utc_iso(t),
                        window_start_sec=t - window_seconds,
                        window_end_sec=t,
                        count=win_count,
                        support_log_ids=support_ids,
                    )
                )

    # 6. Return signals sorted deterministically by (group_key, anchor_time_sec)
    signals.sort(key=lambda s: (s.group_key, s.anchor_time_sec))
    return signals
   
