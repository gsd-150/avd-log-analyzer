"""Event aggregation algorithms for `window_v2` (B2, B3, B2_opt, and unaggregated adapter)."""

from __future__ import annotations

from typing import Iterable

from .contracts import (
    DEFAULT_THRESHOLD,
    DEFAULT_WINDOW_SECONDS,
    DetectionSignal,
    IncidentEvent,
    NormalizedLogRow,
)


def signals_to_unaggregated_events(
    signals: Iterable[DetectionSignal],
    *,
    aggregator_label: str | None = None,
) -> list[IncidentEvent]:
    """Wrap each DetectionSignal as a standalone IncidentEvent (used for B0 and raw B1 eval)."""
    ordered = sorted(
        signals,
        key=lambda sig: (
            sig.group_key,
            sig.anchor_time_sec,
            tuple(sorted(sig.support_log_ids)),
        ),
    )
    events: list[IncidentEvent] = []
    for idx, sig in enumerate(ordered, start=1):
        label = aggregator_label if aggregator_label is not None else sig.detector
        support = tuple(sorted(sig.support_log_ids))
        events.append(
            IncidentEvent(
                aggregator=label,
                event_id=f"{label}-{idx:04d}",
                group_key=sig.group_key,
                start_time_sec=sig.anchor_time_sec,
                end_time_sec=sig.anchor_time_sec,
                signal_anchors_sec=(sig.anchor_time_sec,),
                support_log_ids=support,
            )
        )
    return events


def aggregate_b2_naive(
    signals: Iterable[DetectionSignal],
) -> list[IncidentEvent]:
    """B2 shared-evidence connected-component aggregation via inverted index and Union-Find.

    Contract:
    - Replays ONLY `signals` (never adds logs that do not appear in any signal).
    - Strictly isolates by `group_key = (username, source_ip)`.
    - Within each `group_key`, two signals are connected if they share at least one `log_id`.
      Use an inverted index (`log_id -> list[signal_idx]`) plus BFS/DFS or Union-Find (DSU)
      to find all connected components of signals.
    - For each connected component:
      * `signal_anchors_sec`: sorted tuple of unique anchor timestamps in the component;
      * `start_time_sec = signal_anchors_sec[0]`, `end_time_sec = signal_anchors_sec[-1]`;
      * `support_log_ids`: sorted tuple of the union of `support_log_ids` across the component.
    - Sort all resulting events deterministically by
      `(group_key, start_time_sec, end_time_sec, support_log_ids)` and assign
      `aggregator="B2"`, `event_id=f"B2-{idx:04d}"` (1-based).
    """
    def find(parent: list[int], x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(parent: list[int], a: int, b: int) -> None:
        root_a = find(parent, a)
        root_b = find(parent, b)
        if root_a != root_b:
            parent[root_b] = root_a

    # 1. Partition signals strictly by group_key (single pass, generator-safe)
    grouped = {}
    for sig in signals:
        grouped.setdefault(sig.group_key, []).append(sig)

    pending = []

    # 2. Build inverted index per identity and merge connected components
    for group_key, group_signals in grouped.items():
        parent = list(range(len(group_signals)))

        # Inverted index: log_id -> [signal_idx, ...]
        log_to_indices = {}
        for idx, sig in enumerate(group_signals):
            for log_id in sig.support_log_ids:
                log_to_indices.setdefault(log_id, []).append(idx)

        # Union all signals sharing a support log_id
        for indices in log_to_indices.values():
            first = indices[0]
            for other in indices[1:]:
                union(parent, first, other)

        # Group signals by component root
        components = {}
        for idx, sig in enumerate(group_signals):
            root = find(parent, idx)
            components.setdefault(root, []).append(sig)

        # 3. Materialize component summary tuples before deterministic global sorting
        for comp in components.values():
            anchors = tuple(
                sorted({sig.anchor_time_sec for sig in comp})
            )
            support_ids = tuple(
                sorted(
                    {
                        lid
                        for sig in comp
                        for lid in sig.support_log_ids
                    }
                )
            )
            pending.append(
                (
                    group_key,
                    anchors[0],
                    anchors[-1],
                    support_ids,
                    anchors,
                )
            )

    # 4. Sort globally for deterministic event IDs
    pending.sort(
        key=lambda item: (item[0], item[1], item[2], item[3])
    )

    events: list[IncidentEvent] = []
    for idx, (
        group_key,
        start_sec,
        end_sec,
        support_ids,
        anchors,
    ) in enumerate(pending, start=1):
        events.append(
            IncidentEvent(
                aggregator="B2",
                event_id=f"B2-{idx:04d}",
                group_key=group_key,
                start_time_sec=start_sec,
                end_time_sec=end_sec,
                signal_anchors_sec=anchors,
                support_log_ids=support_ids,
            )
        )
    return events



def aggregate_b3_bounded(
    signals: Iterable[DetectionSignal],
    *,
    max_span_seconds: int | None = None,
    max_gap_seconds: int | None = None,
) -> list[IncidentEvent]:
    """B3 bounded session-closure aggregation with optional max span and inter-anchor gap bounds."""

    # 1. Validate bounds
    if (
        (max_span_seconds is not None and max_span_seconds < 0)
        or (max_gap_seconds is not None and max_gap_seconds < 0)
    ):
        raise ValueError(
            "max_span_seconds and max_gap_seconds must be >= 0 or None."
        )

    def _seal(group_key, anchors, support):
        sorted_anchors = tuple(sorted(anchors))
        sorted_support = tuple(sorted(support))
        return (
            group_key,
            sorted_anchors[0],
            sorted_anchors[-1],
            sorted_support,
            sorted_anchors,
        )

    # 2. Partition signals strictly by identity (single pass, generator-safe)
    grouped = {}
    for sig in signals:
        grouped.setdefault(sig.group_key, []).append(sig)

    pending = []

    # 3. Sort within each identity and scan sequentially with session closure
    for group_key, group_signals in grouped.items():
        ordered = sorted(
            group_signals,
            key=lambda sig: (
                sig.anchor_time_sec,
                tuple(sorted(sig.support_log_ids)),
            ),
        )

        first = ordered[0]
        session_start = first.anchor_time_sec
        last_anchor = first.anchor_time_sec
        anchors = {first.anchor_time_sec}
        support = set(first.support_log_ids)

        for sig in ordered[1:]:
            shares_evidence = bool(
                support.intersection(sig.support_log_ids)
            )
            within_span = (
                max_span_seconds is None
                or sig.anchor_time_sec - session_start <= max_span_seconds
            )
            within_gap = (
                max_gap_seconds is None
                or sig.anchor_time_sec - last_anchor <= max_gap_seconds
            )

            if shares_evidence and within_span and within_gap:
                last_anchor = sig.anchor_time_sec
                anchors.add(sig.anchor_time_sec)
                support.update(sig.support_log_ids)
            else:
                pending.append(_seal(group_key, anchors, support))
                session_start = sig.anchor_time_sec
                last_anchor = sig.anchor_time_sec
                anchors = {sig.anchor_time_sec}
                support = set(sig.support_log_ids)

        # Seal the final open session
        pending.append(_seal(group_key, anchors, support))

    # 4. Sort globally for deterministic event IDs
    pending.sort(
        key=lambda item: (item[0], item[1], item[2], item[3])
    )

    events: list[IncidentEvent] = []
    for idx, (
        group_key,
        start_sec,
        end_sec,
        support_ids,
        anchors,
    ) in enumerate(pending, start=1):
        events.append(
            IncidentEvent(
                aggregator="B3",
                event_id=f"B3-{idx:04d}",
                group_key=group_key,
                start_time_sec=start_sec,
                end_time_sec=end_sec,
                signal_anchors_sec=anchors,
                support_log_ids=support_ids,
            )
        )
    return events
    



def aggregate_b2_opt_interval(
    failed_records: Iterable[NormalizedLogRow],
    *,
    window_seconds: int = DEFAULT_WINDOW_SECONDS,
    threshold: int = DEFAULT_THRESHOLD,
) -> list[IncidentEvent]:
    """B2_opt O(n) interval sweep-line aggregation, exact equivalent of B1 + B2 without intermediate materialization."""

    # 1. Validate bounds
    if window_seconds <= 0 or threshold <= 0:
        raise ValueError(
            "window_seconds and threshold must be > 0."
        )

    def _seal(
        group_key,
        recs: list[NormalizedLogRow],
        open_l: int,
        open_r: int,
        open_anchors: list[int],
    ):
        anchors = tuple(open_anchors)
        support_ids = tuple(
            sorted(
                r.log_id for r in recs[open_l : open_r + 1]
            )
        )
        return (
            group_key,
            anchors[0],
            anchors[-1],
            support_ids,
            anchors,
        )

    # 2. Partition failed records by identity (single pass, generator-safe)
    grouped = {}
    for row in failed_records:
        grouped.setdefault(row.group_key, []).append(row)

    pending = []

    for group_key, group_rows in grouped.items():
        # Sort deterministically by (timestamp_sec, log_id)
        recs = sorted(
            group_rows,
            key=lambda row: (row.timestamp_sec, row.log_id),
        )

        # 3. Compress same-second records into index range tuples (ts, start_idx, end_idx)
        time_groups: list[tuple[int, int, int]] = []
        start_idx = 0
        total = len(recs)
        while start_idx < total:
            ts = recs[start_idx].timestamp_sec
            end_idx = start_idx
            while (
                end_idx + 1 < total
                and recs[end_idx + 1].timestamp_sec == ts
            ):
                end_idx += 1
            time_groups.append((ts, start_idx, end_idx))
            start_idx = end_idx + 1

        # 4. Fuse two-pointer sliding window with in-place O(n) interval sweep-line merging
        left = 0
        cur_count = 0
        open_l: int | None = None
        open_r: int | None = None
        open_anchors: list[int] = []

        for ts, grp_start, grp_end in time_groups:
            cur_count += grp_end - grp_start + 1
            while time_groups[left][0] < ts - window_seconds:
                cur_count -= (
                    time_groups[left][2]
                    - time_groups[left][1]
                    + 1
                )
                left += 1

            if cur_count >= threshold:
                seg_l = time_groups[left][1]
                seg_r = grp_end
                if open_l is None or open_r is None:
                    open_l = seg_l
                    open_r = seg_r
                    open_anchors = [ts]
                elif seg_l <= open_r:
                    open_r = max(open_r, seg_r)
                    open_anchors.append(ts)
                else:
                    pending.append(
                        _seal(
                            group_key,
                            recs,
                            open_l,
                            open_r,
                            open_anchors,
                        )
                    )
                    open_l = seg_l
                    open_r = seg_r
                    open_anchors = [ts]

        # Seal the final open interval
        if open_l is not None and open_r is not None:
            pending.append(
                _seal(
                    group_key,
                    recs,
                    open_l,
                    open_r,
                    open_anchors,
                )
            )

    # 5. Sort globally for deterministic event IDs
    pending.sort(
        key=lambda item: (item[0], item[1], item[2], item[3])
    )

    events: list[IncidentEvent] = []
    for idx, (
        group_key,
        start_sec,
        end_sec,
        support_ids,
        anchors,
    ) in enumerate(pending, start=1):
        events.append(
            IncidentEvent(
                aggregator="B2_opt",
                event_id=f"B2_opt-{idx:04d}",
                group_key=group_key,
                start_time_sec=start_sec,
                end_time_sec=end_sec,
                signal_anchors_sec=anchors,
                support_log_ids=support_ids,
            )
        )
    return events
