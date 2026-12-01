"""Independent brute-force reference Oracles for differential verification of B1 and B2.

Design rule: shares no sliding-window pointer logic with B1 or inverted-index/DSU logic with B2.
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any, Iterable

from .contracts import (
    DEFAULT_THRESHOLD,
    DEFAULT_WINDOW_SECONDS,
    DetectionSignal,
    IncidentEvent,
    NormalizedLogRow,
    format_utc_iso,
)

CanonicalSignal = tuple[tuple[str, str], int, int, tuple[str, ...]]
CanonicalEvent = tuple[tuple[str, str], tuple[int, ...], tuple[str, ...]]


def oracle_b1_brute_force(
    failed_records: Iterable[NormalizedLogRow],
    *,
    window_seconds: int = DEFAULT_WINDOW_SECONDS,
    threshold: int = DEFAULT_THRESHOLD,
) -> list[DetectionSignal]:
    """Literal O(n^2) mathematical definition of B1 closed sliding window [t - W, t]."""
    if window_seconds <= 0:
        raise ValueError("window_seconds must be positive")
    if threshold <= 0:
        raise ValueError("threshold must be positive")

    failed_list = [row for row in failed_records if row.status == "Failed"]
    distinct_anchors = sorted({(row.group_key, row.timestamp_sec) for row in failed_list})

    signals: list[DetectionSignal] = []
    for group_key, anchor_sec in distinct_anchors:
        low_sec = anchor_sec - window_seconds
        support = sorted(
            row.log_id
            for row in failed_list
            if row.group_key == group_key and low_sec <= row.timestamp_sec <= anchor_sec
        )
        if len(support) >= threshold:
            signals.append(
                DetectionSignal(
                    detector="ORACLE_B1",
                    group_key=group_key,
                    anchor_time_sec=anchor_sec,
                    anchor_time_iso=format_utc_iso(anchor_sec),
                    window_start_sec=low_sec,
                    window_end_sec=anchor_sec,
                    count=len(support),
                    support_log_ids=tuple(support),
                )
            )
    return signals


def oracle_b2_pairwise(
    signals: Iterable[DetectionSignal],
) -> list[IncidentEvent]:
    """Independent O(S^2) pairwise-intersection Oracle for B2 connected components.

    Directly checks `bool(support_i & support_j)` for every pair of signals within the same
    `group_key` without using inverted indices or Union-Find.
    """
    by_group: dict[tuple[str, str], list[DetectionSignal]] = defaultdict(list)
    for sig in signals:
        by_group[sig.group_key].append(sig)

    raw_components: list[tuple[tuple[str, str], tuple[int, ...], tuple[str, ...]]] = []

    for group_key in sorted(by_group.keys()):
        group_sigs = by_group[group_key]
        n = len(group_sigs)
        support_sets = [frozenset(sig.support_log_ids) for sig in group_sigs]
        adj: list[list[int]] = [[] for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                if not support_sets[i].isdisjoint(support_sets[j]):
                    adj[i].append(j)
                    adj[j].append(i)

        visited = [False] * n
        for start in range(n):
            if visited[start]:
                continue
            comp_indices: list[int] = []
            queue: deque[int] = deque([start])
            visited[start] = True
            while queue:
                cur = queue.popleft()
                comp_indices.append(cur)
                for nxt in adj[cur]:
                    if not visited[nxt]:
                        visited[nxt] = True
                        queue.append(nxt)

            anchors = tuple(sorted({group_sigs[i].anchor_time_sec for i in comp_indices}))
            support_union = tuple(
                sorted({lid for i in comp_indices for lid in group_sigs[i].support_log_ids})
            )
            raw_components.append((group_key, anchors, support_union))

    raw_components.sort(key=lambda item: (item[0], item[1][0], item[1][-1], item[2]))
    return [
        IncidentEvent(
            aggregator="ORACLE_B2",
            event_id=f"ORACLE_B2-{idx:04d}",
            group_key=group_key,
            start_time_sec=anchors[0],
            end_time_sec=anchors[-1],
            signal_anchors_sec=anchors,
            support_log_ids=support_union,
        )
        for idx, (group_key, anchors, support_union) in enumerate(raw_components, start=1)
    ]


def canonicalize_signals(signals: Iterable[DetectionSignal]) -> list[CanonicalSignal]:
    """Normalize signals for detector-agnostic exact comparison."""
    items = [
        (
            sig.group_key,
            sig.anchor_time_sec,
            sig.count,
            tuple(sorted(sig.support_log_ids)),
        )
        for sig in signals
    ]
    items.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    return items


def diff_signals(
    actual: Iterable[DetectionSignal],
    expected: Iterable[DetectionSignal],
) -> dict[str, Any]:
    """Compute exact differences between actual and expected signal lists."""
    actual_canon = canonicalize_signals(actual)
    expected_canon = canonicalize_signals(expected)
    if actual_canon == expected_canon:
        return {"equal": True, "missing": [], "extra": [], "duplicate_actual": False}

    actual_set = set(actual_canon)
    expected_set = set(expected_canon)
    return {
        "equal": False,
        "missing": sorted(expected_set - actual_set),
        "extra": sorted(actual_set - expected_set),
        "duplicate_actual": len(actual_canon) != len(actual_set),
    }


def canonicalize_events(events: Iterable[IncidentEvent]) -> list[CanonicalEvent]:
    """Normalize IncidentEvents for aggregator-agnostic exact comparison."""
    items = [
        (
            ev.group_key,
            tuple(sorted(ev.signal_anchors_sec)),
            tuple(sorted(ev.support_log_ids)),
        )
        for ev in events
    ]
    items.sort(key=lambda item: (item[0], item[1], item[2]))
    return items


def diff_events(
    actual: Iterable[IncidentEvent],
    expected: Iterable[IncidentEvent],
) -> dict[str, Any]:
    """Compute exact differences between actual and expected IncidentEvent lists."""
    actual_canon = canonicalize_events(actual)
    expected_canon = canonicalize_events(expected)
    if actual_canon == expected_canon:
        return {"equal": True, "missing": [], "extra": [], "duplicate_actual": False}

    actual_set = set(actual_canon)
    expected_set = set(expected_canon)
    return {
        "equal": False,
        "missing": sorted(expected_set - actual_set),
        "extra": sorted(actual_set - expected_set),
        "duplicate_actual": len(actual_canon) != len(actual_set),
    }
