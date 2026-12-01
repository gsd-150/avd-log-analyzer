"""Twelve isolated single-point boundary mutants for F1, F2, and F3.

All mutants are synthetic fault injections designed to test specification
completeness (non-equivalent, bidirectional boundary defects). They never alter
`src/window_v2/` or `targets.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class MutantSpec:
    mutant_id: str
    target_id: str
    func_name: str
    category: str
    description: str
    fn: Callable[..., Any]


# --- F1 mutants: is_in_closed_window ---


def f1_m1_strict_lt_window(anchor_ts: int, event_ts: int, window_sec: int) -> bool:
    """F1-M1: excludes exact closed boundary (`< window_sec`, drops 600s)."""
    return event_ts <= anchor_ts and (anchor_ts - event_ts) < window_sec


def f1_m2_off_by_one_wide(anchor_ts: int, event_ts: int, window_sec: int) -> bool:
    """F1-M2: window too wide by 1s (`<= window_sec + 1`, admits 601s)."""
    return event_ts <= anchor_ts and (anchor_ts - event_ts) <= window_sec + 1


def f1_m3_allow_future(anchor_ts: int, event_ts: int, window_sec: int) -> bool:
    """F1-M3: omits `event_ts <= anchor_ts`, admitting arbitrary future timestamps."""
    return (anchor_ts - event_ts) <= window_sec


def f1_m4_symmetric_abs(anchor_ts: int, event_ts: int, window_sec: int) -> bool:
    """F1-M4: uses `abs(anchor_ts - event_ts) <= window_sec`, admitting future events within W."""
    return abs(anchor_ts - event_ts) <= window_sec


# --- F2 mutants: count_window_alerts_sorted ---


def f2_m1_strict_gt_threshold(
    timestamps: list[int], window_sec: int, threshold: int
) -> list[tuple[int, int]]:
    """F2-M1 (AVD M1): requires `win_count > threshold` instead of `>= threshold`."""
    time_groups: list[tuple[int, int]] = []
    for ts in timestamps:
        if time_groups and time_groups[-1][0] == ts:
            prev_t, prev_cnt = time_groups[-1]
            time_groups[-1] = (prev_t, prev_cnt + 1)
        else:
            time_groups.append((ts, 1))
    alerts: list[tuple[int, int]] = []
    left = 0
    win_count = 0
    for t, grp_cnt in time_groups:
        win_count += grp_cnt
        while time_groups[left][0] < t - window_sec:
            win_count -= time_groups[left][1]
            left += 1
        if win_count > threshold:
            alerts.append((t, win_count))
    return alerts


def f2_m2_exclude_exact_window(
    timestamps: list[int], window_sec: int, threshold: int
) -> list[tuple[int, int]]:
    """F2-M2 (AVD M2): excludes exact `t - window_sec` boundary (`<= t - window_sec`)."""
    time_groups: list[tuple[int, int]] = []
    for ts in timestamps:
        if time_groups and time_groups[-1][0] == ts:
            prev_t, prev_cnt = time_groups[-1]
            time_groups[-1] = (prev_t, prev_cnt + 1)
        else:
            time_groups.append((ts, 1))
    alerts: list[tuple[int, int]] = []
    left = 0
    win_count = 0
    for t, grp_cnt in time_groups:
        win_count += grp_cnt
        while time_groups[left][0] <= t - window_sec:
            win_count -= time_groups[left][1]
            left += 1
        if win_count >= threshold:
            alerts.append((t, win_count))
    return alerts


def f2_m2b_include_window_plus_one(
    timestamps: list[int], window_sec: int, threshold: int
) -> list[tuple[int, int]]:
    """F2-M2b: window off-by-one too wide (`< t - (window_sec + 1)`, admits 601s)."""
    time_groups: list[tuple[int, int]] = []
    for ts in timestamps:
        if time_groups and time_groups[-1][0] == ts:
            prev_t, prev_cnt = time_groups[-1]
            time_groups[-1] = (prev_t, prev_cnt + 1)
        else:
            time_groups.append((ts, 1))
    alerts: list[tuple[int, int]] = []
    left = 0
    win_count = 0
    for t, grp_cnt in time_groups:
        win_count += grp_cnt
        while time_groups[left][0] < t - (window_sec + 1):
            win_count -= time_groups[left][1]
            left += 1
        if win_count >= threshold:
            alerts.append((t, win_count))
    return alerts


def f2_m4_no_same_second_grouping(
    timestamps: list[int], window_sec: int, threshold: int
) -> list[tuple[int, int]]:
    """F2-M4 (AVD M4): emits row-by-row without grouping identical timestamps."""
    alerts: list[tuple[int, int]] = []
    left = 0
    for right, t in enumerate(timestamps):
        while timestamps[left] < t - window_sec:
            left += 1
        win_count = right - left + 1
        if win_count >= threshold:
            alerts.append((t, win_count))
    return alerts


def f2_m5_loose_threshold(
    timestamps: list[int], window_sec: int, threshold: int
) -> list[tuple[int, int]]:
    """F2-M5: triggers at `win_count >= threshold - 1` (off-by-one too loose)."""
    time_groups: list[tuple[int, int]] = []
    for ts in timestamps:
        if time_groups and time_groups[-1][0] == ts:
            prev_t, prev_cnt = time_groups[-1]
            time_groups[-1] = (prev_t, prev_cnt + 1)
        else:
            time_groups.append((ts, 1))
    alerts: list[tuple[int, int]] = []
    left = 0
    win_count = 0
    for t, grp_cnt in time_groups:
        win_count += grp_cnt
        while time_groups[left][0] < t - window_sec:
            win_count -= time_groups[left][1]
            left += 1
        if win_count >= threshold - 1:
            alerts.append((t, win_count))
    return alerts


# --- F3 mutants: merge_overlapping_intervals ---


def f3_m1_strict_lt_no_touch_merge(
    intervals: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """F3-M1: uses `start < cur_end`, failing to merge touching intervals `[1,5],[5,8]`."""
    if not intervals:
        return []
    merged: list[tuple[int, int]] = []
    cur_start, cur_end = intervals[0]
    for start, end in intervals[1:]:
        if start < cur_end:
            if end > cur_end:
                cur_end = end
        else:
            merged.append((cur_start, cur_end))
            cur_start, cur_end = start, end
    merged.append((cur_start, cur_end))
    return merged


def f3_m2_merge_gap_one(
    intervals: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """F3-M2: uses `start <= cur_end + 1`, wrongly merging separated intervals `[1,5],[6,8]`."""
    if not intervals:
        return []
    merged: list[tuple[int, int]] = []
    cur_start, cur_end = intervals[0]
    for start, end in intervals[1:]:
        if start <= cur_end + 1:
            if end > cur_end:
                cur_end = end
        else:
            merged.append((cur_start, cur_end))
            cur_start, cur_end = start, end
    merged.append((cur_start, cur_end))
    return merged


def f3_m3_overwrite_nested_end(
    intervals: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """F3-M3: overwrites `cur_end = end` without `max`, truncating nested intervals `[1,10],[2,5]`."""
    if not intervals:
        return []
    merged: list[tuple[int, int]] = []
    cur_start, cur_end = intervals[0]
    for start, end in intervals[1:]:
        if start <= cur_end:
            cur_end = end
        else:
            merged.append((cur_start, cur_end))
            cur_start, cur_end = start, end
    merged.append((cur_start, cur_end))
    return merged


MUTANT_REGISTRY: list[MutantSpec] = [
    MutantSpec("F1-M1", "F1", "is_in_closed_window", "closed_to_open", "Excludes exact anchor_ts - window_sec boundary (< instead of <=)", f1_m1_strict_lt_window),
    MutantSpec("F1-M2", "F1", "is_in_closed_window", "window_off_by_one_wide", "Admits window_sec + 1 (601s included)", f1_m2_off_by_one_wide),
    MutantSpec("F1-M3", "F1", "is_in_closed_window", "missing_direction_bound", "Omits event_ts <= anchor_ts (admits arbitrary future events)", f1_m3_allow_future),
    MutantSpec("F1-M4", "F1", "is_in_closed_window", "symmetric_window", "Uses abs(anchor_ts - event_ts) <= window_sec (admits future events within W)", f1_m4_symmetric_abs),
    MutantSpec("F2-M1", "F2", "count_window_alerts_sorted", "threshold_strict_gt", "Uses win_count > threshold instead of >= (AVD M1)", f2_m1_strict_gt_threshold),
    MutantSpec("F2-M2", "F2", "count_window_alerts_sorted", "closed_to_open", "Excludes exact t - window_sec boundary (AVD M2)", f2_m2_exclude_exact_window),
    MutantSpec("F2-M2b", "F2", "count_window_alerts_sorted", "window_off_by_one_wide", "Admits t - (window_sec + 1) (601s included)", f2_m2b_include_window_plus_one),
    MutantSpec("F2-M4", "F2", "count_window_alerts_sorted", "no_same_second_group", "Emits row-by-row at identical timestamps (AVD M4)", f2_m4_no_same_second_grouping),
    MutantSpec("F2-M5", "F2", "count_window_alerts_sorted", "threshold_off_by_one_loose", "Uses win_count >= threshold - 1 (too loose)", f2_m5_loose_threshold),
    MutantSpec("F3-M1", "F3", "merge_overlapping_intervals", "touching_not_merged", "Uses start < cur_end instead of <= (fails on touching intervals)", f3_m1_strict_lt_no_touch_merge),
    MutantSpec("F3-M2", "F3", "merge_overlapping_intervals", "gap_one_wrongly_merged", "Uses start <= cur_end + 1 (wrongly merges unit-separated intervals)", f3_m2_merge_gap_one),
    MutantSpec("F3-M3", "F3", "merge_overlapping_intervals", "nested_end_truncated", "Overwrites cur_end = end without max() (truncates nested intervals)", f3_m3_overwrite_nested_end),
]
