"""Pure, statically typed target functions extracted from AVD window_v2 core logic.

These functions preserve the exact boundary semantics of `src/window_v2/detectors.py`
and `src/window_v2/aggregate.py` (`B2_opt`) while using plain primitive/collection
types so CrossHair symbolic execution tests algorithm boundaries rather than
dynamic container/ISO-string parsing overhead.
"""

from __future__ import annotations


def is_in_closed_window(anchor_ts: int, event_ts: int, window_sec: int) -> bool:
    """Return True iff `event_ts` falls within the closed lookback window `[anchor_ts - window_sec, anchor_ts]`.

    Preconditions:
    - `window_sec > 0`
    """
    return event_ts <= anchor_ts and (anchor_ts - event_ts) <= window_sec


def count_window_alerts_sorted(
    timestamps: list[int],
    window_sec: int,
    threshold: int,
) -> list[tuple[int, int]]:
    """Detect burst alerts over a sorted sequence of failure timestamps (seconds).

    Preconditions:
    - `window_sec > 0`
    - `threshold > 0`
    - `timestamps` is sorted in non-decreasing order (same-second duplicates allowed)

    Behavior:
    - Group identical timestamps together into one anchor time `t`.
    - Maintain a closed sliding lookback window `[t - window_sec, t]`.
    - Whenever the total number of failures inside `[t - window_sec, t]` is `>= threshold`,
      emit `(t, win_count)` once per unique anchor timestamp `t`, in ascending order of `t`.
    """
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
        if win_count >= threshold:
            alerts.append((t, win_count))
    return alerts


def merge_overlapping_intervals(
    intervals: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Merge overlapping or touching closed intervals `[start, end]`.

    Preconditions:
    - Every `(s, e)` in `intervals` satisfies `s <= e`.
    - `intervals` is sorted in non-decreasing lexicographic order of `(s, e)`.

    Behavior:
    - Two closed intervals `[a, b]` and `[c, d]` merge whenever `c <= b` (overlap or touch).
    - Merged intervals are returned as a sorted list of strictly disjoint closed intervals.
    """
    if not intervals:
        return []

    merged: list[tuple[int, int]] = []
    cur_start, cur_end = intervals[0]
    for start, end in intervals[1:]:
        if start <= cur_end:
            if end > cur_end:
                cur_end = end
        else:
            merged.append((cur_start, cur_end))
            cur_start, cur_end = start, end
    merged.append((cur_start, cur_end))
    return merged


TARGET_FUNCTIONS = {
    "F1": is_in_closed_window,
    "F2": count_window_alerts_sorted,
    "F3": merge_overlapping_intervals,
}
