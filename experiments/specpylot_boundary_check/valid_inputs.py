"""Valid input suites for Precondition Sanity Check and Hypothesis strategies."""

from __future__ import annotations

from typing import Any

from hypothesis import strategies as st


# Fixed legal boundary cases that a candidate @require must accept (100%).
VALID_INPUTS: dict[str, list[dict[str, Any]]] = {
    "F1": [
        {"anchor_ts": 1000, "event_ts": 1000, "window_sec": 600},   # delta = 0
        {"anchor_ts": 1000, "event_ts": 400, "window_sec": 600},    # exact 600s boundary
        {"anchor_ts": 1000, "event_ts": 399, "window_sec": 600},    # 601s outside
        {"anchor_ts": 1000, "event_ts": 1001, "window_sec": 600},   # future +1s
        {"anchor_ts": 1000, "event_ts": 1600, "window_sec": 600},   # future +600s
        {"anchor_ts": 0, "event_ts": 0, "window_sec": 1},           # minimal window_sec=1, zero ts
        {"anchor_ts": -10, "event_ts": -15, "window_sec": 5},       # negative timestamps
        {"anchor_ts": 100, "event_ts": 10000, "window_sec": 10},    # far future
    ],
    "F2": [
        {"timestamps": [], "window_sec": 600, "threshold": 5},
        {"timestamps": [0], "window_sec": 1, "threshold": 1},
        {"timestamps": [0, 150, 300, 450, 600], "window_sec": 600, "threshold": 5},        # exact 600s -> alert
        {"timestamps": [0, 150, 300, 450, 601], "window_sec": 600, "threshold": 5},        # 601s -> no alert
        {"timestamps": [0, 150, 300, 450, 600, 600], "window_sec": 600, "threshold": 5},   # same-second 6th failure
        {"timestamps": [10, 10, 10, 10, 10], "window_sec": 1, "threshold": 5},             # all identical timestamps
        {"timestamps": [10, 20, 30, 40], "window_sec": 600, "threshold": 5},               # threshold - 1
        {"timestamps": [-100, -50, 0, 50, 100], "window_sec": 200, "threshold": 3},        # negative sorted ts
        {"timestamps": [0, 1, 2, 1000, 1001, 1002], "window_sec": 5, "threshold": 3},      # two disjoint bursts
    ],
    "F3": [
        {"intervals": []},
        {"intervals": [(0, 0)]},
        {"intervals": [(1, 5)]},
        {"intervals": [(1, 5), (5, 8)]},             # touching endpoints
        {"intervals": [(1, 5), (6, 8)]},             # unit gap separated
        {"intervals": [(1, 10), (2, 5)]},            # nested interval
        {"intervals": [(1, 10), (2, 5), (10, 12)]},  # nested + touching
        {"intervals": [(-10, -5), (-5, 0), (1, 1), (1, 3)]},  # negative & degenerate point intervals
        {"intervals": [(1, 3), (1, 3), (2, 4)]},     # duplicate intervals
    ],
}


@st.composite
def window_edge(draw):
    anchor = draw(st.integers(-1000, 1000))
    width = draw(st.integers(1, 700))
    offset = draw(st.sampled_from((0, 1, -width, -width - 1, -width + 1, width)))
    return {"anchor_ts": anchor, "event_ts": anchor + offset, "window_sec": width}


@st.composite
def alert_edge(draw):
    width = draw(st.integers(1, 650))
    first = draw(st.integers(-50, 50))
    gap = draw(st.sampled_from((0, width, width + 1, width - 1)))
    left = draw(st.integers(1, 4))
    right = draw(st.integers(1, 4))
    threshold = draw(st.integers(1, 6))
    return {
        "timestamps": [first] * left + [first + gap] * right,
        "window_sec": width,
        "threshold": threshold,
    }


def build_hypothesis_strategy(target_id: str):
    """Draw broad inputs and deliberately exercise relative window endpoints."""
    if target_id == "F1":
        broad = st.fixed_dictionaries(
            {
                "anchor_ts": st.integers(min_value=-2000, max_value=2000),
                "event_ts": st.integers(min_value=-2000, max_value=2000),
                "window_sec": st.integers(min_value=1, max_value=700),
            }
        )
        return st.one_of(window_edge(), broad)
    if target_id == "F2":
        broad = st.fixed_dictionaries(
            {
                "timestamps": st.lists(
                    st.integers(min_value=-50, max_value=700),
                    min_size=0,
                    max_size=12,
                ).map(sorted),
                "window_sec": st.integers(min_value=1, max_value=650),
                "threshold": st.integers(min_value=1, max_value=6),
            }
        )
        return st.one_of(alert_edge(), broad)
    if target_id == "F3":
        pair_st = st.tuples(
            st.integers(min_value=-30, max_value=30),
            st.integers(min_value=0, max_value=20),
        ).map(lambda p: (p[0], p[0] + p[1]))
        return st.fixed_dictionaries(
            {
                "intervals": st.lists(pair_st, min_size=0, max_size=8).map(sorted),
            }
        )
    raise ValueError(f"Unknown target_id: {target_id}")
