"""Reference (Gold L3, Weak L1, Vacuous L0) icontract specifications for harness self-testing.

These synthetic contracts validate our evaluation pipeline BEFORE calling any LLM API:
- Gold L3 specs MUST pass original functions & kill 12/12 mutants.
- Weak L1 specs MUST pass original functions & demonstrate low mutant kill rate (SURVIVED).
- Vacuous L0 specs MUST be caught and rejected by Precondition Sanity Check.
"""

from __future__ import annotations

REFERENCE_SPECS: dict[str, dict[str, str]] = {
    "F1": {
        "gold_L3": """
@icontract.require(lambda window_sec: window_sec > 0)
@icontract.ensure(
    lambda anchor_ts, event_ts, window_sec, result: result == (event_ts <= anchor_ts and anchor_ts - event_ts <= window_sec)
)
""".strip(),
        "weak_L1": """
@icontract.require(lambda window_sec: window_sec > 0)
@icontract.ensure(lambda result: isinstance(result, bool))
""".strip(),
        "vacuous_L0": """
@icontract.require(lambda anchor_ts, event_ts, window_sec: window_sec > 0 and anchor_ts == event_ts)
@icontract.ensure(lambda result: result is True)
""".strip(),
    },
    "F2": {
        "gold_L3": """
@icontract.require(lambda window_sec: window_sec > 0)
@icontract.require(lambda threshold: threshold > 0)
@icontract.require(lambda timestamps: all(timestamps[i] <= timestamps[i + 1] for i in range(len(timestamps) - 1)))
@icontract.ensure(
    lambda timestamps, window_sec, threshold, result: (
        result == [
            (t, sum(1 for x in timestamps if t - window_sec <= x <= t))
            for t in sorted(set(timestamps))
            if sum(1 for x in timestamps if t - window_sec <= x <= t) >= threshold
        ]
    )
)
""".strip(),
        "weak_L1": """
@icontract.require(lambda window_sec: window_sec > 0)
@icontract.require(lambda threshold: threshold > 0)
@icontract.require(lambda timestamps: all(timestamps[i] <= timestamps[i + 1] for i in range(len(timestamps) - 1)))
@icontract.ensure(lambda timestamps, result: len(result) <= len(timestamps))
@icontract.ensure(lambda result: all(result[i][0] <= result[i + 1][0] for i in range(len(result) - 1)))
""".strip(),
        "vacuous_L0": """
@icontract.require(lambda timestamps, window_sec, threshold: window_sec > 0 and threshold > 0 and len(timestamps) == 0)
@icontract.ensure(lambda result: result == [])
""".strip(),
    },
    "F3": {
        "gold_L3": """
@icontract.require(lambda intervals: all(s <= e for s, e in intervals))
@icontract.require(lambda intervals: all(intervals[i] <= intervals[i + 1] for i in range(len(intervals) - 1)))
@icontract.ensure(lambda intervals, result: (len(result) == 0) == (len(intervals) == 0))
@icontract.ensure(lambda result: all(s <= e for s, e in result))
@icontract.ensure(lambda result: all(result[i][1] < result[i + 1][0] for i in range(len(result) - 1)))
@icontract.ensure(
    lambda intervals, result: all(
        any(ms <= s and e <= me for ms, me in result) for s, e in intervals
    )
)
@icontract.ensure(
    lambda intervals, result: all(
        any(s == ms for s, _ in intervals) and any(e == me for _, e in intervals)
        for ms, me in result
    )
)
@icontract.ensure(
    lambda intervals, result: all(
        all(
            any(s <= right < e for s, e in intervals)
            for _, right in intervals if ms <= right < me
        )
        for ms, me in result
    )
)
""".strip(),
        "weak_L1": """
@icontract.require(lambda intervals: all(s <= e for s, e in intervals))
@icontract.require(lambda intervals: all(intervals[i] <= intervals[i + 1] for i in range(len(intervals) - 1)))
@icontract.ensure(lambda intervals, result: len(result) <= len(intervals))
@icontract.ensure(lambda result: all(s <= e for s, e in result))
""".strip(),
        "vacuous_L0": """
@icontract.require(lambda intervals: len(intervals) == 0)
@icontract.ensure(lambda result: result == [])
""".strip(),
    },
}
