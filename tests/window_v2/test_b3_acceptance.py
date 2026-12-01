"""Acceptance tests for bounded session-closure aggregation (`aggregate_b3_bounded`).

Covers:
1. Unbounded equivalence: `aggregate_b3_bounded(b1_sigs)` with both `max_span_seconds=None`
   and `max_gap_seconds=None` produces the exact same event groups/anchors/support sets as
   `aggregate_b2_naive(b1_sigs)` across A01 6/6, 8 edge trials, and 200 fixed scenarios
   (using `aggregator="B3"`, `event_id="B3-XXXX"`).
2. Span closure (`max_span_seconds`): closes a session once `next_anchor - session_start > max_span_seconds`
   and NEVER re-bridges into the closed session even if a later signal still shares a `log_id`.
   Boundary check: `== max_span_seconds` stays merged; `max_span_seconds + 1` splits.
3. Gap closure (`max_gap_seconds`): closes a session once `next_anchor - prev_anchor > max_gap_seconds`
   and NEVER re-bridges into the closed session.
   Boundary check: `== max_gap_seconds` stays merged; `max_gap_seconds + 1` splits.
4. Combined bounds (`max_span_seconds` AND `max_gap_seconds` simultaneously).
5. Shared-evidence precondition: disjoint signals NEVER merge even when within `max_span_seconds`
   and `max_gap_seconds`.
6. Strict identity isolation (`(username, source_ip)`), signal-order invariance (shuffled inputs),
   no-phantom-log invariant, empty input, and invalid negative parameter guards.

Run:
    pytest tests/window_v2/test_b3_acceptance.py -v
"""

from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from window_v2.aggregate import aggregate_b2_naive, aggregate_b3_bounded
from window_v2.contracts import DetectionSignal, format_utc_iso
from window_v2.detectors import detect_b1_sliding_window
from window_v2.oracle import diff_events
from window_v2.preprocess import preprocess_csv, preprocess_rows
from window_v2.s3_cases import build_trial_scenarios, generate_fixed_valid_scenarios


def _make_sig(
    user: str,
    ip: str,
    anchor: int,
    support: tuple[str, ...],
) -> DetectionSignal:
    return DetectionSignal(
        detector="B1",
        group_key=(user, ip),
        anchor_time_sec=anchor,
        anchor_time_iso=format_utc_iso(anchor),
        window_start_sec=anchor - 600,
        window_end_sec=anchor,
        count=len(support),
        support_log_ids=tuple(sorted(support)),
    )


class TestB3Acceptance(unittest.TestCase):
    def test_empty_and_parameter_guards(self) -> None:
        self.assertEqual(aggregate_b3_bounded([]), [])
        self.assertEqual(aggregate_b3_bounded([], max_span_seconds=1200, max_gap_seconds=180), [])
        with self.assertRaises(ValueError):
            aggregate_b3_bounded([], max_span_seconds=-1)
        with self.assertRaises(ValueError):
            aggregate_b3_bounded([], max_gap_seconds=-1)

    def test_unbounded_b3_matches_b2_on_a01_trials_and_200_fixed(self) -> None:
        rng = random.Random(20261127)
        a01_dir = ROOT_DIR / "data" / "window_v2" / "verification" / "a01" / "scenarios"
        for csv_path in sorted(a01_dir.glob("A01-*.csv")):
            prep = preprocess_csv(csv_path)
            b1_sigs = detect_b1_sliding_window(prep.failed_records)
            b2_events = aggregate_b2_naive(b1_sigs)
            b3_events = aggregate_b3_bounded(b1_sigs)
            diff = diff_events(b3_events, b2_events)
            self.assertTrue(diff["equal"], msg=f"{csv_path.name} unbounded B3 != B2: {diff}")
            for idx, ev in enumerate(b3_events, start=1):
                self.assertEqual(ev.aggregator, "B3")
                self.assertEqual(ev.event_id, f"B3-{idx:04d}")

        all_cases = build_trial_scenarios() + generate_fixed_valid_scenarios(count=200, seed=20261127)
        for name, raw_rows in all_cases:
            prep = preprocess_rows(raw_rows)
            b1_sigs = detect_b1_sliding_window(prep.failed_records)
            b2_events = aggregate_b2_naive(b1_sigs)
            b3_events = aggregate_b3_bounded(b1_sigs)
            diff = diff_events(b3_events, b2_events)
            self.assertTrue(diff["equal"], msg=f"{name} unbounded B3 != B2: {diff}")

            shuffled = list(b1_sigs)
            rng.shuffle(shuffled)
            self.assertEqual(aggregate_b3_bounded(shuffled), b3_events)

    def test_max_span_boundary_and_no_rebridge(self) -> None:
        # Three signals all sharing L1: anchors at 1000, 2200 (span=1200 -> keep), 2201 (span=1201 -> split)
        # Fourth signal at 2300 ALSO shares L1 with closed session 1 AND L2 with session 2 -> MUST join session 2, never re-bridge session 1.
        sigs = [
            _make_sig("alice", "192.0.2.1", 1000, ("L1", "L2", "L3", "L4", "L5")),
            _make_sig("alice", "192.0.2.1", 2200, ("L1", "L2", "L3", "L4", "L6")),
            _make_sig("alice", "192.0.2.1", 2201, ("L1", "L2", "L3", "L6", "L7")),
            _make_sig("alice", "192.0.2.1", 2300, ("L1", "L2", "L6", "L7", "L8")),
        ]
        events = aggregate_b3_bounded(sigs, max_span_seconds=1200)
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0].signal_anchors_sec, (1000, 2200))
        self.assertEqual(events[0].start_time_sec, 1000)
        self.assertEqual(events[0].end_time_sec, 2200)
        self.assertEqual(events[0].support_log_ids, ("L1", "L2", "L3", "L4", "L5", "L6"))

        self.assertEqual(events[1].signal_anchors_sec, (2201, 2300))
        self.assertEqual(events[1].start_time_sec, 2201)
        self.assertEqual(events[1].end_time_sec, 2300)
        self.assertEqual(events[1].support_log_ids, ("L1", "L2", "L3", "L6", "L7", "L8"))

        # Shuffled input order must yield identical output
        self.assertEqual(aggregate_b3_bounded(list(reversed(sigs)), max_span_seconds=1200), events)

    def test_max_gap_boundary_and_no_rebridge(self) -> None:
        # Anchors: 1000 -> 1180 (gap=180 -> keep) -> 1361 (gap=181 -> split!) -> 1400 (gap=39 -> joins session 2)
        sigs = [
            _make_sig("bob", "192.0.2.2", 1000, ("L1", "L2", "L3", "L4", "L5")),
            _make_sig("bob", "192.0.2.2", 1180, ("L2", "L3", "L4", "L5", "L6")),
            _make_sig("bob", "192.0.2.2", 1361, ("L4", "L5", "L6", "L7", "L8")),
            _make_sig("bob", "192.0.2.2", 1400, ("L5", "L6", "L7", "L8", "L9")),
        ]
        events = aggregate_b3_bounded(sigs, max_gap_seconds=180)
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0].signal_anchors_sec, (1000, 1180))
        self.assertEqual(events[0].support_log_ids, ("L1", "L2", "L3", "L4", "L5", "L6"))
        self.assertEqual(events[1].signal_anchors_sec, (1361, 1400))
        self.assertEqual(events[1].support_log_ids, ("L4", "L5", "L6", "L7", "L8", "L9"))

        # Reversed order must match
        self.assertEqual(aggregate_b3_bounded(list(reversed(sigs)), max_gap_seconds=180), events)

    def test_disjoint_signals_never_merge_even_within_bounds(self) -> None:
        # Adjacent in time (gap=10s, span=10s) and same identity, but ZERO shared log_id -> MUST stay separate!
        sigs = [
            _make_sig("carol", "192.0.2.3", 1000, ("A1", "A2", "A3", "A4", "A5")),
            _make_sig("carol", "192.0.2.3", 1010, ("B1", "B2", "B3", "B4", "B5")),
        ]
        events = aggregate_b3_bounded(sigs, max_span_seconds=1800, max_gap_seconds=300)
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0].support_log_ids, ("A1", "A2", "A3", "A4", "A5"))
        self.assertEqual(events[1].support_log_ids, ("B1", "B2", "B3", "B4", "B5"))

    def test_combined_span_and_gap_and_identity_isolation(self) -> None:
        sigs = [
            _make_sig("dave", "192.0.2.4", 1000, ("D1", "D2", "D3", "D4", "D5")),
            _make_sig("dave", "192.0.2.4", 1100, ("D2", "D3", "D4", "D5", "D6")),
            _make_sig("dave", "192.0.2.4", 1250, ("D3", "D4", "D5", "D6", "D7")),  # gap=150<=180, span=250>200 -> split!
            _make_sig("dave", "192.0.2.9", 1000, ("X1", "X2", "X3", "X4", "X5")),  # different IP
        ]
        events = aggregate_b3_bounded(sigs, max_span_seconds=200, max_gap_seconds=180)
        self.assertEqual(len(events), 3)
        self.assertEqual([ev.event_id for ev in events], ["B3-0001", "B3-0002", "B3-0003"])
        self.assertEqual(events[0].group_key, ("dave", "192.0.2.4"))
        self.assertEqual(events[0].signal_anchors_sec, (1000, 1100))
        self.assertEqual(events[1].group_key, ("dave", "192.0.2.4"))
        self.assertEqual(events[1].signal_anchors_sec, (1250,))
        self.assertEqual(events[2].group_key, ("dave", "192.0.2.9"))

    def test_a01_06_gap_split_and_no_phantom_logs_on_dev(self) -> None:
        # On A01-06 (two nearby bursts separated by 300s), gap=180 MUST split the B2 overmerge into 2 events
        a01_06 = ROOT_DIR / "data" / "window_v2" / "verification" / "a01" / "scenarios" / "A01-06.csv"
        prep = preprocess_csv(a01_06)
        b1_sigs = detect_b1_sliding_window(prep.failed_records)
        b2_ev = aggregate_b2_naive(b1_sigs)
        b3_ev = aggregate_b3_bounded(b1_sigs, max_gap_seconds=180)
        self.assertEqual(len(b2_ev), 1)
        self.assertEqual(len(b3_ev), 2)

        signal_logs = {lid for sig in b1_sigs for lid in sig.support_log_ids}
        for ev in b3_ev:
            self.assertTrue(set(ev.support_log_ids).issubset(signal_logs))


if __name__ == "__main__":
    unittest.main()
