"""Temporal window detection, verification, and alert aggregation package (`window_v2`).

Includes:
- Unified input contracts and preprocessing (`contracts.py`, `preprocess.py`);
- Fixed-bucket (B0) and sliding-window (B1) detectors (`detectors.py`);
- Connected-component (B2), bounded-session (B3), and O(n) interval sweep-line (`B2_opt`)
  aggregators (`aggregate.py`);
- Independent brute-force Oracle, SQL RANGE verifier, synthetic trajectory generator,
  and strict 1-to-1 optimal event-level evaluator.
"""

from .aggregate import (
    aggregate_b2_naive,
    aggregate_b2_opt_interval,
    aggregate_b3_bounded,
    signals_to_unaggregated_events,
)
from .contracts import (
    DEFAULT_THRESHOLD,
    DEFAULT_WINDOW_SECONDS,
    EVAL_IOU_THRESHOLD,
    EVAL_MATCHING_POLICY,
    EVAL_PRIMARY_COMPARISON,
    EVAL_PRIMARY_METRIC,
    EVAL_SENSITIVITY_THRESHOLDS,
    FORBIDDEN_LABEL_COLUMNS,
    VALID_STATUSES,
    DetectionSignal,
    IncidentEvent,
    NormalizedLogRow,
    PreprocessCounters,
    PreprocessResult,
    format_utc_iso,
    parse_utc_second,
)
from .detectors import detect_b0_fixed_buckets, detect_b1_sliding_window
from .evaluation import (
    MatchedPair,
    MicroSummary,
    OvermergeCandidate,
    ReferenceEvent,
    ScenarioEvaluation,
    SplitDiagnostic,
    aggregate_micro_metrics,
    compute_iou,
    compute_split_diagnostics,
    compute_support_coverage,
    detect_overmerge_candidates,
    evaluate_scenario,
)
from .preprocess import load_csv_rows, preprocess_csv, preprocess_rows

__all__ = [
    "DEFAULT_THRESHOLD",
    "DEFAULT_WINDOW_SECONDS",
    "EVAL_IOU_THRESHOLD",
    "EVAL_MATCHING_POLICY",
    "EVAL_PRIMARY_COMPARISON",
    "EVAL_PRIMARY_METRIC",
    "EVAL_SENSITIVITY_THRESHOLDS",
    "FORBIDDEN_LABEL_COLUMNS",
    "VALID_STATUSES",
    "DetectionSignal",
    "IncidentEvent",
    "MatchedPair",
    "MicroSummary",
    "NormalizedLogRow",
    "OvermergeCandidate",
    "PreprocessCounters",
    "PreprocessResult",
    "ReferenceEvent",
    "ScenarioEvaluation",
    "SplitDiagnostic",
    "aggregate_b2_naive",
    "aggregate_b2_opt_interval",
    "aggregate_b3_bounded",
    "aggregate_micro_metrics",
    "compute_iou",
    "compute_split_diagnostics",
    "compute_support_coverage",
    "detect_b0_fixed_buckets",
    "detect_b1_sliding_window",
    "detect_overmerge_candidates",
    "evaluate_scenario",
    "format_utc_iso",
    "load_csv_rows",
    "parse_utc_second",
    "preprocess_csv",
    "preprocess_rows",
    "signals_to_unaggregated_events",
]
