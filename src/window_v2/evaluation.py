"""Event-level evaluation protocol (strict 1-to-1 optimal matching, IoU >= 0.50, micro-F1).

Protocol specification:
- Matching policy (Option C): within the same `(scenario_id, group_key)`, global strict
  1-to-1 optimal matching maximizing (1) number of matched pairs, (2) total exact rational
  IoU (Jaccard), and (3) lexicographic `(gold_event_id, pred_event_id)` tie-breaking.
- Primary threshold: `IoU >= 0.50` (inclusive), using exact `fractions.Fraction`.
- Sensitivity thresholds: `>= 0.30` and `>= 0.70` (without changing primary 0.50 results).
- Primary metric: event-level micro-F1 (`2*TP / (2*TP + FP + FN)`), primary comparison `B2 - B0`.
- Diagnostics: duplicate alerts, overmerge candidates (>=2 gold events each >=20% and >=2 logs,
  flagged for manual review), activity splits, normal-scenario false-alarm rate, and
  unmatched-prerequisite support coverage.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, Sequence

from .contracts import IncidentEvent

OVERMERGE_MIN_FRACTION = Fraction(1, 5)  # 20%
OVERMERGE_MIN_LOGS = 2


@dataclass(frozen=True)
class ReferenceEvent:
    """Reference activity defined by pre-generation scenario specification (never from detectors)."""

    scenario_id: str
    event_id: str
    group_key: tuple[str, str]
    support_log_ids: tuple[str, ...]


@dataclass(frozen=True)
class MatchedPair:
    """A single 1-to-1 matched (gold, pred) event pair."""

    group_key: tuple[str, str]
    gold_event_id: str
    pred_event_id: str
    intersection_count: int
    union_count: int
    iou_exact: Fraction

    @property
    def iou(self) -> float:
        return float(self.iou_exact)


@dataclass(frozen=True)
class OvermergeCandidate:
    """Single prediction covering >=2 gold events (>=20% and >=2 logs each); pending manual review."""

    scenario_id: str
    group_key: tuple[str, str]
    pred_event_id: str
    covered_gold_ids: tuple[str, ...]
    per_gold_overlap: tuple[tuple[str, int, int, float], ...]  # (gold_id, inter, gold_len, ratio)
    review_status: str = "pending_manual_review"


@dataclass(frozen=True)
class SplitDiagnostic:
    """Reference event whose support logs are split across >=2 distinct predictions."""

    scenario_id: str
    group_key: tuple[str, str]
    gold_event_id: str
    overlapping_pred_ids: tuple[str, ...]


@dataclass(frozen=True)
class ScenarioEvaluation:
    """Full D4 evaluation outcome for one scenario."""

    scenario_id: str
    iou_threshold: Fraction
    matched_pairs: tuple[MatchedPair, ...]
    unmatched_gold_ids: tuple[str, ...]
    unmatched_pred_ids: tuple[str, ...]
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    gold_count: int
    pred_count: int
    duplicate_alerts: int
    support_coverage_by_gold: dict[str, float]
    overmerge_candidates: tuple[OvermergeCandidate, ...]
    split_diagnostics: tuple[SplitDiagnostic, ...]


@dataclass(frozen=True)
class MicroSummary:
    """Aggregated D4 event-level micro summary across multiple scenarios."""

    scenario_count: int
    normal_scenario_count: int
    normal_scenarios_with_alarm: int
    normal_false_alarm_rate: float
    tp: int
    fp: int
    fn: int
    micro_precision: float
    micro_recall: float
    micro_f1: float
    total_gold_events: int
    total_pred_events: int
    total_duplicate_alerts: int
    total_overmerge_candidates: int
    total_split_gold_events: int
    mean_support_coverage: float


def to_fraction_threshold(threshold: float | Fraction) -> Fraction:
    """Convert threshold to exact Fraction without binary float artifacts (e.g. 0.3 -> 3/10)."""
    if isinstance(threshold, Fraction):
        return threshold
    return Fraction(str(threshold))


def compute_iou(pred_ids: Iterable[str], gold_ids: Iterable[str]) -> tuple[int, int, Fraction]:
    """Compute exact (|P ∩ G|, |P ∪ G|, IoU) over log_id sets."""
    p_set = set(pred_ids)
    g_set = set(gold_ids)
    inter = len(p_set & g_set)
    union = len(p_set | g_set)
    if union == 0:
        return 0, 0, Fraction(0, 1)
    return inter, union, Fraction(inter, union)


class _Edge:
    __slots__ = ("to", "rev", "cap", "cost")

    def __init__(self, to: int, rev: int, cap: int, cost: tuple[Fraction, int]) -> None:
        self.to = to
        self.rev = rev
        self.cap = cap
        self.cost = cost


def _cost_add(a: tuple[Fraction, int], b: tuple[Fraction, int]) -> tuple[Fraction, int]:
    return (a[0] + b[0], a[1] + b[1])


def _solve_group_optimal_matching(
    golds: Sequence[ReferenceEvent],
    preds: Sequence[IncidentEvent],
    iou_threshold: Fraction,
) -> list[MatchedPair]:
    """Exact max-cardinality, max-total-IoU, lexicographically tie-broken 1-to-1 matching.

    Uses exact Min-Cost Max-Flow (SPFA) with tuple costs `(neg_exact_iou, lex_tie_weight)`:
    1. Pushing unit flow until exhaustion guarantees maximum cardinality.
    2. Minimizing `sum(-iou_exact)` guarantees maximum exact rational sum of IoUs.
    3. Minimizing `sum(-((P + 1 - j) * (P + 2)^(G - 1 - i)))` uniquely breaks ties by
       lexicographic `(gold_event_id, pred_event_id)` order (preferring smaller gold index
       matched, and smallest pred index for each gold).
    """
    g_sorted = sorted(golds, key=lambda item: item.event_id)
    p_sorted = sorted(preds, key=lambda item: item.event_id)
    g_len = len(g_sorted)
    p_len = len(p_sorted)
    if g_len == 0 or p_len == 0:
        return []

    src = 0
    snk = 1 + g_len + p_len
    n_nodes = snk + 1
    graph: list[list[_Edge]] = [[] for _ in range(n_nodes)]
    zero_cost = (Fraction(0, 1), 0)

    def add_edge(u: int, v: int, cap: int, cost: tuple[Fraction, int]) -> None:
        fwd = _Edge(v, len(graph[v]), cap, cost)
        rev = _Edge(u, len(graph[u]), 0, (-cost[0], -cost[1]))
        graph[u].append(fwd)
        graph[v].append(rev)

    for i in range(g_len):
        add_edge(src, 1 + i, 1, zero_cost)
    for j in range(p_len):
        add_edge(1 + g_len + j, snk, 1, zero_cost)

    base = p_len + 2
    edge_meta: dict[tuple[int, int], tuple[int, int, Fraction]] = {}
    for i, g_ev in enumerate(g_sorted):
        weight_scale = base ** (g_len - 1 - i)
        for j, p_ev in enumerate(p_sorted):
            inter, union, iou_exact = compute_iou(p_ev.support_log_ids, g_ev.support_log_ids)
            if iou_exact >= iou_threshold and inter > 0:
                tie_weight = -((p_len + 1 - j) * weight_scale)
                add_edge(1 + i, 1 + g_len + j, 1, (-iou_exact, tie_weight))
                edge_meta[(i, j)] = (inter, union, iou_exact)

    if not edge_meta:
        return []

    # Successive shortest augmenting paths (SPFA on exact tuple costs)
    while True:
        dist: list[tuple[Fraction, int] | None] = [None] * n_nodes
        parent_node = [-1] * n_nodes
        parent_edge = [-1] * n_nodes
        in_queue = [False] * n_nodes

        dist[src] = zero_cost
        queue: deque[int] = deque([src])
        in_queue[src] = True

        while queue:
            u = queue.popleft()
            in_queue[u] = False
            du = dist[u]
            assert du is not None
            for e_idx, edge in enumerate(graph[u]):
                if edge.cap <= 0:
                    continue
                cand = _cost_add(du, edge.cost)
                dv = dist[edge.to]
                if dv is None or cand < dv:
                    dist[edge.to] = cand
                    parent_node[edge.to] = u
                    parent_edge[edge.to] = e_idx
                    if not in_queue[edge.to]:
                        queue.append(edge.to)
                        in_queue[edge.to] = True

        if dist[snk] is None:
            break

        # Augment 1 unit of flow along shortest path
        cur = snk
        while cur != src:
            prev = parent_node[cur]
            e_idx = parent_edge[cur]
            fwd = graph[prev][e_idx]
            fwd.cap -= 1
            graph[cur][fwd.rev].cap += 1
            cur = prev

    pairs: list[MatchedPair] = []
    for i, g_ev in enumerate(g_sorted):
        u = 1 + i
        for edge in graph[u]:
            if 1 + g_len <= edge.to < snk and edge.cap == 0:
                j = edge.to - (1 + g_len)
                p_ev = p_sorted[j]
                inter, union, iou_exact = edge_meta[(i, j)]
                pairs.append(
                    MatchedPair(
                        group_key=g_ev.group_key,
                        gold_event_id=g_ev.event_id,
                        pred_event_id=p_ev.event_id,
                        intersection_count=inter,
                        union_count=union,
                        iou_exact=iou_exact,
                    )
                )
    pairs.sort(key=lambda item: (item.group_key, item.gold_event_id, item.pred_event_id))
    return pairs


def compute_support_coverage(
    gold_events: Iterable[ReferenceEvent],
    pred_events: Iterable[IncidentEvent],
) -> dict[str, float]:
    """Compute per-gold support coverage WITHOUT requiring an IoU match (v6 Section 5.2).

    For each gold event, measures what fraction of its support `log_id`s appear in the union
    of all same-identity predictions in that scenario.
    """
    pred_union_by_group: dict[tuple[str, str], set[str]] = defaultdict(set)
    for pred in pred_events:
        pred_union_by_group[pred.group_key].update(pred.support_log_ids)

    coverage: dict[str, float] = {}
    for gold in sorted(gold_events, key=lambda item: item.event_id):
        g_set = set(gold.support_log_ids)
        if not g_set:
            coverage[gold.event_id] = 0.0
            continue
        covered = len(g_set & pred_union_by_group.get(gold.group_key, set()))
        coverage[gold.event_id] = covered / len(g_set)
    return coverage


def detect_overmerge_candidates(
    scenario_id: str,
    gold_events: Iterable[ReferenceEvent],
    pred_events: Iterable[IncidentEvent],
) -> list[OvermergeCandidate]:
    """Flag single predictions covering >=2 gold events (>=20% and >=2 logs each) for review."""
    golds_by_group: dict[tuple[str, str], list[ReferenceEvent]] = defaultdict(list)
    for gold in gold_events:
        golds_by_group[gold.group_key].append(gold)

    candidates: list[OvermergeCandidate] = []
    for pred in sorted(pred_events, key=lambda item: (item.group_key, item.event_id)):
        p_set = set(pred.support_log_ids)
        overlaps: list[tuple[str, int, int, float]] = []
        for gold in sorted(golds_by_group.get(pred.group_key, ()), key=lambda g: g.event_id):
            g_set = set(gold.support_log_ids)
            if not g_set:
                continue
            inter = len(p_set & g_set)
            if inter >= OVERMERGE_MIN_LOGS and Fraction(inter, len(g_set)) >= OVERMERGE_MIN_FRACTION:
                overlaps.append((gold.event_id, inter, len(g_set), inter / len(g_set)))
        if len(overlaps) >= 2:
            candidates.append(
                OvermergeCandidate(
                    scenario_id=scenario_id,
                    group_key=pred.group_key,
                    pred_event_id=pred.event_id,
                    covered_gold_ids=tuple(item[0] for item in overlaps),
                    per_gold_overlap=tuple(overlaps),
                )
            )
    return candidates


def compute_split_diagnostics(
    scenario_id: str,
    gold_events: Iterable[ReferenceEvent],
    pred_events: Iterable[IncidentEvent],
) -> list[SplitDiagnostic]:
    """Identify gold events whose support logs are overlapped by >=2 distinct predictions."""
    preds_by_group: dict[tuple[str, str], list[IncidentEvent]] = defaultdict(list)
    for pred in pred_events:
        preds_by_group[pred.group_key].append(pred)

    splits: list[SplitDiagnostic] = []
    for gold in sorted(gold_events, key=lambda item: (item.group_key, item.event_id)):
        g_set = set(gold.support_log_ids)
        touching = [
            pred.event_id
            for pred in sorted(preds_by_group.get(gold.group_key, ()), key=lambda p: p.event_id)
            if not g_set.isdisjoint(pred.support_log_ids)
        ]
        if len(touching) >= 2:
            splits.append(
                SplitDiagnostic(
                    scenario_id=scenario_id,
                    group_key=gold.group_key,
                    gold_event_id=gold.event_id,
                    overlapping_pred_ids=tuple(touching),
                )
            )
    return splits


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    denom = 2 * tp + fp + fn
    f1 = (2 * tp) / denom if denom > 0 else 0.0
    return precision, recall, f1


def evaluate_scenario(
    scenario_id: str,
    gold_events: Iterable[ReferenceEvent],
    pred_events: Iterable[IncidentEvent],
    *,
    iou_threshold: float | Fraction = Fraction(1, 2),
) -> ScenarioEvaluation:
    """Evaluate one scenario under the frozen D4 Option C protocol."""
    thresh = to_fraction_threshold(iou_threshold)
    gold_list = list(gold_events)
    pred_list = list(pred_events)

    golds_by_group: dict[tuple[str, str], list[ReferenceEvent]] = defaultdict(list)
    preds_by_group: dict[tuple[str, str], list[IncidentEvent]] = defaultdict(list)
    for g in gold_list:
        golds_by_group[g.group_key].append(g)
    for p in pred_list:
        preds_by_group[p.group_key].append(p)

    all_groups = sorted(set(golds_by_group.keys()) | set(preds_by_group.keys()))
    matched_pairs: list[MatchedPair] = []
    for gk in all_groups:
        matched_pairs.extend(
            _solve_group_optimal_matching(golds_by_group[gk], preds_by_group[gk], thresh)
        )

    matched_gold_ids = {pair.gold_event_id for pair in matched_pairs}
    matched_pred_ids = {pair.pred_event_id for pair in matched_pairs}

    unmatched_gold = tuple(
        sorted(g.event_id for g in gold_list if g.event_id not in matched_gold_ids)
    )
    unmatched_pred = tuple(
        sorted(p.event_id for p in pred_list if p.event_id not in matched_pred_ids)
    )

    tp = len(matched_pairs)
    fp = len(unmatched_pred)
    fn = len(unmatched_gold)
    precision, recall, f1 = _prf(tp, fp, fn)

    # Duplicate alerts: unmatched predictions that still overlap at least one same-identity gold event
    pred_by_id = {p.event_id: p for p in pred_list}
    duplicate_alerts = 0
    for pid in unmatched_pred:
        p_ev = pred_by_id[pid]
        p_set = set(p_ev.support_log_ids)
        if any(not p_set.isdisjoint(g.support_log_ids) for g in golds_by_group.get(p_ev.group_key, ())):
            duplicate_alerts += 1

    coverage = compute_support_coverage(gold_list, pred_list)
    overmerges = tuple(detect_overmerge_candidates(scenario_id, gold_list, pred_list))
    splits = tuple(compute_split_diagnostics(scenario_id, gold_list, pred_list))

    return ScenarioEvaluation(
        scenario_id=scenario_id,
        iou_threshold=thresh,
        matched_pairs=tuple(matched_pairs),
        unmatched_gold_ids=unmatched_gold,
        unmatched_pred_ids=unmatched_pred,
        tp=tp,
        fp=fp,
        fn=fn,
        precision=precision,
        recall=recall,
        f1=f1,
        gold_count=len(gold_list),
        pred_count=len(pred_list),
        duplicate_alerts=duplicate_alerts,
        support_coverage_by_gold=coverage,
        overmerge_candidates=overmerges,
        split_diagnostics=splits,
    )


def aggregate_micro_metrics(scenario_evals: Iterable[ScenarioEvaluation]) -> MicroSummary:
    """Pool TP/FP/FN across all scenarios and compute event-level micro-F1 (D4 primary metric)."""
    evals = list(scenario_evals)
    tp = sum(item.tp for item in evals)
    fp = sum(item.fp for item in evals)
    fn = sum(item.fn for item in evals)
    micro_p, micro_r, micro_f1 = _prf(tp, fp, fn)

    normal_evals = [item for item in evals if item.gold_count == 0]
    normal_with_alarm = sum(1 for item in normal_evals if item.pred_count > 0)
    normal_far = normal_with_alarm / len(normal_evals) if normal_evals else 0.0

    all_coverages = [cov for item in evals for cov in item.support_coverage_by_gold.values()]
    mean_cov = sum(all_coverages) / len(all_coverages) if all_coverages else 0.0

    return MicroSummary(
        scenario_count=len(evals),
        normal_scenario_count=len(normal_evals),
        normal_scenarios_with_alarm=normal_with_alarm,
        normal_false_alarm_rate=normal_far,
        tp=tp,
        fp=fp,
        fn=fn,
        micro_precision=micro_p,
        micro_recall=micro_r,
        micro_f1=micro_f1,
        total_gold_events=sum(item.gold_count for item in evals),
        total_pred_events=sum(item.pred_count for item in evals),
        total_duplicate_alerts=sum(item.duplicate_alerts for item in evals),
        total_overmerge_candidates=sum(len(item.overmerge_candidates) for item in evals),
        total_split_gold_events=sum(len(item.split_diagnostics) for item in evals),
        mean_support_coverage=mean_cov,
    )
