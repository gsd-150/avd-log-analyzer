"""Check whether interval merging preserves the continuous union."""

from mutants import MUTANT_REGISTRY
from targets import merge_overlapping_intervals


def preserves_union(intervals, result):
    if any(start > end for start, end in result):
        return False
    if any(left[1] >= right[0] for left, right in zip(result, result[1:])):
        return False
    endpoints = sorted({point for bounds in [*intervals, *result] for point in bounds})
    # Between adjacent endpoints, coverage can be tested at a single midpoint.
    probes = [2 * point for point in endpoints] + [a + b for a, b in zip(endpoints, endpoints[1:])]
    return all(
        any(2 * start <= probe <= 2 * end for start, end in intervals)
        == any(2 * start <= probe <= 2 * end for start, end in result)
        for probe in probes
    )


if __name__ == "__main__":
    samples = [
        [],
        [(0, 0), (1, 1)],
        [(1, 5), (5, 8)],
        [(1, 10), (2, 5)],
        [(-5, 0), (-2, 4), (5, 6)],
    ]
    for intervals in samples:
        if not preserves_union(intervals, merge_overlapping_intervals(intervals)):
            raise ValueError(f"reference failed for {intervals}")
    for mutant in MUTANT_REGISTRY:
        if mutant.target_id != "F3":
            continue
        for intervals in samples:
            result = mutant.fn(intervals)
            if not preserves_union(intervals, result):
                print(f"{mutant.mutant_id}: {intervals} -> {result}")
                break
        else:
            raise ValueError(f"{mutant.mutant_id} passed with all inputs")
