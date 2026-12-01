"""
Pure feature computation for swap pair scoring.

8 features: 7 selected by greedy forward selection (ensemble AUC=0.920)
+ co_occurrence (behavioural signal from picklist co-occurrence).

Reference: docs/simulations/02_feature_engineering.ipynb
"""

import re
from typing import Tuple

FEATURE_NAMES = [
    "overlap_coeff",
    "gauge_match",
    "price_ratio",
    "number_mismatch",
    "total_surgeons",
    "shared_numbers",
    "prefix_match",
    "co_occurrence",
]

_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
_GAUGE_RE = re.compile(r"(\d+)\s*(?:ga?|gauge)", re.IGNORECASE)


def _extract_numbers(text: str) -> set:
    return set(_NUMBER_RE.findall(text or ""))


def _extract_gauge(text: str) -> str | None:
    m = _GAUGE_RE.search(text or "")
    return m.group(1) if m else None


def _tokenize(text: str) -> set:
    return set((text or "").lower().split())


def compute_co_occurrence(
    contexts_a: set,
    contexts_b: set,
) -> float:
    """Jaccard similarity on (surgery_id, surgeon_id) context sets.

    High values mean items frequently co-appear on picklists (complements).
    Low values mean they rarely co-occur (substitutes).
    """
    if not contexts_a and not contexts_b:
        return 0.0
    intersection = len(contexts_a & contexts_b)
    union = len(contexts_a | contexts_b)
    return intersection / union if union > 0 else 0.0


def compute_features(
    descr_a: str,
    descr_b: str,
    price_a: float,
    price_b: float,
    surgeon_count_a: int,
    surgeon_count_b: int,
    max_total_surgeons: int,
    co_occurrence: float = 0.0,
) -> Tuple[float, ...]:
    """Compute the 8-feature vector for a swap pair.

    Returns a tuple of floats in the same order as FEATURE_NAMES.
    All values are in [0, 1] range.
    """
    words_a = _tokenize(descr_a)
    words_b = _tokenize(descr_b)
    nums_a = _extract_numbers(descr_a)
    nums_b = _extract_numbers(descr_b)

    # 1. overlap_coeff — word overlap coefficient
    intersection = len(words_a & words_b)
    min_size = min(len(words_a), len(words_b)) if words_a and words_b else 1
    overlap_coeff = intersection / max(min_size, 1)

    # 2. gauge_match — binary gauge number match
    gauge_a = _extract_gauge(descr_a)
    gauge_b = _extract_gauge(descr_b)
    gauge_match = 1.0 if (gauge_a and gauge_b and gauge_a == gauge_b) else 0.0

    # 3. price_ratio — min/max price ratio
    pa = max(price_a or 0.0, 0.0)
    pb = max(price_b or 0.0, 0.0)
    if pa > 0 and pb > 0:
        price_ratio = min(pa, pb) / max(pa, pb)
    else:
        price_ratio = 0.0

    # 4. number_mismatch — symmetric difference of numbers (normalized, capped at 7)
    sym_diff = len(nums_a ^ nums_b)
    number_mismatch = 1.0 - min(sym_diff, 7) / 7.0

    # 5. total_surgeons — normalized by dataset max
    total = (surgeon_count_a or 0) + (surgeon_count_b or 0)
    max_ts = max(max_total_surgeons, 1)
    total_surgeons = min(total / max_ts, 1.0)

    # 6. shared_numbers — Jaccard on number sets
    if nums_a or nums_b:
        shared_numbers = len(nums_a & nums_b) / len(nums_a | nums_b)
    else:
        shared_numbers = 0.0

    # 7. prefix_match — first-word match (binary)
    first_a = list(words_a)[0] if words_a else ""
    first_b = list(words_b)[0] if words_b else ""
    # Use the first word of the original description (preserving order)
    first_a = (descr_a or "").lower().split()[0] if (descr_a or "").strip() else ""
    first_b = (descr_b or "").lower().split()[0] if (descr_b or "").strip() else ""
    prefix_match = 1.0 if (first_a and first_b and first_a == first_b) else 0.0

    return (
        overlap_coeff,
        gauge_match,
        price_ratio,
        number_mismatch,
        total_surgeons,
        shared_numbers,
        prefix_match,
        float(co_occurrence),
    )


def compute_feature_score(features: Tuple[float, ...]) -> float:
    """Equal-weighted average of all features, normalized to [0, 1]."""
    return sum(features) / len(features) if features else 0.0
