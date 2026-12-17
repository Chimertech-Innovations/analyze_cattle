"""
Dairy Vision BCS scale conversion
Research basis: Roche et al. (2004), DOI 10.3168/jds.S0022-0302(04)73441-4

Input: existing India/US BCS model score (1.0-5.0).
Outputs: India/US (1-5), DairyNZ (1-10), Dairy Australia/Earle (1-8).

The published regressions are evaluated at full precision. Each output is
then independently clamped to its stated scale range. Dairy Australia is
calculated from the unrounded DairyNZ regression result, not the display
value and not a rounded half-step.
"""

from decimal import Decimal, ROUND_HALF_UP
import math
from typing import Any, Dict


MAPPING_VERSION = "roche_2004_v1"
SOURCE = {
    "authors": "Roche et al.",
    "year": 2004,
    "title": "Relationships Among International Body Condition Scoring Systems",
    "doi": "10.3168/jds.S0022-0302(04)73441-4",
}

def _validate_us_score(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError("BCS score must be a number, not a boolean.")
    try:
        score = float(value)
    except (TypeError, ValueError):
        raise ValueError("BCS score must be numeric.")
    if not math.isfinite(score):
        raise ValueError("BCS score must be finite.")
    if not 1.0 <= score <= 5.0:
        raise ValueError("India/US BCS score must be between 1.0 and 5.0.")
    return score


def _clamp(value: float, minimum: float, maximum: float) -> float:
    return min(maximum, max(minimum, value))


def _nearest_half(value: float) -> float:
    """Round to the nearest 0.5, with ties rounded away from zero."""
    rounded = (Decimal(str(value)) * Decimal("2")).quantize(
        Decimal("1"), rounding=ROUND_HALF_UP
    )
    return float(rounded / Decimal("2"))


def convert_bcs_scales(india_us_score: Any) -> Dict[str, Any]:
    """
    Convert an existing India/US 1-5 BCS prediction into three scales.

    `exact` is the full-precision regression result after range clamping.
    `display` is the nearest 0.5 step derived from that clamped exact value.
    `raw_regression` exposes the unclamped regression result for auditability.
    """
    us = _validate_us_score(india_us_score)

    # Roche et al. (2004) empirical regressions.
    dairynz_raw = (us - 1.5) / 0.32
    australia_raw = 2.2 + (0.54 * dairynz_raw)

    # Independently clamp each output to its declared scoring range.
    dairynz_exact = _clamp(dairynz_raw, 1.0, 10.0)
    australia_exact = _clamp(australia_raw, 1.0, 8.0)

    return {
        "india_us": {
            "exact": us,
            "display": _nearest_half(us),
            "range": [1.0, 5.0],
        },
        "dairynz": {
            "exact": dairynz_exact,
            "display": _nearest_half(dairynz_exact),
            "range": [1.0, 10.0],
            "raw_regression": dairynz_raw,
        },
        "dairy_australia_earle": {
            "exact": australia_exact,
            "display": _nearest_half(australia_exact),
            "range": [1.0, 8.0],
            "raw_regression": australia_raw,
        },
        "mapping_version": MAPPING_VERSION,
        "source": SOURCE,
    }
