"""Metrics for domain accuracy, numerical error, citations, abstention, and hallucinations."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Any


def normalize_answer(text: str) -> str:
    folded = "".join(c for c in unicodedata.normalize("NFKD", text.lower()) if not unicodedata.combining(c))
    folded = re.sub(r"[^a-z0-9\u0900-\u097f.\s-]", " ", folded)
    return re.sub(r"\s+", " ", folded).strip()


def exact_match(prediction: str, reference: str) -> float:
    return 1.0 if normalize_answer(prediction) == normalize_answer(reference) else 0.0


def token_f1(prediction: str, reference: str) -> float:
    p_toks = normalize_answer(prediction).split()
    r_toks = normalize_answer(reference).split()
    if not p_toks or not r_toks:
        return 1.0 if p_toks == r_toks else 0.0
    common = Counter(p_toks) & Counter(r_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(p_toks)
    rec = num_same / len(r_toks)
    return round(2 * prec * rec / (prec + rec), 4)


def keyword_coverage(prediction: str, expected_keywords: list[str]) -> float:
    if not expected_keywords:
        return 1.0
    pred_norm = normalize_answer(prediction)
    hits = sum(1 for kw in expected_keywords if normalize_answer(kw) in pred_norm)
    return round(hits / len(expected_keywords), 4)


def numerical_error(prediction: str, expected_value: float, tolerance: float = 0.5) -> dict[str, Any]:
    """Extract numeric candidates from prediction and compare closest match to ground truth."""
    cleaned = prediction.replace(",", "")
    nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", cleaned)]
    if not nums:
        return {"found_number": False, "abs_error": None, "within_tolerance": False}
    closest = min(nums, key=lambda v: abs(v - expected_value))
    err = abs(closest - expected_value)
    return {
        "found_number": True,
        "extracted": closest,
        "expected": expected_value,
        "abs_error": round(err, 6),
        "within_tolerance": err <= tolerance,
    }


def detect_hallucination_markers(prediction: str, forbidden_claims: list[str] | None = None) -> bool:
    """Flag explicit false claims or fabricated certainty markers."""
    low = normalize_answer(prediction)
    for claim in forbidden_claims or []:
        if normalize_answer(claim) in low:
            return True
    return False
