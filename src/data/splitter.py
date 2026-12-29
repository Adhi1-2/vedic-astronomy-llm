"""Deterministic stratified splitting & train-test n-gram contamination auditor."""

from __future__ import annotations

import random
import re
from collections import defaultdict
from typing import Any


def stratified_split(
    records: list[dict[str, Any]],
    stratify_key: str = "dataset_type",
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically split records into train/val/test stratified by category."""
    rng = random.Random(seed)
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        buckets[str(rec.get(stratify_key, "default"))].append(rec)

    train, val, test = [], [], []
    for key in sorted(buckets.keys()):
        items = list(buckets[key])
        rng.shuffle(items)
        n = len(items)
        if n <= 2:
            train.extend(items)
            continue
        n_val = max(1, int(round(n * val_ratio)))
        n_test = max(1, int(round(n * (1.0 - train_ratio - val_ratio))))
        if n_val + n_test >= n:
            n_val = 1
            n_test = 1 if n >= 3 else 0
        n_train = n - n_val - n_test
        train.extend(items[:n_train])
        val.extend(items[n_train : n_train + n_val])
        test.extend(items[n_train + n_val :])

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def _extract_ngrams(text: str, n: int = 8) -> set[tuple[str, ...]]:
    toks = re.findall(r"\w+", text.lower())
    if len(toks) < n:
        return {tuple(toks)} if len(toks) >= 4 else set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def _record_user_text(rec: dict[str, Any]) -> str:
    if "question" in rec:
        return str(rec["question"])
    for msg in rec.get("messages", []):
        if msg.get("role") == "user":
            return str(msg.get("content", ""))
    return str(rec.get("text", ""))


def check_contamination(
    train_records: list[dict[str, Any]],
    eval_records: list[dict[str, Any]],
    ngram_size: int = 8,
    overlap_threshold: float = 0.50,
) -> dict[str, Any]:
    """Audit exact and n-gram overlap between training and evaluation sets."""
    train_exact = {re.sub(r"\s+", " ", _record_user_text(r).strip().lower()) for r in train_records}
    train_ngrams = [(i, _extract_ngrams(_record_user_text(r), ngram_size)) for i, r in enumerate(train_records)]

    exact_matches = 0
    ngram_flagged: list[dict[str, Any]] = []

    for ev_idx, ev in enumerate(eval_records):
        ev_text = re.sub(r"\s+", " ", _record_user_text(ev).strip().lower())
        if ev_text in train_exact:
            exact_matches += 1
            ngram_flagged.append({"eval_id": ev.get("id", ev_idx), "type": "exact", "overlap": 1.0})
            continue
        ev_ng = _extract_ngrams(ev_text, ngram_size)
        if not ev_ng:
            continue
        best = 0.0
        for _, tr_ng in train_ngrams:
            if not tr_ng:
                continue
            ov = len(ev_ng & tr_ng) / len(ev_ng)
            if ov > best:
                best = ov
        if best >= overlap_threshold:
            ngram_flagged.append({"eval_id": ev.get("id", ev_idx), "type": "ngram", "overlap": round(best, 3)})

    return {
        "train_count": len(train_records),
        "eval_count": len(eval_records),
        "exact_matches": exact_matches,
        "flagged_count": len(ngram_flagged),
        "contamination_rate": round(len(ngram_flagged) / max(len(eval_records), 1), 4),
        "flagged_examples": ngram_flagged[:20],
    }
