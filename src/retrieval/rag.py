"""Dependency-light BM25 retriever with diacritic-tolerant tokenization and citations."""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.sanskrit.glossary import VEDIC_ASTRONOMY_GLOSSARY


_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "what", "who", "when", "where",
    "why", "how", "of", "in", "on", "to", "for", "and", "or", "by", "from", "with",
    "does", "do", "did", "can", "it", "this", "that", "as", "at", "be", "vs",
}


def _tokenize_for_retrieval(text: str) -> list[str]:
    """Fold Sanskrit IAST diacritics & common ASCII spellings (sh/s, ch/c) for matching."""
    folded = "".join(c for c in unicodedata.normalize("NFKD", text.lower()) if not unicodedata.combining(c))
    folded = folded.replace("sh", "s")
    return [tok for tok in re.findall(r"[a-z0-9\u0900-\u097f]+", folded) if len(tok) >= 2 and tok not in _STOPWORDS]


@dataclass
class Passage:
    doc_id: str
    title: str
    source: str
    chapter: str
    text: str
    doc_type: str = "reference"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BM25Retriever:
    """Simple, deterministic BM25 index over glossary entries and text chunks."""

    def __init__(self, passages: list[Passage] | None = None, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.passages: list[Passage] = []
        self._doc_freqs: Counter[str] = Counter()
        self._term_freqs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._avgdl: float = 1.0
        if passages:
            self.add_passages(passages)

    def add_passages(self, passages: list[Passage]) -> None:
        for p in passages:
            toks = _tokenize_for_retrieval(f"{p.title} {p.title} {p.source} {p.text}")
            if not toks:
                continue
            tf = Counter(toks)
            self.passages.append(p)
            self._term_freqs.append(tf)
            self._doc_lens.append(len(toks))
            for tok in tf.keys():
                self._doc_freqs[tok] += 1
        if self._doc_lens:
            self._avgdl = sum(self._doc_lens) / len(self._doc_lens)

    def retrieve(self, query: str, top_k: int = 4) -> list[dict[str, Any]]:
        if not self.passages:
            return []
        q_toks = _tokenize_for_retrieval(query)
        if not q_toks:
            return []
        n_docs = len(self.passages)
        scores: list[tuple[float, int]] = []
        for idx, tf in enumerate(self._term_freqs):
            dl = self._doc_lens[idx]
            score = 0.0
            for qt in q_toks:
                df = self._doc_freqs.get(qt, 0)
                if df == 0:
                    continue
                idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
                f = tf.get(qt, 0)
                if f > 0:
                    denom = f + self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
                    score += idf * ((f * (self.k1 + 1.0)) / denom)
            if score > 0.0:
                scores.append((score, idx))
        scores.sort(key=lambda x: x[0], reverse=True)
        results: list[dict[str, Any]] = []
        for score, idx in scores[:top_k]:
            p = self.passages[idx]
            results.append({**p.to_dict(), "score": round(score, 4)})
        return results

    @classmethod
    def from_default_knowledge(cls, processed_jsonl: str | Path | None = None) -> "BM25Retriever":
        passages: list[Passage] = []
        for i, entry in enumerate(VEDIC_ASTRONOMY_GLOSSARY):
            passages.append(
                Passage(
                    doc_id=f"glossary_{i+1:03d}",
                    title=f"{entry['iast']} ({entry['devanagari']}) — {entry['english']}",
                    source=entry["source"],
                    chapter="Glossary",
                    text=entry["definition"],
                    doc_type="glossary",
                )
            )
        if processed_jsonl is not None:
            p = Path(processed_jsonl)
            if p.exists():
                with p.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        obj = json.loads(line)
                        passages.append(
                            Passage(
                                doc_id=str(obj.get("chunk_id", f"chunk_{len(passages)}")),
                                title=str(obj.get("source_title", obj.get("source_id", "Text"))),
                                source=str(obj.get("source_id", "unknown")),
                                chapter=str(obj.get("chapter", "unknown")),
                                text=str(obj.get("text", "")),
                                doc_type=str(obj.get("doc_type", "primary_translation")),
                            )
                        )
        return cls(passages)
