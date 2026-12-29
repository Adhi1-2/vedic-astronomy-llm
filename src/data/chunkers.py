"""Verse-, chapter-, and page-aware chunking preserving complete provenance metadata."""

from __future__ import annotations

import re
from typing import Any

_CHAPTER_RE = re.compile(r"(?i)^\s*(?:chapter|adhyāya|adhyaya|pāda|pada)\s+([IVXLC0-9]+[^\n]{0,60})$")
_VERSE_RE = re.compile(r"(?:॥\s*([0-9०-९.]+)\s*॥|^\s*(\d+)\.\s+)")


def chunk_document(
    text: str,
    source_id: str,
    source_title: str,
    doc_type: str = "primary_translation",
    target_chars: int = 1800,
    overlap_chars: int = 200,
) -> list[dict[str, Any]]:
    """Split classical astronomy text into overlapping chunks preserving chapter/verse markers."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[dict[str, Any]] = []
    current_chapter = "unknown"
    buf: list[str] = []
    buf_len = 0
    last_verse = None

    def _flush() -> None:
        nonlocal buf, buf_len
        if not buf:
            return
        body = "\n\n".join(buf).strip()
        if not body:
            buf, buf_len = [], 0
            return
        chunks.append(
            {
                "chunk_id": f"{source_id}_ch{len(chunks)+1:05d}",
                "source_id": source_id,
                "source_title": source_title,
                "doc_type": doc_type,
                "chapter": current_chapter,
                "verse_ref": last_verse,
                "text": body,
                "char_count": len(body),
            }
        )
        # Keep trailing overlap
        if overlap_chars > 0 and len(body) > overlap_chars:
            tail = body[-overlap_chars:].strip()
            buf = [tail]
            buf_len = len(tail)
        else:
            buf = []
            buf_len = 0

    for para in paragraphs:
        ch_match = _CHAPTER_RE.match(para)
        if ch_match:
            if buf_len > 200:
                _flush()
            current_chapter = ch_match.group(1).strip()
        v_match = _VERSE_RE.search(para)
        if v_match:
            last_verse = v_match.group(1) or v_match.group(2)

        if buf_len + len(para) + 2 > target_chars and buf:
            _flush()
        buf.append(para)
        buf_len += len(para) + 2

    _flush()
    return chunks
