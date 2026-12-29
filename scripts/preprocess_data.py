"""Extract, clean, normalize, filter, deduplicate, and chunk raw downloaded corpora."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.chunkers import chunk_document
from src.data.cleaners import classify_domain_relevance, clean_record_text, deduplicate_texts
from src.data.formatter import write_jsonl


def _read_document(path: Path) -> str:
    suf = path.suffix.lower()
    if suf in (".txt", ".md", ".xml", ".html", ".htm"):
        return path.read_text(encoding="utf-8", errors="replace")
    if suf == ".pdf":
        try:
            from pypdf import PdfReader

            reader = PdfReader(str(path))
            return "\n\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as exc:
            print(f"[WARN] Skipping PDF {path} (pypdf unavailable or unreadable): {exc}")
            return ""
    if suf == ".json":
        obj = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return json.dumps(obj, ensure_ascii=False, indent=2)
    return ""


def preprocess_raw_directory(
    raw_dir: str | Path = "data/raw",
    out_file: str | Path = "data/processed/chunks.jsonl",
    target_chars: int = 1800,
    overlap_chars: int = 200,
    max_ocr_noise: float = 0.25,
) -> dict[str, int]:
    root = Path(raw_dir)
    if not root.exists():
        print(f"[INFO] Raw directory {root} does not exist yet.")
        return {"files": 0, "chunks_kept": 0, "rejected_noise": 0, "rejected_astrology": 0}

    files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in (".txt", ".md", ".pdf", ".xml", ".html")]
    all_chunks = []
    rejected_noise = 0
    rejected_astrology = 0

    for fp in sorted(files):
        source_id = fp.parent.name if fp.parent != root else fp.stem
        raw_text = _read_document(fp)
        cleaned, reason = clean_record_text(raw_text, min_chars=80, max_chars=2_000_000, max_ocr_noise=0.60)
        if not cleaned:
            print(f"[SKIP] {fp.name}: {reason}")
            continue
        chunks = chunk_document(
            cleaned,
            source_id=source_id,
            source_title=f"{source_id}/{fp.name}",
            target_chars=target_chars,
            overlap_chars=overlap_chars,
        )
        for ch in chunks:
            ch_clean, ch_reason = clean_record_text(ch["text"], min_chars=60, max_chars=4000, max_ocr_noise=max_ocr_noise)
            if not ch_clean:
                rejected_noise += 1
                continue
            rel = classify_domain_relevance(ch_clean)
            if rel["label"] == "predictive_astrology":
                rejected_astrology += 1
                continue
            ch["text"] = ch_clean
            ch["domain_label"] = rel["label"]
            ch["astronomy_hits"] = rel["astronomy_hits"]
            all_chunks.append(ch)

    deduped = deduplicate_texts(all_chunks, text_key="text", jaccard_threshold=0.85)
    write_jsonl(deduped, out_file)
    stats = {
        "files": len(files),
        "chunks_raw": len(all_chunks),
        "chunks_kept": len(deduped),
        "rejected_noise": rejected_noise,
        "rejected_astrology": rejected_astrology,
    }
    print(f"[DONE] Preprocess stats: {stats} -> {out_file}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess downloaded Vedic astronomy texts.")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--out-file", default="data/processed/chunks.jsonl")
    parser.add_argument("--target-chars", type=int, default=1800)
    parser.add_argument("--overlap-chars", type=int, default=200)
    args = parser.parse_args()
    preprocess_raw_directory(args.raw_dir, args.out_file, args.target_chars, args.overlap_chars)


if __name__ == "__main__":
    main()
