"""Mine grounded, source-attributed Q&A training examples from cleaned corpus chunks.

Reads `data/processed/chunks.jsonl` (produced from approved public-domain sources like
Burgess 1860 Sūrya Siddhānta, Thibaut 1889 Pañcasiddhāntikā, Sastri 1861 Siddhānta
Śiromaṇi) and creates extractive/summarization SFT examples with exact chapter/source tags.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.formatter import read_jsonl, to_chat_record, write_jsonl

_TOPIC_PATTERNS: list[tuple[str, str]] = [
    (r"\b(epicycle|manda|sighra|śīghra|equation of the center|periphery)\b", "epicycle theory and planetary corrections"),
    (r"\b(eclipse|grahaṇa|shadow|immersion|emersion|parallax|latitude)\b", "eclipse calculations"),
    (r"\b(tithi|nakshatra|nakṣatra|yoga|karana|karaṇa|panchanga|pañcāṅga)\b", "Pañcāṅga elements"),
    (r"\b(yuga|mahayuga|mahāyuga|kalpa|ahargana|ahargaṇa|revolution)\b", "cosmic cycles and mean motions"),
    (r"\b(sine|chord|jya|jyā|radius|cosine|declination|azimuth|horizon|sphere)\b", "spherical astronomy and trigonometry"),
    (r"\b(solstice|equinox|precession|ayana|ritu|ṛtu|intercalary|adhika)\b", "seasons, ayanas, and calendars"),
]


def _detect_topic(text: str) -> str:
    low = text.lower()
    for pat, label in _TOPIC_PATTERNS:
        if re.search(pat, low):
            return label
    return "classical Indian mathematical astronomy"


def mine_chunks_to_qa(
    chunks_file: str | Path = "data/processed/chunks.jsonl",
    out_file: str | Path = "data/training/mined_corpus_qa.jsonl",
    max_examples: int = 1000,
    min_astronomy_hits: int = 3,
    max_ocr_noise: float = 0.12,
) -> dict[str, int]:
    cpath = Path(chunks_file)
    if not cpath.exists():
        print(f"[INFO] {cpath} not found; skipping corpus QA mining (seed datasets remain active).")
        return {"chunks_scanned": 0, "examples_mined": 0}

    chunks = read_jsonl(cpath)
    mined = []
    for ch in chunks:
        if int(ch.get("astronomy_hits", 0)) < min_astronomy_hits:
            continue
        if float(ch.get("ocr_noise", 1.0)) > max_ocr_noise:
            continue
        text = str(ch.get("text", "")).strip()
        if len(text) < 200 or len(text) > 2200:
            continue

        src_id = str(ch.get("source_id", "classical_text"))
        src_title = str(ch.get("source_title", src_id))
        chapter = str(ch.get("chapter", "unknown"))
        verse_ref = ch.get("verse_ref")
        topic = _detect_topic(text)
        ref_label = f"{src_id} (Chapter: {chapter}" + (f", Verse ref: {verse_ref})" if verse_ref else ")")

        # Task type A: source-grounded explanation
        if len(mined) % 2 == 0:
            prompt = (
                f"What does {src_id} discuss regarding {topic} in the following passage "
                f"(Chapter: {chapter})? Cite the source and keep uncertainty explicit if OCR looks imperfect.\n\n"
                f"Passage:\n{text[:900]}"
            )
            answer = (
                f"**Source:** {src_title} — Chapter: *{chapter}*"
                + (f", Verse ref: *{verse_ref}*" if verse_ref else "")
                + f"\n**Topic:** {topic}\n\n"
                f"Summary grounded in the passage: {text[:900]}\n\n"
                f"*Note:* Extracted from a historical digitized scan (OCR noise score {float(ch.get('ocr_noise', 0.0)):.2f}); "
                "cross-check exact numerical constants against the verified deterministic engine (`src/astronomy/`) and critical editions."
            )
        else:
            prompt = f"Provide a source-grounded passage on {topic} from {src_id} (Chapter: {chapter}) and identify its astronomical reference."
            answer = (
                f"From **{ref_label}** ({topic}):\n\n{text[:1100]}\n\n"
                "*Provenance:* Primary historical translation/text chunk; distinguish historical Siddhāntic statements from modern observational values."
            )

        mined.append(
            to_chat_record(
                prompt,
                answer,
                record_id=f"mined_{ch.get('chunk_id', len(mined))}",
                dataset_type="source_based_qa",
                source=ref_label,
                license_tag="public_domain_or_catalog_approved",
                language=str(ch.get("script_profile", "en")),
                verified_by="corpus_miner_ocr_filtered",
            )
        )
        if len(mined) >= max_examples:
            break

    write_jsonl(mined, out_file)
    stats = {"chunks_scanned": len(chunks), "examples_mined": len(mined)}
    print(f"[MINED] {stats} -> {out_file}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Mine source-attributed Q&A from cleaned corpus chunks.")
    parser.add_argument("--chunks-file", default="data/processed/chunks.jsonl")
    parser.add_argument("--out-file", default="data/training/mined_corpus_qa.jsonl")
    parser.add_argument("--max-examples", type=int, default=1000)
    args = parser.parse_args()
    mine_chunks_to_qa(args.chunks_file, args.out_file, args.max_examples)


if __name__ == "__main__":
    main()
