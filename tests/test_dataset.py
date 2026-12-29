"""Unit tests for data cleaning, chunking, formatting, splitting, and contamination audits."""

from pathlib import Path

from src.data.chunkers import chunk_document
from src.data.cleaners import classify_domain_relevance, clean_record_text, deduplicate_texts
from src.data.formatter import read_jsonl, render_with_tokenizer, to_chat_record
from src.data.splitter import check_contamination, stratified_split


def test_domain_classifier_separates_astronomy_from_phalita():
    astro = "The Sūrya Siddhānta calculates solar longitude, lunar epicycle, tithi, and eclipse parallax."
    phalita = "Wear ruby and pearl for marriage timing, career prediction, and manglik dosha remedy."
    assert classify_domain_relevance(astro)["label"] == "astronomy"
    assert classify_domain_relevance(phalita)["label"] == "predictive_astrology"


def test_clean_and_dedup():
    txt, reason = clean_record_text("short")
    assert txt is None and reason == "too_short"
    recs = [
        {"text": "The Surya Siddhanta defines 1,577,917,828 civil days in a Mahayuga cycle of 4,320,000 years."},
        {"text": "The Surya Siddhanta defines 1,577,917,828 civil days in a Mahayuga cycle of 4,320,000 years."},
        {"text": "The Aryabhatiya specifies 1,577,917,500 civil days and axial rotation of Earth."},
    ]
    kept = deduplicate_texts(recs)
    assert len(kept) == 2


def test_chunk_preserves_chapter_and_verse():
    doc = "Chapter II\n\n1. Verse one describes the manda epicycle of the Sun and Moon in detail.\n\n2. Verse two continues."
    chunks = chunk_document(doc, source_id="ss", source_title="Surya Siddhanta", target_chars=500, overlap_chars=0)
    assert len(chunks) == 1
    assert chunks[0]["chapter"] == "II"
    assert chunks[0]["source_id"] == "ss"


def test_chat_formatter_and_split_contamination():
    rows = [
        to_chat_record(f"Unique question about nakshatra number {i} and sidereal motion?", f"Answer {i}.", record_id=f"r{i}", dataset_type="domain_knowledge", source="unit")
        for i in range(10)
    ]
    rendered = render_with_tokenizer(rows[0]["messages"], tokenizer=None)
    assert "<|im_start|>user" in rendered and "<|im_end|>" in rendered

    tr, va, te = stratified_split(rows, seed=42)
    assert len(tr) + len(va) + len(te) == 10
    audit = check_contamination(tr, te)
    assert audit["exact_matches"] == 0


def test_seed_splits_have_zero_benchmark_contamination():
    root = Path(__file__).resolve().parents[1]
    train_p = root / "data/training/splits/train.jsonl"
    bench_p = root / "data/evaluation/vedic_astronomy_benchmark.jsonl"
    if train_p.exists() and bench_p.exists():
        audit = check_contamination(read_jsonl(train_p), read_jsonl(bench_p))
        assert audit["exact_matches"] == 0
        assert audit["contamination_rate"] == 0.0
