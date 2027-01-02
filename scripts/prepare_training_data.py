"""Merge seed datasets, split into stratified train/val/test, and audit contamination."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.formatter import read_jsonl, write_dataset_manifest, write_jsonl
from src.data.splitter import check_contamination, stratified_split


def prepare_splits(
    training_dir: str | Path = "data/training",
    benchmark_file: str | Path = "data/evaluation/vedic_astronomy_benchmark.jsonl",
    seed: int = 42,
) -> dict:
    tdir = Path(training_dir)
    source_files = [
        "domain_knowledge.jsonl",
        "mathematical_reasoning.jsonl",
        "sanskrit_understanding.jsonl",
        "instruction_following.jsonl",
        "source_based_qa.jsonl",
        "scientific_comparison.jsonl",
        "general_retention_replay.jsonl",
        "mined_corpus_qa.jsonl",
    ]
    all_rows = []
    for fn in source_files:
        p = tdir / fn
        if p.exists():
            all_rows.extend(read_jsonl(p))

    train, val, test = stratified_split(all_rows, stratify_key="dataset_type", train_ratio=0.80, val_ratio=0.10, seed=seed)
    splits_dir = tdir / "splits"
    p_train = write_jsonl(train, splits_dir / "train.jsonl")
    p_val = write_jsonl(val, splits_dir / "val.jsonl")
    p_test = write_jsonl(test, splits_dir / "test.jsonl")

    audit = {}
    bpath = Path(benchmark_file)
    if bpath.exists():
        bench = read_jsonl(bpath)
        audit = check_contamination(train, bench, ngram_size=8, overlap_threshold=0.50)
        audit_path = splits_dir / "contamination_audit.json"
        audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
        print(f"[AUDIT] Train vs Benchmark contamination rate: {audit['contamination_rate']:.2%} ({audit['flagged_count']} flagged)")

    manifest = write_dataset_manifest([p_train, p_val, p_test], splits_dir / "splits_manifest.json", version="0.2.0")
    print(f"[SPLITS] train={len(train)} val={len(val)} test={len(test)} | manifest={manifest}")
    return {"train": len(train), "val": len(val), "test": len(test), "audit": audit}


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare stratified train/val/test splits.")
    parser.add_argument("--training-dir", default="data/training")
    parser.add_argument("--benchmark-file", default="data/evaluation/vedic_astronomy_benchmark.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare_splits(args.training_dir, args.benchmark_file, args.seed)


if __name__ == "__main__":
    main()
