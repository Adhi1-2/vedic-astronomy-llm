"""Benchmark baseline, fine-tuned, and hybrid deterministic+RAG systems."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.benchmark import evaluate_predictions, load_benchmark, save_comparison_report
from src.inference.engine import HybridVedicAstronomyEngine


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Vedic Astronomy systems.")
    parser.add_argument("--benchmark", default="data/evaluation/vedic_astronomy_benchmark.jsonl")
    parser.add_argument("--general-eval", default="data/evaluation/general_retention.jsonl")
    parser.add_argument("--out-dir", default="outputs/evaluations")
    parser.add_argument("--mode", default="deterministic", choices=["deterministic", "llm", "both"])
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--label", default="deterministic_tools_rag")
    parser.add_argument("--run-name", default="benchmark_report")
    args = parser.parse_args()

    bench = load_benchmark(args.benchmark)
    gen_path = Path(args.general_eval)
    if gen_path.exists():
        bench = bench + load_benchmark(gen_path)

    results = []
    if args.mode in ("deterministic", "both"):
        det_engine = HybridVedicAstronomyEngine(model_path=None)
        results.append(
            evaluate_predictions(
                bench,
                lambda q: det_engine.answer(q)["answer"],
                label="deterministic_tools_rag",
            )
        )
    if args.mode in ("llm", "both") and args.model_path:
        llm_engine = HybridVedicAstronomyEngine(model_path=args.model_path)
        results.append(
            evaluate_predictions(
                bench,
                lambda q: llm_engine.answer(q)["answer"],
                label=args.label,
            )
        )

    json_p, md_p = save_comparison_report(results, args.out_dir, run_name=args.run_name)
    print(f"[REPORT] JSON: {json_p}")
    print(f"[REPORT] Markdown: {md_p}")


if __name__ == "__main__":
    main()
