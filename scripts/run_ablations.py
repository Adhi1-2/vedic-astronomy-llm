"""Systematic ablation runner comparing LoRA ranks, learning rates, and Full FT."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.benchmark import evaluate_predictions, load_benchmark, save_comparison_report
from src.inference.engine import HybridVedicAstronomyEngine
from src.training.trainer import run_training
from src.utils.config import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Run training ablations from configs/training.yaml.")
    parser.add_argument("--config", default="configs/training.yaml")
    parser.add_argument("--out-root", default="checkpoints/ablations")
    parser.add_argument("--eval-out", default="outputs/evaluations")
    parser.add_argument("--benchmark", default="data/evaluation/vedic_astronomy_benchmark.jsonl")
    parser.add_argument("--general-eval", default="data/evaluation/general_retention.jsonl")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--only", nargs="*", default=None, help="Subset of ablation names to run.")
    args = parser.parse_args()

    base_cfg = load_yaml(args.config)
    ablations = list(base_cfg.get("ablations", []))
    if args.only:
        allowed = set(args.only)
        ablations = [a for a in ablations if a.get("name") in allowed]

    bench = load_benchmark(args.benchmark)
    gen_p = Path(args.general_eval)
    if gen_p.exists():
        bench = bench + load_benchmark(gen_p)

    summary_rows = []
    eval_results = []
    for exp in ablations:
        name = str(exp["name"])
        cfg = copy.deepcopy(base_cfg)
        method = str(exp.get("method", "lora"))
        cfg["experiment"]["method"] = method
        cfg["experiment"]["run_id_prefix"] = name
        if "r" in exp:
            cfg["lora"]["r"] = int(exp["r"])
        if "lora_alpha" in exp:
            cfg["lora"]["lora_alpha"] = int(exp["lora_alpha"])
        if "epochs" in exp:
            cfg["optimization"]["num_train_epochs"] = int(exp["epochs"])
        if "learning_rate" in exp:
            lr = float(exp["learning_rate"])
            cfg["optimization"]["learning_rate_lora"] = lr
            cfg["optimization"]["learning_rate_full"] = lr
            cfg["optimization"]["learning_rate_cpt"] = lr

        print(f"\n=== Running ablation: {name} (method={method}) ===")
        run_res = run_training(
            cfg,
            output_dir=Path(args.out_root) / name,
            logs_dir=Path(args.eval_out) / "ablation_logs",
            method_override=method,
            max_steps_override=args.max_steps,
            resume_from_checkpoint="auto",
        )
        summary_rows.append(run_res)
        eng = HybridVedicAstronomyEngine(model_path=run_res["final_dir"])
        eval_results.append(evaluate_predictions(bench, lambda q: eng.answer(q)["answer"], label=name))

    if eval_results:
        jp, mp = save_comparison_report(eval_results, args.eval_out, run_name="ablation_comparison")
        print(f"\n[ABLATIONS] JSON: {jp}\n[ABLATIONS] Markdown: {mp}")
    summary_path = Path(args.eval_out) / "ablation_runs.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
