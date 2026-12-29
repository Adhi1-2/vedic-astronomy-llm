"""CLI entrypoint for hardware-aware fine-tuning of LiquidAI/LFM2.5-230M."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.trainer import run_training
from src.utils.config import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune LiquidAI/LFM2.5-230M on Vedic astronomy.")
    parser.add_argument("--config", default="configs/training.yaml")
    parser.add_argument("--train-file", default=None)
    parser.add_argument("--val-file", default=None)
    parser.add_argument("--output-dir", default="checkpoints/vedic_lfm25")
    parser.add_argument("--logs-dir", default="outputs/logs")
    parser.add_argument("--method", default=None, choices=["lora", "full_ft", "cpt_then_sft"])
    parser.add_argument("--profile", default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--resume", default="auto")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    result = run_training(
        cfg,
        train_file=args.train_file,
        val_file=args.val_file,
        output_dir=args.output_dir,
        logs_dir=args.logs_dir,
        method_override=args.method,
        profile_override=args.profile,
        max_steps_override=args.max_steps,
        resume_from_checkpoint=args.resume,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
