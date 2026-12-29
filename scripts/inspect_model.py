"""Inspect LiquidAI/LFM2.5-230M architecture, tokenizer, chat template, and LoRA modules."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.model_loader import inspect_model_architecture, load_lfm2_model_and_tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect LFM2.5-230M model & tokenizer.")
    parser.add_argument("--model-id", default="LiquidAI/LFM2.5-230M")
    parser.add_argument("--out", default="outputs/model_inspection.json")
    args = parser.parse_args()

    model, tokenizer = load_lfm2_model_and_tokenizer(model_id=args.model_id)
    report = inspect_model_architecture(model, tokenizer)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
