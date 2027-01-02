"""Optional DPO preference-tuning runner for citation faithfulness & abstention.

Uses signature introspection so it stays compatible across TRL 0.x/1.x and
transformers 4.x/5.x (including `warmup_ratio` -> `warmup_steps` float mapping).
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

from src.data.formatter import read_jsonl
from src.training.model_loader import load_lfm2_model_and_tokenizer
from src.training.trainer import _accepted_kwargs, build_compatible_sft_config
from src.utils.hardware import detect_hardware, select_training_profile
from src.utils.tracking import generate_run_id


def run_dpo(
    model_path: str,
    dpo_file: str | Path = "data/training/dpo_preferences.jsonl",
    output_dir: str | Path = "checkpoints/vedic_lfm25_dpo",
    training_cfg: dict[str, Any] | None = None,
    *,
    beta: float = 0.1,
    learning_rate: float = 5e-6,
    num_train_epochs: int = 1,
    max_steps: int = -1,
) -> dict[str, Any]:
    """Run lightweight DPO alignment over (prompt, chosen, rejected) triples."""
    from datasets import Dataset
    from trl import DPOConfig, DPOTrainer

    hw = detect_hardware()
    profile = select_training_profile(training_cfg or {}, hw=hw)
    precision = profile.get("precision", "fp32")
    load_dtype = "fp32" if precision == "fp16" else precision
    run_id = generate_run_id("vedic-dpo")

    rows = read_jsonl(dpo_file)
    ds = Dataset.from_list(
        [{"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]} for r in rows]
    )

    model, tokenizer = load_lfm2_model_and_tokenizer(
        model_id=model_path,
        dtype_str=load_dtype,
        device_map="auto" if hw.gpu_available else None,
    )
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dpo_kwargs: dict[str, Any] = {
        "output_dir": str(out_dir),
        "per_device_train_batch_size": max(1, int(profile.get("per_device_train_batch_size", 2)) // 2),
        "gradient_accumulation_steps": int(profile.get("gradient_accumulation_steps", 4)),
        "learning_rate": learning_rate,
        "beta": beta,
        "num_train_epochs": num_train_epochs,
        "max_steps": max_steps,
        "bf16": precision == "bf16",
        "fp16": precision == "fp16",
        "logging_steps": 5,
        "save_steps": 25,
        "report_to": "none",
        "max_length": 768,
        "max_prompt_length": 384,
    }
    dpo_args = build_compatible_sft_config(DPOConfig, dpo_kwargs, warmup_ratio=0.1, run_id=run_id)

    accepted, has_varkw = _accepted_kwargs(DPOTrainer)
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": dpo_args,
        "train_dataset": ds,
    }
    if "processing_class" in accepted or has_varkw:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in accepted:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = DPOTrainer(**trainer_kwargs)
    result = trainer.train()
    final_dir = out_dir / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    return {"run_id": run_id, "final_dir": str(final_dir), "metrics": dict(result.metrics)}
