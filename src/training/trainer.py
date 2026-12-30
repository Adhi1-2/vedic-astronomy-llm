"""Hardware-aware fine-tuning runner for LiquidAI/LFM2.5-230M (LoRA / Full FT / CPT).

Supports Colab Free Tier (T4) & Colab Pro (L4/A100), checkpoint recovery from
Google Drive, GPU memory monitoring, sanity-check step verification, and manifests.
"""

from __future__ import annotations

import inspect
import json
import os
from pathlib import Path
from typing import Any

from src.data.formatter import read_jsonl, render_with_tokenizer
from src.training.model_loader import (
    DEFAULT_LFM2_TARGET_MODULES,
    inspect_model_architecture,
    load_lfm2_model_and_tokenizer,
)
from src.utils.hardware import detect_hardware, select_training_profile
from src.utils.tracking import generate_run_id, write_experiment_manifest


def find_latest_checkpoint(output_dir: str | Path) -> str | None:
    """Locate the highest-step Hugging Face checkpoint-* folder if present."""
    root = Path(output_dir)
    if not root.exists():
        return None
    ckpts = []
    for d in root.iterdir():
        if d.is_dir() and d.name.startswith("checkpoint-"):
            try:
                step = int(d.name.split("-")[-1])
                ckpts.append((step, str(d)))
            except ValueError:
                continue
    if not ckpts:
        return None
    ckpts.sort(key=lambda x: x[0])
    return ckpts[-1][1]


def log_gpu_memory(prefix: str = "") -> dict[str, float]:
    """Return current CUDA VRAM usage in GB (safe no-op on CPU/MPS)."""
    try:
        import torch

        if torch.cuda.is_available():
            alloc = round(torch.cuda.memory_allocated() / (1024**3), 3)
            reserved = round(torch.cuda.memory_reserved() / (1024**3), 3)
            peak = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
            stats = {"allocated_gb": alloc, "reserved_gb": reserved, "peak_gb": peak}
            print(f"[GPU Memory]{(' ' + prefix) if prefix else ''} alloc={alloc}GB reserved={reserved}GB peak={peak}GB")
            return stats
    except ImportError:
        pass
    return {"allocated_gb": 0.0, "reserved_gb": 0.0, "peak_gb": 0.0}


def _accepted_kwargs(cls_or_fn: Any) -> tuple[set[str], bool]:
    """Return (parameter_names, accepts_var_kwargs) for a class or callable."""
    sig = inspect.signature(cls_or_fn.__init__ if inspect.isclass(cls_or_fn) else cls_or_fn)
    names: set[str] = set()
    has_varkw = False
    for name, param in sig.parameters.items():
        if name == "self":
            continue
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            has_varkw = True
        elif param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY):
            names.add(name)
    return names, has_varkw


def build_compatible_sft_config(
    sft_config_cls: Any,
    raw_kwargs: dict[str, Any],
    *,
    warmup_ratio: float | None = None,
    run_id: str = "run",
) -> Any:
    """Instantiate TRL SFTConfig safely across transformers 4.x/5.x and TRL 0.x/1.x.

    Handles breaking renames/removals via signature introspection rather than
    blind try/except TypeError fallbacks:
      - transformers >= 5.0 removed `warmup_ratio`; `warmup_steps` accepts a float ratio in [0, 1).
      - TRL renamed `max_seq_length` -> `max_length`.
      - transformers renamed `evaluation_strategy` -> `eval_strategy`.
      - Drops any remaining unsupported kwargs with an explicit warning.
    """
    kwargs = dict(raw_kwargs)
    accepted, has_varkw = _accepted_kwargs(sft_config_cls)

    if not has_varkw:
        # Handle warmup_ratio -> warmup_steps (float ratio in transformers 5.x)
        if warmup_ratio is not None:
            if "warmup_ratio" in accepted:
                kwargs["warmup_ratio"] = float(warmup_ratio)
                kwargs.pop("warmup_steps", None)
            elif "warmup_steps" in accepted:
                kwargs["warmup_steps"] = float(warmup_ratio)
                kwargs.pop("warmup_ratio", None)
                print(f"[{run_id}] Compatibility: mapped warmup_ratio={warmup_ratio} -> warmup_steps={float(warmup_ratio)} (transformers 5.x/TRL 1.x).")
        elif "warmup_ratio" in kwargs and "warmup_ratio" not in accepted:
            ratio = float(kwargs.pop("warmup_ratio"))
            if "warmup_steps" in accepted:
                kwargs["warmup_steps"] = ratio
                print(f"[{run_id}] Compatibility: mapped warmup_ratio={ratio} -> warmup_steps={ratio}.")

        # Handle max_length <-> max_seq_length
        if "max_length" in kwargs and "max_length" not in accepted and "max_seq_length" in accepted:
            kwargs["max_seq_length"] = kwargs.pop("max_length")
        elif "max_seq_length" in kwargs and "max_seq_length" not in accepted and "max_length" in accepted:
            kwargs["max_length"] = kwargs.pop("max_seq_length")

        # Handle eval_strategy <-> evaluation_strategy
        if "eval_strategy" in kwargs and "eval_strategy" not in accepted and "evaluation_strategy" in accepted:
            kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")
        elif "evaluation_strategy" in kwargs and "evaluation_strategy" not in accepted and "eval_strategy" in accepted:
            kwargs["eval_strategy"] = kwargs.pop("evaluation_strategy")

        # Remove None optional fields & any unknown keys safely
        dropped = sorted(k for k in list(kwargs.keys()) if k not in accepted)
        if dropped:
            print(f"[{run_id}] Compatibility: dropping unsupported SFTConfig kwargs: {dropped}")
            for k in dropped:
                kwargs.pop(k, None)
    elif warmup_ratio is not None:
        kwargs["warmup_ratio"] = float(warmup_ratio)

    return sft_config_cls(**kwargs)


def build_compatible_sft_trainer(
    sft_trainer_cls: Any,
    *,
    tokenizer: Any,
    **trainer_kwargs: Any,
) -> Any:
    """Instantiate TRL SFTTrainer using `processing_class` (TRL >= 0.12) or `tokenizer`."""
    accepted, has_varkw = _accepted_kwargs(sft_trainer_cls)
    kwargs = dict(trainer_kwargs)
    if "processing_class" in accepted or has_varkw:
        kwargs["processing_class"] = tokenizer
    elif "tokenizer" in accepted:
        kwargs["tokenizer"] = tokenizer
    if not has_varkw:
        dropped = sorted(k for k in list(kwargs.keys()) if k not in accepted)
        if dropped:
            for k in dropped:
                kwargs.pop(k, None)
    return sft_trainer_cls(**kwargs)


def build_hf_text_dataset(jsonl_path: str | Path, tokenizer: Any) -> Any:
    """Load JSONL chat records and render with the model's exact tokenizer chat template."""
    from datasets import Dataset

    rows = read_jsonl(jsonl_path)
    texts = []
    for r in rows:
        if "messages" in r:
            texts.append(render_with_tokenizer(r["messages"], tokenizer=tokenizer))
        elif "text" in r:
            texts.append(str(r["text"]))
    return Dataset.from_dict({"text": texts})


def run_training(
    training_cfg: dict[str, Any],
    *,
    train_file: str | Path | None = None,
    val_file: str | Path | None = None,
    output_dir: str | Path = "checkpoints/run_default",
    logs_dir: str | Path = "outputs/logs",
    method_override: str | None = None,
    profile_override: str | None = None,
    max_steps_override: int | None = None,
    max_seq_length_override: int | None = None,
    resume_from_checkpoint: str | bool | None = "auto",
    run_sanity_batch: bool = True,
) -> dict[str, Any]:
    """Execute hardware-aware SFT/LoRA/Full-FT training with resumable checkpoints."""
    import torch
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer

    hw = detect_hardware()
    profile = select_training_profile(training_cfg, hw=hw, override_profile=profile_override)
    exp_cfg = training_cfg.get("experiment", {})
    opt_cfg = training_cfg.get("optimization", {})
    lora_cfg = training_cfg.get("lora", {})
    model_cfg = training_cfg.get("model", {})

    method = method_override or (
        profile.get("method", "lora") if exp_cfg.get("method", "auto") == "auto" else exp_cfg["method"]
    )
    precision = profile.get("precision", "fp32")
    run_id = generate_run_id(exp_cfg.get("run_id_prefix", "vedic-lfm25"))

    train_path = Path(train_file or training_cfg["data"]["train_file"])
    val_path = Path(val_file or training_cfg["data"]["val_file"])
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    seed = int(exp_cfg.get("seed", 42))
    torch.manual_seed(seed)

    # Under AMP fp16=True, load master weights in fp32 so GradScaler does not fail
    # with "Attempting to unscale FP16 gradients".
    load_dtype = "fp32" if precision == "fp16" else precision
    model, tokenizer = load_lfm2_model_and_tokenizer(
        model_id=model_cfg.get("model_id", "LiquidAI/LFM2.5-230M"),
        revision=model_cfg.get("revision", "main"),
        dtype_str=load_dtype,
        device_map="auto" if hw.gpu_available else None,
        trust_remote_code=bool(model_cfg.get("trust_remote_code", False)),
    )
    arch = inspect_model_architecture(model, tokenizer)
    print(f"[{run_id}] Loaded {arch['model_class']} ({arch['total_parameters']:,} params) | profile={profile['profile_name']} | method={method}")

    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    peft_config = None
    if method == "lora":
        from peft import LoraConfig

        targets = arch["recommended_lora_targets"] or lora_cfg.get("target_modules", DEFAULT_LFM2_TARGET_MODULES)
        peft_config = LoraConfig(
            r=int(lora_cfg.get("r", 16)),
            lora_alpha=int(lora_cfg.get("lora_alpha", 32)),
            lora_dropout=float(lora_cfg.get("lora_dropout", 0.05)),
            bias=str(lora_cfg.get("bias", "none")),
            target_modules=targets,
            task_type="CAUSAL_LM",
        )
        lr = float(opt_cfg.get("learning_rate_lora", 2e-4))
    elif method == "cpt_then_sft":
        lr = float(opt_cfg.get("learning_rate_cpt", 5e-5))
    else:
        lr = float(opt_cfg.get("learning_rate_full", 3e-5))

    train_ds = build_hf_text_dataset(train_path, tokenizer)
    val_ds = build_hf_text_dataset(val_path, tokenizer) if val_path.exists() else None

    if run_sanity_batch and len(train_ds) > 0:
        sample_toks = tokenizer(
            train_ds[0]["text"],
            return_tensors="pt",
            truncation=True,
            max_length=256,
            add_special_tokens=False,
        )
        device = next(model.parameters()).device
        sample_toks = {k: v.to(device) for k, v in sample_toks.items()}
        model.train()
        out = model(**sample_toks, labels=sample_toks["input_ids"])
        if not torch.isfinite(out.loss):
            raise RuntimeError(f"Sanity check failed: non-finite loss {out.loss}")
        out.loss.backward()
        model.zero_grad(set_to_none=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"[{run_id}] Sanity batch passed | loss={float(out.loss.detach().cpu()):.4f}")
        log_gpu_memory("after_sanity")

    max_steps = int(max_steps_override) if max_steps_override is not None else int(profile.get("max_steps", -1))
    effective_max_len = int(
        max_seq_length_override
        if max_seq_length_override is not None
        else profile.get("max_seq_length", training_cfg.get("data", {}).get("max_seq_length", 1024))
    )

    per_device_bs = int(profile.get("per_device_train_batch_size", 4))
    grad_accum = int(profile.get("gradient_accumulation_steps", 8))
    num_epochs = float(opt_cfg.get("num_train_epochs", 3))
    eval_steps_val = int(opt_cfg.get("eval_steps", 100)) if val_ds is not None else None
    save_steps_val = int(opt_cfg.get("save_steps", 100))
    load_best = bool(opt_cfg.get("load_best_model_at_end", True)) if val_ds is not None else False

    eff_batch = max(1, per_device_bs * grad_accum)
    steps_per_epoch = max(1, (len(train_ds) + eff_batch - 1) // eff_batch)
    est_total_steps = max_steps if max_steps > 0 else max(1, int(round(steps_per_epoch * num_epochs)))
    if val_ds is not None and est_total_steps < save_steps_val:
        new_step = max(1, est_total_steps // 2) if est_total_steps >= 2 else 1
        print(
            f"[{run_id}] Auto-adjusting eval_steps/save_steps from {eval_steps_val}/{save_steps_val} "
            f"to {new_step} because estimated total steps = {est_total_steps} (train={len(train_ds)}, eff_batch={eff_batch})."
        )
        eval_steps_val = new_step
        save_steps_val = new_step
    elif load_best and eval_steps_val and (save_steps_val % eval_steps_val != 0):
        print(f"[{run_id}] Aligning save_steps ({save_steps_val}) to eval_steps ({eval_steps_val}) for load_best_model_at_end.")
        save_steps_val = eval_steps_val

    warmup_ratio_val = opt_cfg.get("warmup_ratio", 0.05)

    sft_kwargs: dict[str, Any] = {
        "output_dir": str(out_dir),
        "per_device_train_batch_size": per_device_bs,
        "per_device_eval_batch_size": max(1, per_device_bs // 2),
        "gradient_accumulation_steps": grad_accum,
        "learning_rate": lr,
        "weight_decay": float(opt_cfg.get("weight_decay", 0.01)),
        "lr_scheduler_type": str(opt_cfg.get("lr_scheduler_type", "cosine")),
        "max_grad_norm": float(opt_cfg.get("max_grad_norm", 1.0)),
        "num_train_epochs": num_epochs,
        "max_steps": max_steps,
        "logging_steps": min(int(opt_cfg.get("logging_steps", 10)), max(1, est_total_steps)),
        "save_strategy": "steps",
        "save_steps": save_steps_val,
        "save_total_limit": int(opt_cfg.get("save_total_limit", 3)),
        "eval_strategy": "steps" if val_ds is not None else "no",
        "load_best_model_at_end": load_best,
        "bf16": precision == "bf16",
        "fp16": precision == "fp16",
        "optim": str(profile.get("optimizer", "adamw_torch")),
        "dataloader_num_workers": int(profile.get("dataloader_num_workers", 0)),
        "gradient_checkpointing": bool(profile.get("gradient_checkpointing", False)),
        "seed": seed,
        "report_to": "none",
        "dataset_text_field": "text",
        "max_length": effective_max_len,
    }
    if val_ds is not None:
        sft_kwargs["eval_steps"] = eval_steps_val
        sft_kwargs["metric_for_best_model"] = str(opt_cfg.get("metric_for_best_model", "eval_loss"))

    sft_args = build_compatible_sft_config(
        SFTConfig,
        sft_kwargs,
        warmup_ratio=float(warmup_ratio_val) if warmup_ratio_val is not None else None,
        run_id=run_id,
    )

    class MemoryMonitorCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and torch.cuda.is_available():
                logs["gpu_mem_peak_gb"] = round(torch.cuda.max_memory_allocated() / (1024**3), 3)

    trainer = build_compatible_sft_trainer(
        SFTTrainer,
        tokenizer=tokenizer,
        model=model,
        args=sft_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        peft_config=peft_config,
        callbacks=[MemoryMonitorCallback()],
    )

    resume_path: str | bool | None = None
    if isinstance(resume_from_checkpoint, str):
        norm_resume = resume_from_checkpoint.strip().lower()
        if norm_resume == "auto":
            resume_path = find_latest_checkpoint(out_dir)
        elif norm_resume in ("", "none", "false"):
            resume_path = None
        else:
            resume_path = resume_from_checkpoint.strip()
    elif isinstance(resume_from_checkpoint, bool):
        resume_path = find_latest_checkpoint(out_dir) if resume_from_checkpoint else None
    if resume_path:
        print(f"[{run_id}] Resuming from checkpoint: {resume_path}")

    train_result = trainer.train(resume_from_checkpoint=resume_path)
    metrics = dict(train_result.metrics)
    if val_ds is not None:
        eval_metrics = trainer.evaluate()
        metrics.update(eval_metrics)

    final_dir = out_dir / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    manifest_path = write_experiment_manifest(
        output_dir=logs_dir,
        run_id=run_id,
        config={"training_cfg": training_cfg, "selected_profile": profile, "method": method, "architecture": arch},
        hardware=hw.to_dict(),
        dataset_files=[train_path] + ([val_path] if val_path.exists() else []),
        metrics=metrics,
        checkpoint_dir=str(final_dir),
    )

    os.makedirs(logs_dir, exist_ok=True)
    history_path = Path(logs_dir) / f"{run_id}_history.json"
    with history_path.open("w", encoding="utf-8") as fh:
        json.dump(trainer.state.log_history, fh, indent=2)

    return {
        "run_id": run_id,
        "method": method,
        "profile": profile["profile_name"],
        "final_dir": str(final_dir),
        "manifest_path": str(manifest_path),
        "history_path": str(history_path),
        "metrics": metrics,
    }
