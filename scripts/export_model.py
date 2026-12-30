"""Export fine-tuned LFM2.5-230M model (adapter, optional merged HF model, reload check)."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def export_model(
    base_model_id: str,
    adapter_or_model_dir: str | Path,
    export_dir: str | Path,
    merge_lora: bool = True,
    validate_reload: bool = True,
) -> dict[str, str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    src_dir = Path(adapter_or_model_dir)
    dest = Path(export_dir)
    dest.mkdir(parents=True, exist_ok=True)

    adapter_cfg = src_dir / "adapter_config.json"
    if adapter_cfg.exists() and merge_lora:
        from peft import PeftModel

        print(f"[EXPORT] Merging LoRA adapter {src_dir} into {base_model_id}...")
        base = AutoModelForCausalLM.from_pretrained(base_model_id, dtype=torch.bfloat16, device_map="cpu")
        merged = PeftModel.from_pretrained(base, str(src_dir)).merge_and_unload()
        tok = AutoTokenizer.from_pretrained(str(src_dir) if (src_dir / "tokenizer_config.json").exists() else base_model_id)
        merged.save_pretrained(str(dest), safe_serialization=True)
        tok.save_pretrained(str(dest))
    elif adapter_cfg.exists() and not merge_lora:
        print(f"[EXPORT] Copying unmerged LoRA adapter from {src_dir} -> {dest}")
        if src_dir.resolve() != dest.resolve():
            shutil.copytree(src_dir, dest, dirs_exist_ok=True)
    else:
        print(f"[EXPORT] Saving standalone model from {src_dir} -> {dest}")
        model = AutoModelForCausalLM.from_pretrained(str(src_dir), dtype=torch.bfloat16, device_map="cpu")
        tok = AutoTokenizer.from_pretrained(str(src_dir))
        model.save_pretrained(str(dest), safe_serialization=True)
        tok.save_pretrained(str(dest))

    status = "exported"
    if validate_reload:
        if adapter_cfg.exists() and not merge_lora:
            from peft import PeftModel

            base = AutoModelForCausalLM.from_pretrained(base_model_id, dtype=torch.bfloat16, device_map="cpu")
            reloaded = PeftModel.from_pretrained(base, str(dest))
            n_params = sum(p.numel() for p in reloaded.parameters())
            print(f"[VALIDATE] Unmerged LoRA adapter reload OK ({n_params:,} total params)")
            status = f"validated_adapter_reload_{n_params}"
        else:
            reloaded = AutoModelForCausalLM.from_pretrained(str(dest), dtype=torch.bfloat16, device_map="cpu")
            n_params = sum(p.numel() for p in reloaded.parameters())
            print(f"[VALIDATE] Independent reload OK ({n_params:,} params)")
            status = f"validated_reload_{n_params}"

    print("\nOptional downstream quantization/edge commands:")
    print(f"  MLX (Apple Silicon): mlx_lm.convert --hf-path {dest} --quantize")
    print(f"  GGUF (llama.cpp):    python convert_hf_to_gguf.py {dest} --outtype f16 (verify lfm2 support first)")
    return {"export_dir": str(dest), "status": status}


def main() -> None:
    parser = argparse.ArgumentParser(description="Export & validate fine-tuned LFM2.5-230M.")
    parser.add_argument("--base-model", default="LiquidAI/LFM2.5-230M")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--export-dir", required=True)
    parser.add_argument("--no-merge", action="store_true")
    parser.add_argument("--skip-validate", action="store_true")
    args = parser.parse_args()
    export_model(args.base_model, args.input_dir, args.export_dir, merge_lora=not args.no_merge, validate_reload=not args.skip_validate)


if __name__ == "__main__":
    main()
