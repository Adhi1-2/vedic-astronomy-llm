"""Dynamic LFM2.5-230M inspection, tokenizer verification, and LoRA module discovery."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# Lfm2ForCausalLM uses:
#   - Lfm2Attention (GQA):   q_proj, k_proj, v_proj, out_proj
#   - Lfm2ShortConv (conv):  in_proj, out_proj
#   - Lfm2MLP (SwiGLU):      w1, w2, w3
DEFAULT_LFM2_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "out_proj",
    "in_proj",
    "w1",
    "w2",
    "w3",
]


def inspect_model_architecture(model: Any, tokenizer: Any) -> dict[str, Any]:
    """Inspect a loaded Hugging Face model and tokenizer without hardcoding assumptions."""
    cfg = model.config
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    linear_leaf_names: set[str] = set()
    for name, module in model.named_modules():
        cls_name = module.__class__.__name__.lower()
        if "linear" in cls_name and name:
            leaf = name.split(".")[-1]
            if leaf != "lm_head":
                linear_leaf_names.add(leaf)

    matched_targets = [m for m in DEFAULT_LFM2_TARGET_MODULES if m in linear_leaf_names]
    if not matched_targets:
        matched_targets = sorted(linear_leaf_names)

    sample_msgs = [
        {"role": "system", "content": "You are a Vedic astronomy assistant."},
        {"role": "user", "content": "What is a nakṣatra?"},
    ]
    rendered_template = None
    template_ok = False
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        try:
            rendered_template = tokenizer.apply_chat_template(
                sample_msgs, tokenize=False, add_generation_prompt=True
            )
            template_ok = True
        except Exception as exc:
            rendered_template = f"apply_chat_template failed: {exc}"

    return {
        "model_class": model.__class__.__name__,
        "model_type": getattr(cfg, "model_type", "unknown"),
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "hidden_size": getattr(cfg, "hidden_size", None),
        "intermediate_size": getattr(cfg, "intermediate_size", None),
        "num_hidden_layers": getattr(cfg, "num_hidden_layers", None),
        "vocab_size": getattr(cfg, "vocab_size", None),
        "max_position_embeddings": getattr(cfg, "max_position_embeddings", None),
        "layer_types": list(getattr(cfg, "layer_types", []) or []),
        "linear_leaf_modules": sorted(linear_leaf_names),
        "recommended_lora_targets": matched_targets,
        "eos_token": getattr(tokenizer, "eos_token", None),
        "bos_token": getattr(tokenizer, "bos_token", None),
        "pad_token": getattr(tokenizer, "pad_token", None),
        "chat_template_supported": template_ok,
        "chat_template_sample": rendered_template,
    }


def load_lfm2_model_and_tokenizer(
    model_id: str = "LiquidAI/LFM2.5-230M",
    revision: str = "main",
    dtype_str: str = "auto",
    device_map: str = "auto",
    trust_remote_code: bool = False,
) -> tuple[Any, Any]:
    """Load LFM2.5-230M (merged model or PEFT LoRA adapter dir) and tokenizer safely."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_path = Path(model_id)
    adapter_cfg_path = model_path / "adapter_config.json"
    is_adapter = adapter_cfg_path.exists()

    if is_adapter:
        adapter_meta = json.loads(adapter_cfg_path.read_text(encoding="utf-8"))
        base_model_id = str(adapter_meta.get("base_model_name_or_path") or "LiquidAI/LFM2.5-230M")
        tok_source = str(model_path) if (model_path / "tokenizer_config.json").exists() else base_model_id
    else:
        base_model_id = model_id
        tok_source = model_id

    tokenizer = AutoTokenizer.from_pretrained(tok_source, revision=revision, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    if dtype_str == "bf16":
        dtype = torch.bfloat16
    elif dtype_str == "fp16":
        dtype = torch.float16
    elif dtype_str == "fp32":
        dtype = torch.float32
    else:
        dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        revision=revision,
        dtype=dtype,
        device_map=device_map,
        trust_remote_code=trust_remote_code,
    )
    if is_adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(model_path))

    if hasattr(model.config, "use_cache"):
        model.config.use_cache = True
    return model, tokenizer
