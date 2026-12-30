"""Unit tests for model config, hardware selector, and dynamic LoRA target inspection."""

from src.training.model_loader import DEFAULT_LFM2_TARGET_MODULES, inspect_model_architecture
from src.utils.config import load_yaml
from src.utils.hardware import detect_hardware, select_training_profile


class _FakeLinear:
    pass


class _FakeConfig:
    model_type = "lfm2"
    hidden_size = 1024
    intermediate_size = 2560
    num_hidden_layers = 14
    vocab_size = 65536
    max_position_embeddings = 128000
    layer_types = ["conv", "conv", "full_attention"]


class _FakeParam:
    requires_grad = True

    def numel(self):
        return 100


class _FakeModel:
    config = _FakeConfig()

    def parameters(self):
        return [_FakeParam(), _FakeParam()]

    def named_modules(self):
        yield "model.layers.0.conv.in_proj", _FakeLinear()
        yield "model.layers.0.conv.out_proj", _FakeLinear()
        yield "model.layers.2.self_attn.q_proj", _FakeLinear()
        yield "model.layers.2.self_attn.k_proj", _FakeLinear()
        yield "model.layers.2.self_attn.v_proj", _FakeLinear()
        yield "model.layers.2.self_attn.out_proj", _FakeLinear()
        yield "model.layers.0.feed_forward.w1", _FakeLinear()
        yield "model.layers.0.feed_forward.w2", _FakeLinear()
        yield "model.layers.0.feed_forward.w3", _FakeLinear()
        yield "lm_head", _FakeLinear()


class _FakeTokenizer:
    eos_token = "<|im_end|>"
    bos_token = "<|startoftext|>"
    pad_token = "<|im_end|>"
    chat_template = "chatml"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "<|startoftext|><|im_start|>user\n" + messages[-1]["content"] + "<|im_end|>"


def test_base_model_yaml_and_inspection():
    cfg = load_yaml("configs/base_model.yaml")
    train_cfg = load_yaml("configs/training.yaml")
    assert cfg["model_id"] == "LiquidAI/LFM2.5-230M"
    assert cfg["architecture"]["num_hidden_layers"] == 14
    assert cfg["architecture"]["tie_word_embeddings"] is True
    assert cfg["peft"]["recommended_target_modules"] == DEFAULT_LFM2_TARGET_MODULES
    assert train_cfg["lora"]["target_modules"] == DEFAULT_LFM2_TARGET_MODULES
    for attn_mod in ("q_proj", "k_proj", "v_proj", "out_proj"):
        assert attn_mod in DEFAULT_LFM2_TARGET_MODULES

    report = inspect_model_architecture(_FakeModel(), _FakeTokenizer())
    assert report["model_type"] == "lfm2"
    assert report["total_parameters"] == 200
    assert report["chat_template_supported"] is True
    assert report["recommended_lora_targets"] == DEFAULT_LFM2_TARGET_MODULES
    assert "lm_head" not in report["linear_leaf_modules"]


def test_hardware_detection_and_profile_selection():
    train_cfg = load_yaml("configs/training.yaml")
    hw = detect_hardware()
    assert hw.ram_gb >= 0.0
    selected = select_training_profile(train_cfg, hw=hw)
    assert "profile_name" in selected
    t4 = select_training_profile(train_cfg, hw=hw, override_profile="colab_t4_16gb")
    assert t4["method"] == "lora" and t4["precision"] == "fp16"
    a100 = select_training_profile(train_cfg, hw=hw, override_profile="colab_a100_40gb")
    assert a100["method"] == "full_ft" and a100["precision"] == "bf16"


def test_sft_config_and_trainer_compatibility_v5_and_v4():
    from src.training.trainer import build_compatible_sft_config, build_compatible_sft_trainer

    # Simulate transformers >= 5.0 + TRL >= 1.x (no warmup_ratio, no max_seq_length)
    class _SFTConfigV5:
        def __init__(self, output_dir, warmup_steps=0, max_length=1024, eval_strategy="no", dataset_text_field="text"):
            self.kwargs = {
                "output_dir": output_dir,
                "warmup_steps": warmup_steps,
                "max_length": max_length,
                "eval_strategy": eval_strategy,
                "dataset_text_field": dataset_text_field,
            }

    cfg5 = build_compatible_sft_config(
        _SFTConfigV5,
        {
            "output_dir": "ckpts",
            "max_length": 512,
            "eval_strategy": "steps",
            "dataset_text_field": "text",
            "nonexistent_future_flag": True,
        },
        warmup_ratio=0.05,
    )
    assert cfg5.kwargs["warmup_steps"] == 0.05
    assert cfg5.kwargs["max_length"] == 512
    assert cfg5.kwargs["eval_strategy"] == "steps"
    assert "nonexistent_future_flag" not in cfg5.kwargs

    # Simulate older transformers 4.x + TRL 0.x (warmup_ratio, max_seq_length, evaluation_strategy)
    class _SFTConfigV4:
        def __init__(self, output_dir, warmup_ratio=0.0, max_seq_length=1024, evaluation_strategy="no"):
            self.kwargs = {
                "output_dir": output_dir,
                "warmup_ratio": warmup_ratio,
                "max_seq_length": max_seq_length,
                "evaluation_strategy": evaluation_strategy,
            }

    cfg4 = build_compatible_sft_config(
        _SFTConfigV4,
        {"output_dir": "ckpts", "max_length": 768, "eval_strategy": "steps"},
        warmup_ratio=0.1,
    )
    assert cfg4.kwargs["warmup_ratio"] == 0.1
    assert cfg4.kwargs["max_seq_length"] == 768
    assert cfg4.kwargs["evaluation_strategy"] == "steps"

    # Simulate TRL 1.x (processing_class) vs older TRL (tokenizer)
    class _TrainerV1:
        def __init__(self, model, args, processing_class=None):
            self.tok = processing_class

    class _TrainerV0:
        def __init__(self, model, args, tokenizer=None):
            self.tok = tokenizer

    assert build_compatible_sft_trainer(_TrainerV1, tokenizer="TOK", model="M", args="A").tok == "TOK"
    assert build_compatible_sft_trainer(_TrainerV0, tokenizer="TOK", model="M", args="A").tok == "TOK"
