# Research Report: LFM2.5-230M & Vedic Astronomy Domain

## 1. Base Model Investigation (`LiquidAI/LFM2.5-230M`)

- **Developer / Family:** Liquid AI — LFM2.5 hybrid backbone (`Lfm2ForCausalLM`).
- **Parameters:** ~230M (~461 MB in BF16).
- **Layer Architecture (14 layers total):**
  - 8 stateful gated short-range convolution blocks (`conv_L_cache: 3`)
  - 6 Grouped-Query Attention (GQA) blocks (`num_attention_heads: 16`, `num_key_value_heads: 8`)
  - Layer pattern: `["conv", "conv", "full_attention", "conv", "full_attention", "conv", "full_attention", "conv", "full_attention", "conv", "full_attention", "conv", "full_attention", "conv"]`
- **Dimensions:** `hidden_size = 1024`, `intermediate_size = 2560`, `vocab_size = 65536`, `tie_word_embeddings = true`.
- **Context Length:** `max_position_embeddings = 128000` (recommended stable window: `32,768`).
- **Chat Template:** ChatML-style special tokens (`<|startoftext|>`, `<|im_start|>`, `<|im_end|>`). Always use `tokenizer.apply_chat_template(...)` at runtime rather than manual concatenation.
- **Fine-Tuning Compatibility:**
  - `transformers >= 5.0.0`, `peft`, `trl`
  - PEFT LoRA target modules: `["q_proj", "k_proj", "v_proj", "out_proj", "in_proj", "w1", "w2", "w3"]` (GQA attention: `q_proj/k_proj/v_proj/out_proj`; gated short-conv: `in_proj/out_proj`; SwiGLU MLP: `w1/w2/w3`). Note that `o_proj`, `gate_proj`, `up_proj`, and `down_proj` do **not** exist in `Lfm2ForCausalLM`.
  - Full fine-tuning is also very feasible on Colab Pro (L4/A100) because 230M parameters fit easily in VRAM (~460 MB weights + ~3–4 GB optimizer states in AdamW FP32 master weights).
- **License:** **LFM Open License v1.0** — Apache-2.0-based open weights; free commercial use under $10M USD annual revenue (group-wide); research/education/non-profits exempt; no copyleft requirement on custom fine-tuned weights (revenue cap still applies).

## 2. Why a Hybrid Architecture Matters for a 230M Model

A 230M-parameter model cannot reliably store exact multi-century ephemeris tables or execute error-free floating-point trigonometry in its weights. Therefore, this project combines:

1. **Fine-tuned `LFM2.5-230M`** for domain language, Sanskrit terminology, classical text interpretation, methodological comparison, and tool-call routing.
2. **Deterministic Python Astronomy Engine (`src/astronomy/`)** separating classical Siddhāntic math (`surya_siddhanta`, `aryabhatiya`) from modern analytical ephemeris (`modern_approx` / optional `swisseph` / `skyfield`).
3. **Citation-grounded RAG (`src/retrieval/rag.py`)** retrieving exact verified chunks and glossary entries with source/chapter/verse metadata.

See [../research/sources.md](../research/sources.md) and [../research/dataset_audit.md](../research/dataset_audit.md) for full text inventory and licensing analysis.
