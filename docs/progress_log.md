# Project Progress Log

## 2026-12-29 — Autonomous Build Session

### Completed & Verified Locally
- Inspected local host environment: Apple M4, 16 GB RAM, 44 GiB available disk, Python 3.13.5, sandbox without outbound internet (aligned with mandatory Google Colab training design).
- Verified `LiquidAI/LFM2.5-230M` architecture details via public documentation: `Lfm2ForCausalLM`, 14 hybrid layers (8 gated conv + 6 GQA), `hidden_size=1024`, `intermediate_size=2560`, `vocab_size=65536`, `tie_word_embeddings=true`, ChatML-style tokens, LoRA target modules `["q_proj", "k_proj", "v_proj", "out_proj", "in_proj", "w1", "w2", "w3"]`, **LFM Open License v1.0**.
- Researched primary Vedic astronomy texts, Archive.org PD editions, GRETIL e-texts, GitHub implementations, and Hugging Face datasets with license audits.
- Built complete `vedic-astronomy-llm` repository, configs, CI workflow (`.github/workflows/validate.yml`), FastAPI backend (`deployment/app.py`), web UI (`deployment/index.html`), Dockerfile, and 3 real `nbformat v4.5` Google Colab notebooks.
- Implemented pure-Python deterministic astronomy engine (`src/astronomy/`), Sanskrit normalizer/transliterator/glossary (`src/sanskrit/`), data pipeline (`src/data/`), BM25 citation RAG (`src/retrieval/rag.py`), hardware-aware trainer (`src/training/`), evaluation harness (`src/evaluation/`), and hybrid inference engine (`src/inference/engine.py`).
- Generated verified seed datasets (`domain_knowledge`, `mathematical_reasoning`, `sanskrit_understanding`, `instruction_following`, `source_based_qa`, `scientific_comparison`, `general_retention_replay`) and held-out benchmark (`vedic_astronomy_benchmark.jsonl`, `general_retention.jsonl`) with **0.00% train–benchmark contamination** (`50 train / 9 val / 9 test`).
- Fixed two real bugs uncovered by unit tests: (1) indentation preservation for IPython magics in `scripts/validate_notebooks.py`, and (2) Sanskrit `sh`/`s` diacritic folding + English stopwords + title boosting in `src/sanskrit/glossary.py` and `src/retrieval/rag.py`.
- Verified **23/23 pytest tests passing**, **3/3 Colab notebooks passing JSON + AST validation**, and recorded real `deterministic_tools_rag` benchmark baseline (`outputs/evaluations/deterministic_baseline.md`: 57.14% overall pass rate, 100% domain knowledge / Sanskrit terminology / source attribution, 0.00% hallucination rate).

### Pending Execution in Google Colab (Requires GPU & Outbound Network)
- Pushing this local git repo to `https://github.com/Adhi1-2/vedic-astronomy-llm`.
- Downloading live external corpora (`surya_siddhanta_burgess_1860`, etc.) into Google Drive.
- Loading `LiquidAI/LFM2.5-230M` weights and running baseline LLM evaluation on Colab GPU.
- Executing SFT / LoRA / Full-FT / CPT experiments and recording real loss & fine-tuned vs. baseline evaluation metrics.
- Exporting merged weights to Google Drive / Hugging Face Hub and testing optional GGUF/MLX/ONNX conversions.
