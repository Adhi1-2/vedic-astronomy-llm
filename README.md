# Vedic Astronomy Specialized LLM (`LiquidAI/LFM2.5-230M`)

A reproducible research, data-engineering, fine-tuning, evaluation, and hybrid deployment repository transforming **`LiquidAI/LFM2.5-230M`** into a specialized, source-grounded **Vedic Astronomy (Jyotiṣa Gaṇita / Indian Mathematical Astronomy)** system.

> **Important Scope Distinction:** This project focuses strictly on **mathematical and observational Indian astronomy** (*Vedāṅga Jyotiṣa*, *Sūrya Siddhānta*, *Āryabhaṭīya*, *Brāhmasphuṭasiddhānta*, *Siddhānta Śiromaṇi*, *Pañcasiddhāntikā*). It separates classical Siddhāntic calculations from modern observational astronomy and excludes predictive astrology (*Phalita Jyotiṣa*).

---

## Architecture: Hybrid LLM + Deterministic Astronomy Engine + RAG

A 230M-parameter model cannot reliably memorize multi-century ephemerides or execute error-free floating-point trigonometry inside its weights. This project combines:

1. **Fine-tuned `LiquidAI/LFM2.5-230M`** (`Lfm2ForCausalLM`: 14 hybrid layers — 8 gated short-range convolutions + 6 GQA attention layers, `vocab_size=65536`, **LFM Open License v1.0**).
2. **Deterministic Python Astronomy Engine (`src/astronomy/`)** separating:
   - Classical **Sūrya Siddhānta** & **Āryabhaṭīya** (*Mahāyuga* integers, *ahargaṇa*, *manda* epicycle equation of center).
   - Modern **analytical ephemeris** (pure-Python Meeus Ch. 25/47 + linear Lahiri ayanāṁśa; zero AGPL deps, optional `pyswisseph` hook).
   - **Pañcāṅga** (*Tithi*, *Vāra*, *Nakṣatra*, *Yoga*, *Karaṇa*, *Ayana*, *Ṛtu*, sunrise/sunset) & **eclipse node-proximity screening**.
3. **Sanskrit Linguistics Toolkit (`src/sanskrit/`)** — Devanagari NFC normalization, OCR noise scoring, pure-Python Devanagari ↔ IAST transliteration, and curated astronomy glossary.
4. **Citation-Grounded BM25 RAG (`src/retrieval/rag.py`)** — diacritic-tolerant retrieval preserving source/chapter metadata.

---

## Exact Workflow: GitHub → Google Colab → Fine-Tuning → Export

> **Training Environment:** Google Colab is the **mandatory** primary training environment. This repository automatically detects free-tier **T4 (FP16 LoRA)** and Colab Pro **L4/A100 (BF16 Full Fine-Tuning / LoRA)** GPUs.

1. **Push this repository to GitHub** (`https://github.com/Adhi1-2/vedic-astronomy-llm`).
2. **Open `notebooks/Vedic_Astronomy_LFM2_230M_Training.ipynb` in Google Colab** and set **Runtime → Change runtime type → GPU** (T4, L4, or A100).
3. **Section 1 — Project Initialization:** Verify `GITHUB_REPO_URL` (`https://github.com/Adhi1-2/vedic-astronomy-llm.git`), clone, and install dependencies (`transformers>=5.0.0`, `peft`, `trl`, `datasets`, `accelerate`).
4. **Section 2 — Google Drive Integration:** Mount Google Drive to create persistent storage:
   ```
   MyDrive/VedicAstronomyLLM/
   ├── datasets/       # Cached raw open/PD downloads
   ├── processed/      # Cleaned & chunked corpora
   ├── checkpoints/    # Resumable training checkpoints
   ├── final_models/   # Exported merged/adapter models
   ├── logs/           # Experiment manifests & loss histories
   └── evaluations/    # Benchmark JSON & Markdown reports
   ```
5. **Section 3 — GPU Detection:** Automatically selects `colab_t4_16gb`, `colab_l4_24gb`, or `colab_a100_40gb`.
6. **Section 4 — Base Model Inspection:** Loads `LiquidAI/LFM2.5-230M`, validates `tokenizer.apply_chat_template`, inspects LoRA targets (`q_proj`, `k_proj`, `v_proj`, `out_proj`, `in_proj`, `w1`, `w2`, `w3`), and runs baseline inference.
7. **Sections 5–7 — Dataset Acquisition, Processing & Inspection:** Downloads only `approved` public-domain/open sources (`datasets/dataset_catalog.yaml`), cleans OCR noise, separates astronomy from predictive astrology, deduplicates, builds the 6 specialized datasets + held-out benchmark, and plots token lengths.
8. **Sections 8–9 — Fine-Tuning & Checkpoint Recovery:** Runs a finite-loss gradient sanity check, monitors VRAM, trains with `RESUME_CHECKPOINT="auto"` on Google Drive, and writes a SHA-256 experiment manifest.
9. **Sections 10–11 — Evaluation & Model Export:** Compares `base_lfm25_230m` vs `finetuned_hybrid_lfm25` vs `deterministic_tools_rag`, exports merged BF16 Hugging Face weights, verifies reload, and prints optional MLX/GGUF commands.
10. **Section 12 — GitHub Sync:** Copies only lightweight reports/configs back to the repo (never large weights or credentials).

---

## Local Verification & Lightweight Deployment (No GPU Required)

```bash
# Build verified seed datasets & train/val/test splits + contamination audit
python3 scripts/build_seed_datasets.py
python3 scripts/prepare_training_data.py

# Validate Colab notebooks (JSON + Python AST)
python3 scripts/validate_notebooks.py

# Run unit tests
pytest -v

# Run benchmark on the deterministic engine + citation RAG
python3 scripts/evaluate.py --mode deterministic

# Launch web UI (after installing requirements-deploy.txt)
uvicorn deployment.app:app --host 0.0.0.0 --port 8000
```

---

## Repository Structure

```
vedic-astronomy-llm/
├── configs/             # base_model.yaml, training.yaml, datasets.yaml, evaluation.yaml
├── datasets/            # dataset_catalog.yaml (licensing & audit gate)
├── research/            # sources.md, dataset_audit.md
├── docs/                # research, architecture, training_guide, dataset_licensing, deployment, progress_log
├── data/                # Verified seed JSONL datasets & held-out benchmark
├── notebooks/           # Training, Dataset Exploration, and Model Evaluation Colab notebooks
├── scripts/             # Download, preprocess, seed builder, split, inspect, train, evaluate, export, validate
├── src/                 # astronomy/, sanskrit/, data/, retrieval/, training/, evaluation/, inference/, utils/
├── deployment/          # FastAPI server, web chat & Pañcāṅga UI, Dockerfile
├── tests/               # Unit tests covering math, Sanskrit, datasets, notebooks, RAG, model loader
└── .github/workflows/   # Automated CI validation
```

---

## Current Project Status (Verified vs. Pending Colab Execution)

**Completed & Verified Locally:**
- Complete repository structure, configs, research reports, license-audited dataset catalog, and CI workflow.
- Pure-Python deterministic astronomy engine (`Sūrya Siddhānta`, `Āryabhaṭīya`, modern Meeus analytical ephemeris, Pañcāṅga, calendar conversions, eclipse screening).
- Sanskrit Unicode normalizer, Devanagari ↔ IAST transliterator, and curated astronomy glossary.
- Data cleaning, astrology/astronomy filter, exact + Jaccard dedup, chapter/verse chunking, ChatML formatter, stratified splitter, and 8-gram contamination auditor.
- 6 verified seed training datasets + general replay + held-out benchmark with SHA-256 manifests.
- BM25 citation RAG, hybrid inference engine, FastAPI + web UI, and 3 valid `nbformat v4.5` Colab notebooks.

**Pending Execution in Google Colab (Not Executed Locally):**
- Live download of external Archive.org / Hugging Face datasets (local sandbox has no outbound network).
- Loading `LiquidAI/LFM2.5-230M` weights and running GPU fine-tuning / ablation runs.
- Fine-tuned vs. baseline LLM benchmark numbers (never fabricated here — generated when you run Section 10 in Colab).
- Pushing this local git repository to your GitHub account.

## Known Limitations & Roadmap
- `siddhanta.py` v0.1 implements *manda* corrections for Sun & Moon and mean longitudes for the 5 planets; adding *śīghra* corrections and lunar latitude/parallax calculations is the next astronomical milestone.
- `modern_approx.py` uses analytical Meeus series (~0.1° Moon accuracy); enable `pyswisseph` only after reviewing its AGPLv3/commercial license.
- Seed datasets are intentionally compact and high-precision; scale them in Colab by running `scripts/download_datasets.py` + `scripts/preprocess_data.py` and extracting verified verse-grounded QA pairs from cleaned *Sūrya Siddhānta* / *Pañcasiddhāntikā* chunks.
