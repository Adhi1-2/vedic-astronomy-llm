# Google Colab Training Guide

## End-to-End Flow

`GitHub → Google Colab → GPU Detection → Google Drive Mount → Dataset Preparation → Fine-Tuning → Evaluation → Model Export`

### Step 1: Open the Training Notebook in Google Colab
Upload or open `notebooks/Vedic_Astronomy_LFM2_230M_Training.ipynb` from your GitHub repository:
- Go to **Runtime → Change runtime type → Hardware accelerator → GPU** (Free Tier `T4` or Pro `L4` / `A100`).

### Step 2: Configure Repository URL
In Section 1 of the notebook, replace `USERNAME` with your GitHub username:
```python
GITHUB_REPO_URL = "https://github.com/USERNAME/vedic-astronomy-llm.git"
```

### Step 3: Automatic Hardware Detection & Profile Selection
`src/utils/hardware.py` inspects GPU model, VRAM, CUDA capability, RAM, and disk space, and selects:
- **Colab Free T4 (15–16 GB, FP16):** LoRA (`r=16`, `alpha=32`), batch 4 × grad accum 8 (effective 32), `max_seq_length=1024`.
- **Colab Pro L4 (22–24 GB, BF16):** Full Fine-Tuning (or LoRA option), batch 8 × grad accum 4, `max_seq_length=1536`.
- **Colab Pro A100 (40–80 GB, BF16):** Full Fine-Tuning, batch 16 × grad accum 2, `max_seq_length=2048`.

### Step 4: Persistent Google Drive Layout
```
MyDrive/VedicAstronomyLLM/
├── datasets/       # Cached raw downloads (never re-downloaded if present)
├── processed/      # Cleaned & chunked corpora
├── checkpoints/    # Resumable training checkpoints (run_id/)
├── final_models/   # Merged models & LoRA adapters
├── logs/           # Experiment JSON manifests & training logs
└── evaluations/    # Baseline vs. fine-tuned benchmark reports
```

### Step 5: Resuming an Interrupted Colab Run
Colab free tier sessions can disconnect. Re-run Sections 1–4, then Section 9 with `RESUME_FROM_CHECKPOINT = "auto"`: the trainer automatically detects the latest `checkpoint-*` directory on Google Drive and resumes seamlessly.

### Step 6: Preventing Catastrophic Forgetting
A 230M model forgets general instruction-following quickly under aggressive LR or pure narrow-domain data. Keep:
- `general_replay_ratio: 0.15` (mix ~15% general instruction examples)
- Conservative LR (`2e-4` for LoRA, `3e-5` for full FT)
- Compare `eval_loss` AND the held-out `general_retention.jsonl` benchmark score before accepting a checkpoint.
