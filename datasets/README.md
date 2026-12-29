# Datasets Directory

This directory stores the versioned **Dataset Catalog** (`dataset_catalog.yaml`), documenting every external and internal source evaluated for the Vedic Astronomy (Jyotiṣa Gaṇita) LFM2.5-230M project.

## Policy

1. **No blind merging:** External Hugging Face and Archive.org corpora are inspected, filtered (separating **Jyotiṣa Gaṇita / astronomy** from **Phalita Jyotiṣa / predictive astrology**), cleaned, deduplicated, and tagged with provenance before entering training.
2. **License gate:** `scripts/download_datasets.py` only auto-downloads entries with `status: approved` and a verified public-domain or permissive license. Entries marked `review_required` or `reference_only` require manual verification in Google Colab.
3. **No raw dumps in Git:** Large downloaded archives, PDFs, and processed parquet files live under Google Drive (`MyDrive/VedicAstronomyLLM/datasets/`) or ignored `data/raw/` and `data/processed/`.
