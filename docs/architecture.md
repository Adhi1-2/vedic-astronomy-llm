# System Architecture

```mermaid
flowchart LR
    U["User Query"] --> R["Hybrid Inference Engine"]
    R --> T["Tool Router / Intent Classifier"]
    T -->|"Calculation request"| A["Deterministic Astronomy Engine"]
    T -->|"Sanskrit / Verse"| S["Sanskrit Normalizer & Transliterator"]
    A --> SID["Siddhanta Module (Surya Siddhanta / Aryabhatiya)"]
    A --> MOD["Modern Analytical Ephemeris (Meeus / Optional SwissEph)"]
    R --> RAG["Citation-Grounded RAG (BM25/TF-IDF)"]
    SID --> CTX["Verified Context + Method Tag"]
    MOD --> CTX
    S --> CTX
    RAG --> CTX
    CTX --> LLM["Fine-Tuned LiquidAI/LFM2.5-230M"]
    LLM --> OUT["Grounded Response + Source Attribution + Assumptions"]
```

## Separation of Concerns

1. **Data Layer (`src/data/`)**: Ingestion, OCR/noise cleanup, Unicode NFC normalization, exact & Jaccard deduplication, verse/chapter chunking, contamination checking, and ChatML formatting.
2. **Sanskrit Layer (`src/sanskrit/`)**: Pure-Python Devanagari ↔ IAST ↔ ITRANS/SLP1 transliteration, danda/avagraha normalization, and structured Vedic astronomy lexicon.
3. **Astronomy Layer (`src/astronomy/`)**:
   - `constants.py`: Exact Siddhāntic Mahāyuga counts & modern IAU/J2000 reference values.
   - `calendar.py`: Julian Day, Kali Yuga Ahargaṇa, Śaka/Vikrama/Gregorian approximation, *Ṛtu*, *Ayana*, *Vāra*.
   - `siddhanta.py`: Mean & *manda*-corrected true longitudes for Sun & Moon, mean planets for *Sūrya Siddhānta* & *Āryabhaṭīya*.
   - `modern_approx.py`: Pure-Python Meeus analytical solar/lunar positions & Lahiri-style ayanāṁśa (plus optional `pyswisseph` / `skyfield` hook).
   - `panchanga.py`: *Tithi*, *Vāra*, *Nakṣatra*, *Yoga*, *Karaṇa*, sunrise/sunset approximation, and side-by-side Siddhānta vs. Modern comparison.
   - `eclipses.py`: Eclipse possibility screening via lunar node (*Rāhu/Ketu*) proximity & syzygy geometry.
   - `tools.py`: JSON-schema-like tool definitions and safe deterministic dispatcher.
4. **Training Layer (`src/training/`)**: Hardware-aware Colab profile selection (`T4`, `L4`, `A100`, `MPS`, `CPU smoke`), dynamic `Lfm2ForCausalLM` module inspection, LoRA/Full FT/CPT trainer with Google Drive checkpoint recovery and run tracking.
5. **Evaluation Layer (`src/evaluation/`)**: Exact match, token F1, numerical tolerance error, citation coverage, hallucination flagging, abstention scoring, and general-retention checks.
6. **Deployment Layer (`deployment/`)**: FastAPI backend (plus stdlib HTTP fallback for zero-extra-dep local demos) + clean single-page web chat and Pañcāṅga calculator UI.
