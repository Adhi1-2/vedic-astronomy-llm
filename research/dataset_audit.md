# Dataset Audit & Licensing Log

Every candidate source is audited on: content relevance (Jyotiṣa Gaṇita vs. Phalita), licensing, commercial-use safety, data quality, and format.

| Source ID | Type | Format | License | Commercial Use | Data Quality | Auto-Download | Audit Action |
|---|---|---|---|---|---|---|---|
| `surya_siddhanta_burgess_1860` | Primary translation | `djvu.txt` / PDF | Public Domain (1860) | Allowed | Medium (OCR) | Yes | Clean OCR, split by chapter/verse, keep citations |
| `panchasiddhantika_thibaut_1889` | Primary translation | PDF / TXT | Public Domain (1889) | Allowed | Medium (OCR) | Yes (via IA metadata lookup) | Clean OCR, preserve 5 siddhānta labels |
| `siddhanta_shiromani_sastri_1861` | Primary translation | DjVu / Wikisource | Public Domain (1861) | Allowed | Medium-High | Yes (Wikisource API/export) | Separate Sūrya Siddhānta & Golādhyāya sections |
| `local_verified_seed_suite` | Curated + computed | JSONL | MIT (in-repo) | Allowed | High (Python-verified) | Built locally | Baseline 6-domain SFT + held-out benchmark |
| `aryabhatiya_clark_1930` | Primary translation | PDF / TXT | US PD (1930); check non-US | Review | Medium (OCR) | No (`review_required`) | Verify jurisdiction before commercial use |
| `surya_siddhanta_gangooly_1935` | Reprint w/ notes | PDF | Mixed (1935 notes) | Review | Medium | No (`review_required`) | Prefer 1860 Burgess edition |
| `gretil_suryasiddhanta_yano` | Scholarly e-text | TEI XML / TXT | GRETIL academic terms | Verify TEI header | High | No (`review_required`) | Check redistribution terms per file |
| `gretil_aryabhatiya_hayashi` | Scholarly e-text | TEI XML / TXT | GRETIL academic terms | Verify TEI header | High | No (`review_required`) | Check redistribution terms per file |
| `vedanga_jyotisha_sastry` | Critical ed. (1985) | PDF | INSA Copyright | No | High | No (`reference_only`) | Do not scrape or include verbatim |
| `brahmasphutasiddhanta_dli` | Sanskrit scan | PDF | Verify 1902 print | Review | Low-Medium (Devanagari OCR) | No (`review_required`) | Requires Tesseract Devanagari OCR + QA |
| `hf_kalpesh77_marathi_jyotish_astronomy` | HF Dataset | Parquet/JSONL | MIT / Apache-2.0 (verify) | Verify card | Unverified | No (`review_required`) | Inspect rows in Colab; filter strictly to astronomy |
| `hf_amaresh_jyotish_llm_sft` | HF Dataset | Parquet/JSONL | Apache-2.0 | Allowed | Unverified | No (`review_required`) | Filter out Phalita predictions aggressively |
| `hf_tirthdos_jyotisha_reference` | HF Dataset | Parquet/JSONL | Missing | **Prohibited** | Unverified | No (`review_required`) | Exclude until license declared |

## Key Risk & Mitigation Findings

1. **OCR Noise in 19th-century scans**: Historical scans frequently confuse `0/O`, `1/l/I`, diacritics (`ā, ī, ū, ṛ, ṣ, ś, ṇ, ṭ, ḍ`), and Sanskrit numerals. Mitigation: `src/data/cleaners.py` computes an OCR corruption ratio, normalizes Unicode NFC, and filters heavily corrupted chunks.
2. **Astrology Contamination**: Many public "Jyotish" Hugging Face datasets contain predominantly predictive horoscopes (*Phalita*). Mitigation: Keyword/domain classifier separates astronomy (*gaṇita, tithi, nakṣatra, eclipse, epicycle, revolution, ayana, longitude, parallax, chord, sine*) from astrology predictions (*marriage, career, remedy, dosha, dasha prediction, lucky gem*).
3. **Train-Test Contamination**: Repeated verses or paraphrased definitions across train and test inflate scores. Mitigation: `src/data/splitter.py` performs deterministic n-gram (8-gram Jaccard) contamination auditing between train and test splits.
4. **Swiss Ephemeris Licensing**: If you later enable `pyswisseph` (`swisseph`), note that Swiss Ephemeris is dual-licensed (AGPLv3 or paid commercial license from Astrodienst). Our built-in `src/astronomy/modern_approx.py` uses pure-Python Meeus/VSOP87 analytical formulas with zero AGPL dependency.
