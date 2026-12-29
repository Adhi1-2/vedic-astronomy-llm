# Dataset & Model Licensing Compliance

1. **Base Model (`LiquidAI/LFM2.5-230M`)**:
   - License: **LFM Open License v1.0**
   - Commercial revenue cap: Free for entities/groups under **$10M USD** annual revenue. Research, education, and qualified non-profits are exempt.
   - Fine-tuned derivatives: Owned by you (no copyleft), but commercial deployment of derivatives remains subject to the $10M revenue threshold.
2. **Code in this Repository**: MIT License.
3. **Seed Datasets (`data/training/*.jsonl`, `data/evaluation/*.jsonl`)**: MIT License; synthesized from public-domain historical constants and deterministic Python calculations.
4. **External Texts**:
   - Only **public-domain** (pre-1929 US PD like Burgess 1860, Thibaut & Dvivedi 1889, Bapu Deva Sastri & Wilkinson 1861) and explicitly permissive open datasets (`Apache-2.0`, `MIT`, `CC0`, `CC-BY`) are eligible for automated inclusion.
   - Resources with missing licenses (e.g., `tirthdos/jyotisha-reference-dataset`) or modern publisher copyright (e.g., INSA 1985 *Vedāṅga Jyotiṣa*) are excluded from automated downloads.
   - GRETIL scholarly e-texts require checking each individual TEI XML header before any redistribution or commercial training.
5. **Ephemeris Dependency Caution**:
   - `pyswisseph` wraps Swiss Ephemeris (AGPLv3 / dual commercial license). It is **optional and commented out** in `requirements.txt`. The default `modern_approx.py` backend uses pure-Python analytical formulas.
