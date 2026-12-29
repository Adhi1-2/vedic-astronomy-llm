"""Cleaning, OCR noise filtering, astrology/astronomy domain separation, and deduplication."""

from __future__ import annotations

import hashlib
import re
from typing import Iterable

from src.sanskrit.unicode_norm import detect_script_profile, normalize_sanskrit, ocr_noise_score

ASTRONOMY_KEYWORDS = (
    "nakshatra", "nakṣatra", "tithi", "karana", "karaṇa", "panchanga", "pañcāṅga",
    "siddhanta", "siddhānta", "aryabhata", "āryabhaṭa", "surya", "sūrya", "brahmagupta",
    "bhaskara", "bhāskara", "varahamihira", "vedanga", "vedāṅga", "jyotisha", "jyotiṣa",
    "eclipse", "grahaṇa", "epicycle", "mandocca", "manda", "sighra", "śīghra", "apogee",
    "perigee", "longitude", "latitude", "equinox", "solstice", "ayana", "ayanamsha",
    "ayanāṁśa", "precession", "mahayuga", "mahāyuga", "kalpa", "ahargana", "ahargaṇa",
    "sidereal", "synodic", "tropical", "zodiac", "ecliptic", "rashi", "rāśi", "sine",
    "jyā", "chord", "parallax", "declination", "azimuth", "meridian", "ujjain", "yuga",
    "adhika", "intercalary", "ritu", "ṛtu", "savana", "sāvana", "moon", "sun", "planet",
    "mars", "mercury", "jupiter", "venus", "saturn", "rahu", "rāhu", "ketu", "node",
    "orbit", "revolution", "degree", "arcminute", "ganita", "gaṇita", "gola", "golādhyāya",
)

PREDICTIVE_ASTROLOGY_MARKERS = (
    "marriage timing", "love life", "lottery", "stock market", "gemstone remedy",
    "lucky color", "lucky number", "manglik dosha", "kaal sarp", "evil eye",
    "black magic", "vashikaran", "career prediction", "wealth prediction", "divorce",
    "past life karma", "remedy for planet", "mantra for wealth", "wear ruby",
    "wear emerald", "wear pearl", "horoscope matching",
)


def classify_domain_relevance(text: str) -> dict[str, object]:
    """Separate mathematical astronomy (Jyotiṣa Gaṇita) from predictive astrology (Phalita)."""
    low = text.lower()
    astro_hits = sum(1 for kw in ASTRONOMY_KEYWORDS if kw in low)
    phalita_hits = sum(1 for kw in PREDICTIVE_ASTROLOGY_MARKERS if kw in low)
    if phalita_hits >= 2 and phalita_hits >= astro_hits:
        label = "predictive_astrology"
    elif astro_hits >= 2:
        label = "astronomy"
    elif astro_hits == 1:
        label = "borderline"
    else:
        label = "unrelated"
    return {
        "label": label,
        "astronomy_hits": astro_hits,
        "predictive_hits": phalita_hits,
    }


def _shingles(text: str, k: int = 5) -> set[str]:
    tokens = re.findall(r"\w+", text.lower())
    if len(tokens) < k:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}


def jaccard_similarity(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def clean_record_text(
    text: str,
    min_chars: int = 40,
    max_chars: int = 16000,
    max_ocr_noise: float = 0.25,
) -> tuple[str | None, str | None]:
    """Normalize and filter corrupted/too-short/too-long text.

    Returns (cleaned_text, rejection_reason).
    """
    norm = normalize_sanskrit(text)
    if len(norm) < min_chars:
        return None, "too_short"
    if len(norm) > max_chars:
        norm = norm[:max_chars]
    noise = ocr_noise_score(norm)
    if noise > max_ocr_noise:
        return None, f"ocr_noise_{noise:.2f}"
    return norm, None


def deduplicate_texts(records: Iterable[dict], text_key: str = "text", jaccard_threshold: float = 0.85) -> list[dict]:
    """Remove exact duplicates (SHA-256) and near-duplicates (5-gram Jaccard)."""
    seen_hashes: set[str] = set()
    kept_shingles: list[set[str]] = []
    kept: list[dict] = []

    for rec in records:
        txt = str(rec.get(text_key, "")).strip()
        if not txt:
            continue
        norm_key = re.sub(r"\s+", " ", txt.lower())
        h = hashlib.sha256(norm_key.encode("utf-8")).hexdigest()
        if h in seen_hashes:
            continue
        sh = _shingles(norm_key, k=5)
        is_dup = False
        if len(sh) >= 4:
            for prev in kept_shingles:
                # Fast length-bound prune
                if len(sh) > 0 and len(prev) > 0:
                    ratio = min(len(sh), len(prev)) / max(len(sh), len(prev))
                    if ratio < jaccard_threshold:
                        continue
                if jaccard_similarity(sh, prev) >= jaccard_threshold:
                    is_dup = True
                    break
        if is_dup:
            continue
        seen_hashes.add(h)
        kept_shingles.append(sh)
        out = dict(rec)
        out["script_profile"] = detect_script_profile(txt)["label"]
        out["ocr_noise"] = ocr_noise_score(txt)
        kept.append(out)
    return kept
