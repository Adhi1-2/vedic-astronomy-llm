"""Sanskrit & Devanagari Unicode normalization and OCR corruption scoring."""

from __future__ import annotations

import re
import unicodedata

# Matches Devanagari block + Vedic extensions
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
# Matches common IAST diacritic letters
_IAST_RE = re.compile(r"[āīūṛṝḷḹēōṃḥṅñṭḍṇśṣĀĪŪṚṜḶḸṂḤṄÑṬḌṆŚṢ]")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200e\u200f\ufeff]")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")


def normalize_sanskrit(text: str, form: str = "NFC") -> str:
    """Normalize Devanagari/IAST text safely while preserving dandas, ZWJ/ZWNJ, and diacritics."""
    if not text:
        return ""
    cleaned = _CONTROL_RE.sub("", text)
    cleaned = _ZERO_WIDTH_RE.sub("", cleaned)
    # Normalize danda variants (legacy OCR sometimes emits pipes around Devanagari)
    cleaned = cleaned.replace("||", "॥").replace("\r\n", "\n").replace("\r", "\n")
    cleaned = unicodedata.normalize(form, cleaned)
    # Standardize Devanagari anusvara spacing before danda
    cleaned = re.sub(r"\s+([।॥])", r" \1", cleaned)
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    cleaned = "\n".join(_MULTI_SPACE_RE.sub(" ", line).strip() for line in cleaned.splitlines())
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def detect_script_profile(text: str) -> dict[str, float | str]:
    """Return script proportions and primary language/script label."""
    if not text:
        return {"label": "empty", "devanagari_ratio": 0.0, "iast_ratio": 0.0, "latin_ratio": 0.0}
    chars = [c for c in text if not c.isspace()]
    n = max(len(chars), 1)
    deva = sum(1 for c in chars if _DEVANAGARI_RE.match(c))
    iast = sum(1 for c in chars if _IAST_RE.match(c))
    latin = sum(1 for c in chars if "a" <= c.lower() <= "z")
    deva_r = deva / n
    iast_r = iast / n
    latin_r = latin / n
    if deva_r > 0.35 and latin_r > 0.25:
        label = "sa-Deva+en"
    elif deva_r > 0.35:
        label = "sa-Deva"
    elif iast_r > 0.015:
        label = "sa-IAST+en" if latin_r > 0.5 else "sa-IAST"
    elif latin_r > 0.5:
        label = "en"
    else:
        label = "mixed"
    return {
        "label": label,
        "devanagari_ratio": round(deva_r, 4),
        "iast_ratio": round(iast_r, 4),
        "latin_ratio": round(latin_r, 4),
    }


def ocr_noise_score(text: str) -> float:
    """Heuristic OCR corruption ratio in [0.0, 1.0]. Higher means noisier."""
    if not text or not text.strip():
        return 1.0
    total = len(text)
    suspicious = 0
    for ch in text:
        code = ord(ch)
        if ch in "\n\t .,;:!?()[]{}'\"-–—/\\।॥°′″+×=*%$#&@":
            continue
        if _DEVANAGARI_RE.match(ch) or _IAST_RE.match(ch) or ch.isalnum():
            continue
        if code > 127 and unicodedata.category(ch).startswith(("L", "M", "N")):
            continue
        suspicious += 1
    # Penalize isolated single-character junk lines common in broken scans
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    short_junk = sum(1 for ln in lines if len(ln) <= 2 and not any(c.isdigit() for c in ln))
    line_penalty = (short_junk / len(lines)) * 0.35 if lines else 0.0
    return min(1.0, round((suspicious / total) + line_penalty, 4))
