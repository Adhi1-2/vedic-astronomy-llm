"""Unit tests for Sanskrit Unicode normalization, transliteration, and glossary."""

from src.sanskrit.glossary import lookup_term
from src.sanskrit.transliteration import devanagari_to_iast, iast_to_devanagari
from src.sanskrit.unicode_norm import detect_script_profile, normalize_sanskrit, ocr_noise_score


def test_devanagari_to_iast():
    assert devanagari_to_iast("नक्षत्र") == "nakṣatra"
    assert devanagari_to_iast("तिथि") == "tithi"
    assert devanagari_to_iast("मन्दोच्च") == "mandocca"
    assert devanagari_to_iast("गोलाध्याय") == "golādhyāya"


def test_iast_to_devanagari():
    deva = iast_to_devanagari("tithi")
    assert deva == "तिथि"
    assert iast_to_devanagari("nakṣatra") == "नक्षत्र"


def test_normalize_and_script_detection():
    raw = "  मन्दोच्च  || 2.34 || \x00 "
    clean = normalize_sanskrit(raw)
    assert "\x00" not in clean
    assert "॥" in clean
    assert detect_script_profile("अश्विनी नक्षत्र")["label"] == "sa-Deva"
    assert detect_script_profile("Sūrya Siddhānta defines tithi.")["label"] == "sa-IAST+en"
    assert ocr_noise_score("Clean Sanskrit astronomy sentence with 12 degrees.") < 0.05
    assert ocr_noise_score("a\nb\nc\n~~~###$$$%%%^^^") > 0.2


def test_glossary_lookup_diacritic_tolerant():
    assert lookup_term("nakshatra") is not None
    assert lookup_term("अहर्गण") is not None
    assert lookup_term("jyā") is not None
