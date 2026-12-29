"""Pure-Python Devanagari <-> IAST transliteration for astronomical Sanskrit terms."""

from __future__ import annotations

import unicodedata

VIRAMA = "\u094d"

DEVA_VOWELS = {
    "अ": "a", "आ": "ā", "इ": "i", "ई": "ī", "उ": "u", "ऊ": "ū",
    "ऋ": "ṛ", "ॠ": "ṝ", "ऌ": "ḷ", "ॡ": "ḹ",
    "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au",
}

DEVA_MATRAS = {
    "ा": "ā", "ि": "i", "ी": "ī", "ु": "u", "ू": "ū",
    "ृ": "ṛ", "ॄ": "ṝ", "ॢ": "ḷ", "ॣ": "ḹ",
    "े": "e", "ै": "ai", "ो": "o", "ौ": "au",
}

DEVA_CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ṅ",
    "च": "c", "छ": "ch", "ज": "j", "झ": "jh", "ञ": "ñ",
    "ट": "ṭ", "ठ": "ṭh", "ड": "ḍ", "ढ": "ḍh", "ण": "ṇ",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "ळ": "ḻ", "व": "v",
    "श": "ś", "ष": "ṣ", "स": "s", "ह": "h",
}

DEVA_SIGNS = {
    "ं": "ṁ", "ँ": "m̐", "ः": "ḥ", "ऽ": "'",
    "।": ".", "॥": "..",
    "०": "0", "१": "1", "२": "2", "३": "3", "४": "4",
    "५": "5", "६": "6", "७": "7", "८": "8", "९": "9",
}

IAST_TO_DEVA_CONSONANTS = {v: k for k, v in DEVA_CONSONANTS.items()}
IAST_TO_DEVA_VOWELS = {v: k for k, v in DEVA_VOWELS.items()}
IAST_TO_DEVA_MATRAS = {v: k for k, v in DEVA_MATRAS.items()}
# Common alternate anusvara spellings
_IAST_ALT = {"ṃ": "ं", "ṁ": "ं", "ḥ": "ः", "’": "ऽ", "'": "ऽ"}

_CONS_KEYS = sorted(IAST_TO_DEVA_CONSONANTS.keys(), key=len, reverse=True)
_VOW_KEYS = sorted(list(IAST_TO_DEVA_VOWELS.keys()), key=len, reverse=True)


def devanagari_to_iast(text: str) -> str:
    """Convert Devanagari Unicode string to scholarly IAST transliteration."""
    text = unicodedata.normalize("NFC", text)
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in DEVA_CONSONANTS:
            out.append(DEVA_CONSONANTS[ch])
            nxt = text[i + 1] if i + 1 < n else ""
            if nxt == VIRAMA:
                i += 2
                continue
            if nxt in DEVA_MATRAS:
                out.append(DEVA_MATRAS[nxt])
                i += 2
                continue
            out.append("a")
            i += 1
        elif ch in DEVA_VOWELS:
            out.append(DEVA_VOWELS[ch])
            i += 1
        elif ch in DEVA_SIGNS:
            out.append(DEVA_SIGNS[ch])
            i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def iast_to_devanagari(text: str) -> str:
    """Convert IAST transliteration string to Devanagari Unicode."""
    s = unicodedata.normalize("NFC", text).lower()
    out: list[str] = []
    i = 0
    n = len(s)
    while i < n:
        if s[i : i + 2] == "..":
            out.append("॥")
            i += 2
            continue
        matched_cons = None
        for ck in _CONS_KEYS:
            if s.startswith(ck, i):
                matched_cons = ck
                break
        if matched_cons is not None:
            out.append(IAST_TO_DEVA_CONSONANTS[matched_cons])
            i += len(matched_cons)
            matched_vow = None
            for vk in _VOW_KEYS:
                if s.startswith(vk, i):
                    matched_vow = vk
                    break
            if matched_vow == "a":
                i += 1  # inherent vowel
            elif matched_vow is not None:
                out.append(IAST_TO_DEVA_MATRAS[matched_vow])
                i += len(matched_vow)
            else:
                # Word-final or consonant cluster -> virama
                if i < n and s[i] not in " \t\n.,;:!?-()[]/।॥":
                    out.append(VIRAMA)
                else:
                    # Keep inherent 'a' only if written; in IAST consonant without 'a' takes virama
                    out.append(VIRAMA)
            continue

        matched_vow = None
        for vk in _VOW_KEYS:
            if s.startswith(vk, i):
                matched_vow = vk
                break
        if matched_vow is not None:
            out.append(IAST_TO_DEVA_VOWELS[matched_vow])
            i += len(matched_vow)
        elif s[i] in _IAST_ALT:
            out.append(_IAST_ALT[s[i]])
            i += 1
        else:
            out.append(s[i])
            i += 1
    return unicodedata.normalize("NFC", "".join(out))
