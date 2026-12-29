"""Curated Sanskrit–IAST–English glossary of Vedic & Siddhāntic astronomical terms."""

from __future__ import annotations

from typing import Any

VEDIC_ASTRONOMY_GLOSSARY: list[dict[str, str]] = [
    {"iast": "jyotiṣa gaṇita", "devanagari": "ज्योतिष गणित", "english": "mathematical astronomy", "definition": "The computational and observational branch of Jyotiṣa dealing with planetary positions, eclipses, calendars, and spherical geometry, distinct from predictive astrology (Phalita).", "source": "Traditional threefold skandha division"},
    {"iast": "siddhānta", "devanagari": "सिद्धान्त", "english": "established astronomical treatise / system", "definition": "Comprehensive mathematical treatise computing mean and true planetary longitudes, eclipses, and spherical astronomy from cosmic epochs (Kalpa/Mahāyuga).", "source": "Pañcasiddhāntikā; Sūrya Siddhānta"},
    {"iast": "nakṣatra", "devanagari": "नक्षत्र", "english": "lunar mansion / asterism", "definition": "One of 27 equal sidereal divisions of the ecliptic, each spanning 13°20' (800 arcminutes), originally linked to bright reference stars (yogatārās) along the Moon's path.", "source": "Vedāṅga Jyotiṣa; Sūrya Siddhānta Ch. VIII"},
    {"iast": "tithi", "devanagari": "तिथि", "english": "lunar day", "definition": "The interval during which the Moon gains 12° of ecliptic longitude east of the Sun (30 tithis per synodic month: 15 Śukla Pakṣa, 15 Kṛṣṇa Pakṣa).", "source": "Vedāṅga Jyotiṣa; Sūrya Siddhānta Ch. I"},
    {"iast": "vāra", "devanagari": "वार", "english": "weekday (solar civil day)", "definition": "Seven-day cycle measured from local sunrise to sunrise, named after the seven classical luminaries/planets (horā lords).", "source": "Sūrya Siddhānta Ch. I, vv. 51–52"},
    {"iast": "yoga", "devanagari": "योग", "english": "lunisolar angular sum", "definition": "One of 27 divisions of 13°20' formed by summing the sidereal longitudes of the Sun and Moon modulo 360°.", "source": "Sūrya Siddhānta Ch. II, v. 65"},
    {"iast": "karaṇa", "devanagari": "करण", "english": "half-tithi", "definition": "A 6° increment of Moon–Sun elongation (two karaṇas per tithi; 60 per synodic month: 4 fixed + 7 movable repeating 8 times).", "source": "Sūrya Siddhānta Ch. II, vv. 67–69"},
    {"iast": "pañcāṅga", "devanagari": "पञ्चाङ्ग", "english": "five-limbed almanac", "definition": "Traditional Indian astronomical calendar combining tithi, vāra, nakṣatra, yoga, and karaṇa.", "source": "Classical Indian calendar tradition"},
    {"iast": "ahargaṇa", "devanagari": "अहर्गण", "english": "heap/count of civil days", "definition": "Cumulative elapsed terrestrial (sāvana) civil days since a chosen astronomical epoch (such as Kali Yuga epoch, Feb 18, 3102 BCE).", "source": "Sūrya Siddhānta Ch. I, vv. 48–51"},
    {"iast": "mahāyuga", "devanagari": "महायुग", "english": "great cosmic cycle (4,320,000 years)", "definition": "Fundamental integer-period cycle in Siddhāntic astronomy containing 4,320,000 solar years (1,577,917,828 civil days in Sūrya Siddhānta; 1,577,917,500 in Āryabhaṭīya).", "source": "Sūrya Siddhānta Ch. I; Āryabhaṭīya Gītikāpāda"},
    {"iast": "adhika māsa", "devanagari": "अधिक मास", "english": "intercalary lunar month", "definition": "Extra lunar month inserted periodically when no solar saṅkrānti (entry into a new 30° rāśi) occurs inside a synodic lunar month, keeping lunar and solar calendars aligned.", "source": "Sūrya Siddhānta Ch. I, v. 36"},
    {"iast": "avama", "devanagari": "अवम", "english": "omitted lunar day (kṣaya tithi)", "definition": "Excess of lunar days (tithis) over civil days (sāvana dina) in a cycle; 25,082,252 per Mahāyuga in Sūrya Siddhānta.", "source": "Sūrya Siddhānta Ch. I, v. 36"},
    {"iast": "ayana", "devanagari": "अयन", "english": "solstitial half-year course", "definition": "Uttarāyaṇa (Sun moving northward, winter to summer solstice) and Dakṣiṇāyana (Sun moving southward, summer to winter solstice).", "source": "Vedāṅga Jyotiṣa; Sūrya Siddhānta"},
    {"iast": "ayanāṁśa", "devanagari": "अयनांश", "english": "precession offset angle", "definition": "Angular difference between the tropical (sāyana) vernal equinox and the fixed sidereal (nirayaṇa) zero point of the zodiac.", "source": "Modern Indian calendar standardization (e.g., Lahiri / Citrapakṣa)"},
    {"iast": "ṛtu", "devanagari": "ऋतु", "english": "season (two-month span)", "definition": "One of six traditional Indian seasons (Vasanta, Grīṣma, Varṣā, Śarad, Hemanta, Śiśira), each spanning 60° of solar motion.", "source": "Vedāṅga Jyotiṣa; Sūrya Siddhānta Ch. XIV"},
    {"iast": "madhyama graha", "devanagari": "मध्यम ग्रह", "english": "mean planet longitude", "definition": "Average uniform angular position of a celestial body calculated from elapsed ahargaṇa and Mahāyuga revolution counts.", "source": "Sūrya Siddhānta Ch. I (Madhyamādhikāra)"},
    {"iast": "sphuṭa graha", "devanagari": "स्पुट ग्रह", "english": "true planet longitude", "definition": "Apparent non-uniform angular position obtained after applying manda (eccentricity) and, for planets, śīghra (synodic/heliocentric) corrections.", "source": "Sūrya Siddhānta Ch. II (Spaṣṭādhikāra)"},
    {"iast": "mandocca", "devanagari": "मन्दोच्च", "english": "apogee / aphelion point", "definition": "Point of slowest angular motion in an orbit, used as the reference origin for the manda epicycle equation of center.", "source": "Sūrya Siddhānta Ch. II"},
    {"iast": "manda paridhi", "devanagari": "मन्द परिधि", "english": "manda epicycle circumference", "definition": "Periphery (in degrees of the concentric) of the first epicycle modeling orbital eccentricity; e.g., Sun 14° (even) / 13°40' (odd), Moon 32° / 31°40'.", "source": "Sūrya Siddhānta Ch. II, vv. 34–35"},
    {"iast": "śīghrocca", "devanagari": "शीघ्रोच्च", "english": "conjunction / fast apsis point", "definition": "Reference point of the second (śīghra) epicycle capturing the relative Sun–Earth–planet geometry (mean Sun for outer planets; mean heliocentric planet for Mercury and Venus).", "source": "Sūrya Siddhānta Ch. I–II; Āryabhaṭīya"},
    {"iast": "jyā", "devanagari": "ज्या", "english": "half-chord (Indian sine)", "definition": "R·sin(θ), tabulated in classical texts at 3°45' (225') intervals; Āryabhaṭa and Sūrya Siddhānta both use radius R = 3438'.", "source": "Āryabhaṭīya Gītikāpāda v. 12; Sūrya Siddhānta Ch. II, vv. 15–22"},
    {"iast": "koṭijyā", "devanagari": "कोटीज्या", "english": "Indian cosine", "definition": "R·cos(θ), the half-chord of the complementary arc (90° − θ).", "source": "Sūrya Siddhānta Ch. II"},
    {"iast": "rāhu / ketu", "devanagari": "राहु / केतु", "english": "lunar ascending / descending nodes", "definition": "Points where the Moon's orbital plane intersects the ecliptic; they regress westward (~18.6-year cycle) and govern eclipse timing.", "source": "Sūrya Siddhānta Ch. I, IV–V"},
    {"iast": "grahaṇa", "devanagari": "ग्रहण", "english": "eclipse", "definition": "Solar (sūrya grahaṇa) or lunar (candra grahaṇa) occultation/shadow event occurring near syzygy when the Moon is close to Rāhu or Ketu.", "source": "Sūrya Siddhānta Ch. IV–V; Brāhmasphuṭasiddhānta"},
    {"iast": "golādhyāya", "devanagari": "गोलाध्याय", "english": "chapter on spherical astronomy", "definition": "Section of a Siddhānta treating the celestial sphere, horizon, equatorial/ecliptic coordinates, armillary spheres, and diurnal motion.", "source": "Siddhānta Śiromaṇi; Āryabhaṭīya Golapāda"},
    {"iast": "sāvana dina", "devanagari": "सावन दिन", "english": "terrestrial civil day", "definition": "Interval between consecutive local sunrises (mean solar day in Siddhāntic integer cycles).", "source": "Sūrya Siddhānta Ch. I, v. 36"},
    {"iast": "nakṣatra dina", "devanagari": "नक्षत्र दिन", "english": "sidereal day", "definition": "One complete 360° rotation of Earth relative to the fixed stars; exceeds civil days by the number of solar years in a Mahāyuga.", "source": "Āryabhaṭīya; Sūrya Siddhānta Ch. I"},
    {"iast": "nirayaṇa / sāyana", "devanagari": "निरयण / सायन", "english": "sidereal vs. tropical longitude", "definition": "Nirayaṇa measures longitudes from a fixed stellar reference point; sāyana measures from the moving vernal equinox. Their difference is ayanāṁśa.", "source": "Classical & modern Indian astronomy"},
]


def lookup_term(query: str) -> dict[str, Any] | None:
    """Case- and diacritic-tolerant glossary lookup."""
    q = query.strip().lower()
    if not q:
        return None
    for entry in VEDIC_ASTRONOMY_GLOSSARY:
        if q in entry["iast"].lower() or q == entry["devanagari"] or q in entry["english"].lower():
            return entry
    # ASCII fold fallback
    import unicodedata

    def _fold(s: str) -> str:
        base = "".join(c for c in unicodedata.normalize("NFKD", s.lower()) if not unicodedata.combining(c))
        return base.replace("sh", "s").replace("ch", "c")

    qf = _fold(q)
    for entry in VEDIC_ASTRONOMY_GLOSSARY:
        if qf in _fold(entry["iast"]) or qf in _fold(entry["english"]):
            return entry
    return None
