"""Verified constants for classical Siddhāntic models and modern astronomy references."""

from __future__ import annotations

# --- Sūrya Siddhānta (Burgess 1860, Chapter I & II) ---
SURYA_SIDDHANTA = {
    "name": "Sūrya Siddhānta (extant recension, tr. Burgess 1860)",
    "source": "Sūrya Siddhānta, Ch. I (Madhyamādhikāra) & Ch. II (Spaṣṭādhikāra)",
    "mahayuga_years": 4_320_000,
    "civil_days": 1_577_917_828,
    "sidereal_days": 1_582_237_828,
    "kali_yuga_epoch_jd": 588_465.5,  # Feb 18, 3102 BCE (Julian proleptic), 00:00 Ujjain approx
    "revolutions": {
        "sun": 4_320_000,
        "moon": 57_753_336,
        "mars": 2_296_832,
        "mercury_sighra": 17_937_060,
        "jupiter": 364_220,
        "venus_sighra": 7_022_376,
        "saturn": 146_568,
        "moon_apogee": 488_203,
        "moon_node_retro": 232_238,  # Retrograde (westward)
    },
    # Manda epicycle peripheries (degrees): (even_quadrant, odd_quadrant) — Ch. II, vv. 34-37
    "manda_epicycles": {
        "sun": (14.0, 14.0 - 20.0 / 60.0),       # 14° even, 13°40' odd
        "moon": (32.0, 32.0 - 20.0 / 60.0),      # 32° even, 31°40' odd
        "mars": (75.0, 72.0),
        "mercury": (30.0, 28.0),
        "jupiter": (33.0, 32.0),
        "venus": (12.0, 11.0),
        "saturn": (49.0, 48.0),
    },
    # Śīghra epicycle peripheries (degrees): (even_quadrant, odd_quadrant) — Ch. II, vv. 38–41
    "sighra_epicycles": {
        "mars": (235.0, 232.0),
        "mercury": (133.0, 132.0),
        "jupiter": (70.0, 72.0),
        "venus": (262.0, 260.0),
        "saturn": (39.0, 40.0),
    },
    # Approximate mandocca (apogee) longitudes (Ch. I, vv. 41–42; Burgess 1860 table)
    "epoch_mandocca_deg": {
        "sun": 77.2833,        # ~77°17' (slow drift: 387 rev / Kalpa)
        "moon": 90.0,          # Exact starting assumption at Kali Yuga epoch
        "rahu": 180.0,         # Ascending node at 180° at Kali Yuga epoch
        "mars": 130.0,         # ~130°00'
        "mercury": 220.4333,   # ~220°26'
        "jupiter": 171.2667,   # ~171°16'
        "venus": 79.8167,      # ~79°49'
        "saturn": 236.6167,    # ~236°37'
    },
    # Maximum lunar orbital latitude (vikṣepa) — Ch. I, v. 68 / Ch. IV
    "moon_max_latitude_deg": 4.5,  # 270' = 4°30'
    # Slow apogee revolutions per Kalpa (1000 Mahāyugas) for Sun
    "apogee_rev_per_kalpa": {
        "sun": 387,
    },
}

# --- Āryabhaṭīya (Gītikāpāda, 499 CE) ---
ARYABHATIYA = {
    "name": "Āryabhaṭīya (Āryabhaṭa I, 499 CE)",
    "source": "Āryabhaṭīya, Gītikāpāda",
    "mahayuga_years": 4_320_000,
    "civil_days": 1_577_917_500,
    "sidereal_days": 1_582_237_500,
    "kali_yuga_epoch_jd": 588_465.5,
    "revolutions": {
        "sun": 4_320_000,
        "moon": 57_753_336,
        "mars": 2_296_824,
        "mercury_sighra": 17_937_020,
        "jupiter": 364_224,
        "venus_sighra": 7_022_388,
        "saturn": 146_564,
        "moon_apogee": 488_219,
        "moon_node_retro": 232_226,
    },
    "manda_epicycles": {
        "sun": (13.5, 13.5),   # 13.5° (3°/80° × 360°)
        "moon": (31.5, 31.5),  # 31.5° (7°/80° × 360°)
    },
    "epoch_mandocca_deg": {
        "sun": 78.0,
        "moon": 90.0,
        "rahu": 180.0,
    },
}

# --- Modern IAU / Astronomical Reference Constants (for comparison ONLY) ---
MODERN_REFERENCE = {
    "name": "Modern IAU / J2000.0 Reference",
    "j2000_jd": 2_451_545.0,
    "sidereal_year_days": 365.256363004,
    "tropical_year_days": 365.242190402,
    "sidereal_month_days": 27.321661547,
    "synodic_month_days": 29.530588853,
    "draconic_month_days": 27.212220817,
    "anomalistic_month_days": 27.554549878,
    "precession_arcsec_per_year": 50.290966,
    "lahiri_ayanamsha_j2000_deg": 23.853056,  # ~23°51'11" at J2000.0 (approx Chitra Paksha)
    "moon_inclination_deg": 5.145,            # ~5°09' modern lunar orbital inclination to ecliptic
}

# --- Vedāṅga Jyotiṣa (Lagadha) 5-year yuga ---
VEDANGA_JYOTISHA = {
    "name": "Vedāṅga Jyotiṣa (Lagadha, Ṛk & Yajus recensions)",
    "yuga_solar_years": 5,
    "yuga_civil_days": 1830,
    "yuga_synodic_months": 62,
    "yuga_sidereal_lunar_months": 67,
    "yuga_tithis": 1860,
    "yuga_intercalary_months": 2,
    "year_length_days": 366.0,
}

# --- Pañcāṅga Name Tables (IAST, Devanagari, English gloss) ---
NAKSHATRAS = [
    ("Aśvinī", "अश्विनी", "Horse-headed physicians / β Arietis"),
    ("Bharaṇī", "भरणी", "Bearer / 41 Arietis"),
    ("Kṛttikā", "कृत्तिका", "Cutters / Pleiades (η Tauri)"),
    ("Rohiṇī", "रोहिणी", "Reddish one / Aldebaran (α Tauri)"),
    ("Mṛgaśirṣa", "मृगशीर्ष", "Deer's head / λ Orionis"),
    ("Ārdrā", "आर्द्रा", "Moist one / Betelgeuse (α Orionis)"),
    ("Punarvasu", "पुनर्वसु", "Return of light / Pollux (β Geminorum)"),
    ("Puṣya", "पुष्य", "Nourisher / δ Cancri"),
    ("Āśleṣā", "आश्लेषा", "Embracer / ε Hydrae"),
    ("Maghā", "मघा", "Mighty / Regulus (α Leonis)"),
    ("Pūrva Phalgunī", "पूर्वफल्गुनी", "Former reddish / δ Leonis"),
    ("Uttara Phalgunī", "उत्तरफल्गुनी", "Latter reddish / Denebola (β Leonis)"),
    ("Hasta", "हस्त", "Hand / δ Corvi"),
    ("Citrā", "चित्रा", "Bright one / Spica (α Virginis)"),
    ("Svātī", "स्वाती", "Independent / Arcturus (α Bootis)"),
    ("Viśākhā", "विशाखा", "Forked / α Librae"),
    ("Anurādhā", "अनुराधा", "Following Rādhā / δ Scorpii"),
    ("Jyeṣṭhā", "ज्येष्ठा", "Eldest / Antares (α Scorpii)"),
    ("Mūla", "मूल", "Root / λ Scorpii"),
    ("Pūrva Āṣāḍhā", "पूर्वाषाढा", "Former invincible / δ Sagittarii"),
    ("Uttara Āṣāḍhā", "उत्तराषाढा", "Latter invincible / σ Sagittarii"),
    ("Śravaṇa", "श्रवण", "Hearing / Altair (α Aquilae)"),
    ("Dhaniṣṭhā", "धनिष्ठा", "Wealthiest / β Delphini"),
    ("Śatabhiṣaj", "शतभिषज्", "Hundred healers / λ Aquarii"),
    ("Pūrva Bhādrapadā", "पूर्वभाद्रपदा", "Former auspicious feet / α Pegasi"),
    ("Uttara Bhādrapadā", "उत्तरभाद्रपदा", "Latter auspicious feet / γ Pegasi"),
    ("Revatī", "रेवती", "Prosperous / ζ Piscium"),
]

TITHI_NAMES = [
    "Pratipadā", "Dvitīyā", "Tṛtīyā", "Caturthī", "Pañcamī",
    "Ṣaṣṭhī", "Saptamī", "Aṣṭamī", "Navamī", "Daśamī",
    "Ekādaśī", "Dvādaśī", "Trayodaśī", "Caturdaśī", "Pūrṇimā",
]

KRISHNA_LAST_TITHI = "Amāvāsyā"

YOGAS = [
    "Viṣkambha", "Prīti", "Āyuṣmān", "Saubhāgya", "Śobhana",
    "Atigaṇḍa", "Sukarmā", "Dhṛti", "Śūla", "Gaṇḍa",
    "Vṛddhi", "Dhruva", "Vyāghāta", "Harṣaṇa", "Vajra",
    "Siddhi", "Vyatīpāta", "Varīyān", "Parigha", "Śiva",
    "Siddha", "Sādhya", "Śubha", "Śukla", "Brahma",
    "Indra", "Vaidhṛti",
]

MOVABLE_KARANAS = ["Bava", "Bālava", "Kaulava", "Taitila", "Garaja", "Vaṇija", "Viṣṭi"]
FIXED_KARANAS = {0: "Kimstughna", 57: "Śakuni", 58: "Catuṣpāda", 59: "Nāga"}

RASHIS = [
    ("Meṣa", "मेष", "Aries"),
    ("Vṛṣabha", "वृषभ", "Taurus"),
    ("Mithuna", "मिथुन", "Gemini"),
    ("Karkaṭa", "कर्कट", "Cancer"),
    ("Siṁha", "सिंह", "Leo"),
    ("Kanyā", "कन्या", "Virgo"),
    ("Tulā", "तुला", "Libra"),
    ("Vṛścika", "वृश्चिक", "Scorpio"),
    ("Dhanus", "धनुस्", "Sagittarius"),
    ("Makara", "मकर", "Capricorn"),
    ("Kumbha", "कुम्भ", "Aquarius"),
    ("Mīna", "मीन", "Pisces"),
]

VARAS = [
    ("Ravivāra", "रविवार", "Sunday"),
    ("Somavāra", "सोमवार", "Monday"),
    ("Maṅgalavāra", "मङ्गलवार", "Tuesday"),
    ("Budhavāra", "बुधवार", "Wednesday"),
    ("Guruvāra", "गुरुवार", "Thursday"),
    ("Śukravāra", "शुक्रवार", "Friday"),
    ("Śanivāra", "शनिवार", "Saturday"),
]

RITUS = [
    ("Vasanta", "वसन्त", "Spring", 330.0, 30.0),
    ("Grīṣma", "ग्रीष्म", "Summer", 30.0, 90.0),
    ("Varṣā", "वर्षा", "Monsoon", 90.0, 150.0),
    ("Śarad", "शरद्", "Autumn", 150.0, 210.0),
    ("Hemanta", "हेमन्त", "Pre-winter", 210.0, 270.0),
    ("Śiśira", "शिशिर", "Winter", 270.0, 330.0),
]
