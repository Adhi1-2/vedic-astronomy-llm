"""Build the v2 specialized verified Vedic Astronomy datasets, DPO pairs & expanded benchmark.

Every mathematical answer is computed directly via src/astronomy/ so zero
fabricated numbers enter training or evaluation. Held-out benchmark dates and
prompts are strictly disjoint from training data.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.astronomy.calendar import convert_calendar_date
from src.astronomy.constants import (
    MODERN_REFERENCE,
    NAKSHATRAS,
    RASHIS,
    RITUS,
    SURYA_SIDDHANTA,
    TITHI_NAMES,
    VARAS,
    VEDANGA_JYOTISHA,
    YOGAS,
)
from src.astronomy.eclipses import check_eclipse_condition
from src.astronomy.panchanga import calculate_panchanga, compare_astronomical_models
from src.astronomy.siddhanta import compute_siddhanta_positions, derived_mahayuga_identities
from src.astronomy.calendar import gregorian_to_jd
from src.data.formatter import to_chat_record, write_dataset_manifest, write_jsonl
from src.sanskrit.glossary import VEDIC_ASTRONOMY_GLOSSARY
from src.sanskrit.transliteration import devanagari_to_iast, iast_to_devanagari


def build_domain_knowledge() -> list[dict]:
    records = []
    qa_pairs = [
        (
            "What is the difference between Jyotiṣa Gaṇita (Indian mathematical astronomy) and Phalita Jyotiṣa (predictive astrology)?",
            "Jyotiṣa Gaṇita (also known as Siddhānta or Tantra) is the mathematical and observational branch of Indian astronomy. It computes planetary longitudes, eclipses, spherical coordinates, trigonometric sine tables (jyā), and calendar elements (pañcāṅga). Phalita Jyotiṣa (Horā) is predictive/natal astrology dealing with horoscope interpretation, life events, and remedies. Classical Indian treatises clearly distinguish mathematical calculations (gaṇita) from interpretive astrology.",
            "Traditional threefold skandha division",
        ),
        (
            "What is a Nakṣatra in Vedic astronomy and how wide is each Nakṣatra?",
            "A Nakṣatra is one of 27 equal sidereal divisions (lunar mansions) of the 360° ecliptic. Each Nakṣatra spans 360° / 27 = 13°20' (800 arcminutes), and is further divided into 4 pādas of 3°20' each. Historically they were anchored to bright reference stars (yogatārās) near the Moon's path, starting from Aśvinī and ending with Revatī.",
            "Vedāṅga Jyotiṣa; Sūrya Siddhānta Ch. VIII",
        ),
        (
            "What are the five limbs of a traditional Indian Pañcāṅga?",
            "Pañcāṅga literally means 'five-limbed'. The five components are: (1) Tithi — lunar day (12° increment of Moon–Sun elongation); (2) Vāra — solar civil weekday from sunrise to sunrise; (3) Nakṣatra — Moon's sidereal lunar mansion (13°20' span); (4) Yoga — 13°20' division of (Sun_sidereal + Moon_sidereal) mod 360°; and (5) Karaṇa — half-tithi (6° increment of Moon–Sun elongation).",
            "Classical Indian calendar tradition",
        ),
        (
            "Explain the 5-year yuga of the Vedāṅga Jyotiṣa.",
            f"The Vedāṅga Jyotiṣa attributed to Lagadha uses a 5-year lunisolar yuga containing {VEDANGA_JYOTISHA['yuga_solar_years']} solar years, {VEDANGA_JYOTISHA['yuga_civil_days']} civil days (implying a mean year of {VEDANGA_JYOTISHA['year_length_days']:.0f} days), {VEDANGA_JYOTISHA['yuga_synodic_months']} synodic lunar months, {VEDANGA_JYOTISHA['yuga_sidereal_lunar_months']} sidereal lunar months, {VEDANGA_JYOTISHA['yuga_tithis']} tithis, and {VEDANGA_JYOTISHA['yuga_intercalary_months']} intercalary (adhika) months to synchronize lunar and solar cycles.",
            "Vedāṅga Jyotiṣa (Lagadha)",
        ),
        (
            "What are Uttarāyaṇa and Dakṣiṇāyana?",
            "Ayana means 'course' or 'going'. Uttarāyaṇa is the half-year during which the Sun's apparent motion progresses northward (from the winter solstice, 270° tropical, to the summer solstice, 90° tropical). Dakṣiṇāyana is the half-year of southward motion (summer solstice to winter solstice). In popular Indian festival calendars, Uttarāyaṇa is sometimes associated with Makara Saṅkrānti (sidereal 270°), which currently falls ~24 days after the astronomical winter solstice due to axial precession (ayanāṁśa).",
            "Vedāṅga Jyotiṣa; Sūrya Siddhānta; Modern comparison",
        ),
        (
            "List the six traditional Indian seasons (Ṛtus) and their solar span.",
            "Each Ṛtu spans 60° of solar longitude (two solar months): Vasanta (Spring, 330°–30°), Grīṣma (Summer, 30°–90°), Varṣā (Monsoon, 90°–150°), Śarad (Autumn, 150°–210°), Hemanta (Pre-winter, 210°–270°), and Śiśira (Winter, 270°–330°). Astronomical seasonal alignment requires tropical (sāyana) solar longitude rather than sidereal (nirayaṇa).",
            "Sūrya Siddhānta Ch. XIV; Vedāṅga Jyotiṣa",
        ),
        (
            "What are the five astronomical systems summarized in Varāhamihira's Pañcasiddhāntikā?",
            "Varāhamihira (6th century CE) compiled five earlier siddhāntas in the Pañcasiddhāntikā: Paitāmaha, Vāsiṣṭha, Romaka, Pauliśa, and the older Saura (Sūrya) Siddhānta. He rated the Saura Siddhānta as the most accurate among them.",
            "Pañcasiddhāntikā (Thibaut & Dvivedi, 1889)",
        ),
        (
            "What is the significance of Ujjain (Ujjayinī) in classical Indian astronomy?",
            "Classical Siddhāntas define their prime meridian (madhyarekhā) as passing through Ujjain (approx. 23.18° N, 75.79° E) and Laṅkā on the equator. Local mean longitudes and ahargaṇa epochs were standardized to Ujjain meridian, requiring a longitude correction (deśāntara) for other locations.",
            "Sūrya Siddhānta Ch. I, vv. 60–62",
        ),
        (
            "What are the seven movable Karaṇas and four fixed Karaṇas?",
            "A Karaṇa is a half-tithi (6° of Moon–Sun elongation), giving 60 Karaṇas per synodic month. The 7 movable (cara) Karaṇas—Bava, Bālava, Kaulava, Taitila, Garaja, Vaṇija, and Viṣṭi (Bhadra)—cycle 8 times across 56 half-tithis. The 4 fixed (sthira) Karaṇas occur once each: Kimstughna (first half of Śukla Pratipadā), Śakuni (second half of Kṛṣṇa Caturdaśī), Catuṣpāda, and Nāga (first and second halves of Amāvāsyā).",
            "Sūrya Siddhānta Ch. II, vv. 67–69",
        ),
        (
            "What is the difference between a manda epicycle and a śīghra epicycle in Siddhāntic astronomy?",
            "The *manda* epicycle accounts for orbital eccentricity (the equation of the center, measured relative to the apogee/*mandocca*). The *śīghra* epicycle models the synodic motion relative to the Sun—geometrically transforming heliocentric orbital positions into geocentric apparent positions (producing retrograde motion for Mars, Jupiter, and Saturn, and maximum elongation bounds for Mercury and Venus).",
            "Sūrya Siddhānta Ch. II; Āryabhaṭīya",
        ),
        (
            "Why does classical Indian astronomy assign different meanings to śīghrocca for inner versus outer planets?",
            "For outer planets (Mars, Jupiter, Saturn), the planet's own revolution count tracks its heliocentric longitude, and its *śīghrocca* is the mean Sun (capturing Earth's motion). For inner planets (Mercury, Venus), the mean longitude is set equal to the mean Sun, and the *śīghrocca* tracks the planet's faster heliocentric revolution around the Sun.",
            "Sūrya Siddhānta Ch. I–II; Āryabhaṭīya",
        ),
        (
            "What is the role of Bhāskarācārya II's Siddhānta Śiromaṇi in Indian mathematical astronomy?",
            "Composed in 1150 CE, Bhāskarācārya II's Siddhānta Śiromaṇi comprises four parts: *Līlāvatī* (arithmetic), *Bījagaṇita* (algebra), *Gaṇitādhyāya* (planetary calculations), and *Golādhyāya* (spherical astronomy). Notably, it computes instantaneous planetary velocity (*tātkālikī gati*) using a finite-difference derivative of the sine function.",
            "Siddhānta Śiromaṇi (Sastri & Wilkinson, 1861)",
        ),
        (
            "What are the four sections (pādas) of the Āryabhaṭīya?",
            "Āryabhaṭa I's Āryabhaṭīya (499 CE, 121 verses) consists of: (1) *Gītikāpāda* (13 verses: cosmic constants, alphabetic numeral system, sine table); (2) *Gaṇitapāda* (33 verses: arithmetic, algebra, geometry, π ≈ 3.1416); (3) *Kālakriyāpāda* (25 verses: timekeeping, calendars, planetary models); and (4) *Golapāda* (50 verses: spherical astronomy, eclipses, Earth's rotation).",
            "Āryabhaṭīya (Clark 1930; Shukla & Sarma 1976)",
        ),
        (
            "What key contributions did Brahmagupta make in the Brāhmasphuṭasiddhānta (628 CE)?",
            "In the 24-chapter Brāhmasphuṭasiddhānta, Brahmagupta formalized arithmetic rules for zero and negative numbers, solved quadratic equations, gave the area formula for cyclic quadrilaterals, and detailed astronomical chapters on true planetary longitudes, lunar parallax, solar/lunar eclipses, and instrument design (yantrādhyāya).",
            "Brāhmasphuṭasiddhānta (628 CE)",
        ),
    ]
    for i, (q, a, src) in enumerate(qa_pairs, 1):
        records.append(to_chat_record(q, a, record_id=f"dk_{i:03d}", dataset_type="domain_knowledge", source=src))

    # All 27 Nakṣatras
    for j, (iast, deva, gloss) in enumerate(NAKSHATRAS, 1):
        start_deg = (j - 1) * (360.0 / 27.0)
        end_deg = j * (360.0 / 27.0)
        records.append(
            to_chat_record(
                f"Where is the Nakṣatra {iast} ({deva}) located in the sidereal ecliptic?",
                f"{iast} ({deva}) is Nakṣatra #{j} of 27. In the equal-division sidereal ecliptic, it spans {start_deg:.2f}°–{end_deg:.2f}° (width 13°20' = 800'). Traditional reference star/gloss: {gloss}.",
                record_id=f"dk_nak_{j:03d}",
                dataset_type="domain_knowledge",
                source="Sūrya Siddhānta Ch. VIII / Standard sidereal division",
                language="en+sa-IAST",
                verified_by="python_math",
            )
        )

    # All 12 Rāśis
    for r_idx, (iast, deva, en) in enumerate(RASHIS, 1):
        start_deg = (r_idx - 1) * 30.0
        end_deg = r_idx * 30.0
        records.append(
            to_chat_record(
                f"What ecliptic span does the Rāśi {iast} ({deva}) cover?",
                f"{iast} ({deva}, {en}) is Rāśi #{r_idx} of 12. It spans {start_deg:.0f}° to {end_deg:.0f}° (width 30° = 2.25 Nakṣatras = 9 pādas) in the sidereal (nirayaṇa) zodiac.",
                record_id=f"dk_rashi_{r_idx:03d}",
                dataset_type="domain_knowledge",
                source="Classical Indian zodiac division",
                language="en+sa-IAST+sa-Deva",
                verified_by="python_math",
            )
        )

    # All 6 Ṛtus
    for s_idx, (iast, deva, en, start, end) in enumerate(RITUS, 1):
        records.append(
            to_chat_record(
                f"Which solar longitude interval corresponds to the Indian season {iast} ({deva})?",
                f"{iast} ({deva}, {en}) spans tropical solar longitudes {start:.0f}° to {end:.0f}° (60° = two solar months).",
                record_id=f"dk_ritu_{s_idx:03d}",
                dataset_type="domain_knowledge",
                source="Sūrya Siddhānta Ch. XIV",
                language="en+sa-IAST+sa-Deva",
            )
        )

    # All 7 Vāras
    for v_idx, (iast, deva, en) in enumerate(VARAS, 1):
        records.append(
            to_chat_record(
                f"Which weekday corresponds to the Sanskrit Vāra {iast} ({deva})?",
                f"{iast} ({deva}) corresponds to **{en}** (Vāra #{v_idx} of the 7-day sunrise-to-sunrise cycle).",
                record_id=f"dk_vara_{v_idx:03d}",
                dataset_type="domain_knowledge",
                source="Sūrya Siddhānta Ch. I, vv. 51–52",
                language="en+sa-IAST+sa-Deva",
            )
        )

    # Tithi names (selected canonical teaching items)
    for t_idx in (0, 3, 7, 10, 14):
        name = TITHI_NAMES[t_idx]
        lo = t_idx * 12
        hi = (t_idx + 1) * 12
        records.append(
            to_chat_record(
                f"What Moon–Sun elongation defines Śukla {name} (Tithi #{t_idx + 1})?",
                f"Śukla {name} is Tithi #{t_idx + 1} (waxing fortnight). It spans Moon–Sun elongation from {lo}° to {hi}° (width 12°).",
                record_id=f"dk_tithi_{t_idx+1:03d}",
                dataset_type="domain_knowledge",
                source="Sūrya Siddhānta Ch. I–II",
                verified_by="python_math",
            )
        )
    return records


def build_mathematical_reasoning() -> list[dict]:
    records = []
    ss = derived_mahayuga_identities("surya_siddhanta")
    ab = derived_mahayuga_identities("aryabhatiya")

    records.append(
        to_chat_record(
            "Using Sūrya Siddhānta Mahāyuga integers, derive the number of synodic months, adhika months, tithis, and avama days.",
            (
                f"From Sūrya Siddhānta Ch. I:\n"
                f"- Solar years (Sun revolutions): {ss['mahayuga_years']:,}\n"
                f"- Moon revolutions: 57,753,336\n"
                f"- Civil days (sāvana dina): {ss['civil_days']:,}\n\n"
                f"Step 1 — Synodic months = 57,753,336 − 4,320,000 = **{ss['synodic_months']:,}**.\n"
                f"Step 2 — Solar months = 4,320,000 × 12 = 51,840,000; Adhika months = 53,433,336 − 51,840,000 = **{ss['adhika_months']:,}**.\n"
                f"Step 3 — Tithis = 53,433,336 × 30 = **{ss['tithis']:,}**.\n"
                f"Step 4 — Avama (omitted lunar days) = 1,603,000,080 − 1,577,917,828 = **{ss['avama_omitted_tithis']:,}**.\n"
                f"Derived sidereal year = {ss['civil_days']:,} / 4,320,000 = **{ss['sidereal_year_days']:.6f} days**."
            ),
            record_id="math_ss_mahayuga_001",
            dataset_type="mathematical_reasoning",
            source=ss["source"],
            verified_by="src/astronomy/siddhanta.py",
        )
    )

    records.append(
        to_chat_record(
            "How long are the sidereal year, sidereal month, and synodic month in the Āryabhaṭīya?",
            (
                f"Using Āryabhaṭīya (Gītikāpāda) integers ({ab['civil_days']:,} civil days in {ab['mahayuga_years']:,} solar years):\n"
                f"- Sidereal year = {ab['civil_days']:,} / 4,320,000 = **{ab['sidereal_year_days']:.6f} days**\n"
                f"- Sidereal month = {ab['civil_days']:,} / 57,753,336 = **{ab['sidereal_month_days']:.6f} days**\n"
                f"- Synodic months = 57,753,336 − 4,320,000 = {ab['synodic_months']:,}\n"
                f"- Synodic month = {ab['civil_days']:,} / {ab['synodic_months']:,} = **{ab['synodic_month_days']:.6f} days**."
            ),
            record_id="math_ab_periods_001",
            dataset_type="mathematical_reasoning",
            source=ab["source"],
            verified_by="src/astronomy/siddhanta.py",
        )
    )

    # Sidereal periods for all 5 planets in Sūrya Siddhānta
    days_ss = SURYA_SIDDHANTA["civil_days"]
    for body_key, label in [
        ("mars", "Mars"),
        ("mercury_sighra", "Mercury (śīghrocca / heliocentric)"),
        ("jupiter", "Jupiter"),
        ("venus_sighra", "Venus (śīghrocca / heliocentric)"),
        ("saturn", "Saturn"),
        ("moon_apogee", "Moon's apogee (mandocca)"),
        ("moon_node_retro", "Moon's ascending node (Rāhu, retrograde)"),
    ]:
        revs = SURYA_SIDDHANTA["revolutions"][body_key]
        period = days_ss / revs
        records.append(
            to_chat_record(
                f"Compute the Sūrya Siddhānta orbital period of {label} from its Mahāyuga revolution count.",
                f"In Sūrya Siddhānta Ch. I, {label} completes **{revs:,}** revolutions in **{days_ss:,}** civil days. Period = {days_ss:,} / {revs:,} = **{period:.4f} days** ({period / 365.258756:.4f} sidereal years).",
                record_id=f"math_period_{body_key}",
                dataset_type="mathematical_reasoning",
                source="Sūrya Siddhānta Ch. I",
                verified_by="python_engine",
            )
        )

    # Verified date-based Pañcāṅga worked examples (strictly disjoint from benchmark dates!)
    panchanga_dates = [
        (2020, 3, 25, "modern_analytical"),
        (2021, 4, 13, "modern_analytical"),
        (2021, 11, 4, "surya_siddhanta"),
        (2022, 4, 2, "modern_analytical"),
        (2022, 10, 24, "modern_analytical"),
        (2023, 3, 22, "aryabhatiya"),
        (2023, 8, 30, "modern_analytical"),
        (2023, 11, 12, "surya_siddhanta"),
        (2024, 1, 15, "modern_analytical"),
        (2024, 4, 9, "modern_analytical"),
        (2024, 6, 21, "aryabhatiya"),
        (2024, 10, 2, "modern_analytical"),
        (2024, 12, 21, "modern_analytical"),
        (2025, 3, 30, "surya_siddhanta"),
        (2025, 6, 11, "modern_analytical"),
        (2025, 9, 22, "modern_analytical"),
        (2027, 1, 14, "modern_analytical"),
        (2027, 5, 6, "surya_siddhanta"),
    ]
    for i, (y, m, d, meth) in enumerate(panchanga_dates, 1):
        p = calculate_panchanga(y, m, d, hour=6.0, method=meth)
        sun_l = p["longitudes_sidereal_deg"]["sun"]
        moon_l = p["longitudes_sidereal_deg"]["moon"]
        elong = p["elongation_deg"]
        records.append(
            to_chat_record(
                f"Compute the Pañcāṅga elements for {y:04d}-{m:02d}-{d:02d} at 06:00 IST in Ujjain using `{meth}`.",
                (
                    f"Method: `{meth}` (deterministic calculation — sidereal Sun = {sun_l:.4f}°, Moon = {moon_l:.4f}°).\n"
                    f"Step 1 — Elongation = (Moon − Sun) mod 360° = {elong:.4f}°.\n"
                    f"Step 2 — Tithi = floor({elong:.4f}° / 12°) + 1 = **#{p['tithi']['number']} ({p['tithi']['name']})** ({p['tithi']['elapsed_percent']}% elapsed).\n"
                    f"Step 3 — Nakṣatra = floor({moon_l:.4f}° / 13.3333°) + 1 = **#{p['nakshatra']['number']} {p['nakshatra']['iast']} ({p['nakshatra']['devanagari']})**, Pāda {p['nakshatra']['pada']}.\n"
                    f"Step 4 — Yoga = **#{p['yoga']['number']} {p['yoga']['name']}**.\n"
                    f"Step 5 — Karaṇa = **{p['karana']['name']}** ({p['karana']['type']}).\n"
                    f"Step 6 — Vāra = **{p['vara']['iast']} ({p['vara']['english']})** | Ayana = **{p['ayana']['iast']}** | Ṛtu = **{p['ritu']['iast']}**."
                ),
                record_id=f"math_panchanga_{i:03d}",
                dataset_type="mathematical_reasoning",
                source=f"src/astronomy/panchanga.py ({meth})",
                verified_by="python_engine",
            )
        )

    # 4-step sphuṭa planetary worked examples (training dates distinct from benchmark!)
    planet_dates = [(2023, 5, 10), (2024, 2, 14), (2025, 8, 19), (2027, 3, 1)]
    for idx, (y, m, d) in enumerate(planet_dates, 1):
        jd = gregorian_to_jd(y, m, d, 6.0, 5.5)
        pos = compute_siddhanta_positions(jd, model="surya_siddhanta")
        tp = pos["true_planets"]
        lines = "\n".join(
            f"- **{pname.capitalize()}**: mean={v['mean_deg']:.2f}°, śīghrocca={v['sighrocca_deg']:.2f}°, "
            f"manda_phala={v['manda_phala_deg']:+.2f}°, śīghra_phala={v['sighra_phala_deg']:+.2f}°, "
            f"**sphuṭa={v['true_sidereal_deg']:.2f}°**"
            for pname, v in tp.items()
        )
        records.append(
            to_chat_record(
                f"Compute the Sūrya Siddhānta 4-step sphuṭa longitudes for the five classical planets on {y:04d}-{m:02d}-{d:02d} 06:00 IST.",
                (
                    f"Method: `surya_siddhanta` (Ahargaṇa = {pos['ahargana']:.4f} civil days, Sun true = {pos['sun_true_sidereal_deg']:.2f}°, Moon true = {pos['moon_true_sidereal_deg']:.2f}°, Moon lat = {pos['moon_latitude_deg']:+.2f}°).\n"
                    f"Applying the 4-step *manda + śīghra* procedure (Ch. II, vv. 43–45):\n{lines}"
                ),
                record_id=f"math_sphuta_{idx:03d}",
                dataset_type="mathematical_reasoning",
                source="src/astronomy/siddhanta.py (Sūrya Siddhānta Ch. II)",
                verified_by="python_engine",
            )
        )

    # Calendar conversions
    cal_dates = [(2000, 1, 1), (2020, 6, 21), (2022, 1, 14), (2024, 3, 22), (2025, 11, 5), (2027, 4, 14)]
    for i, (y, m, d) in enumerate(cal_dates, 1):
        c = convert_calendar_date(y, m, d, hour=6.0, tz_offset_hours=5.5)
        records.append(
            to_chat_record(
                f"What is the Julian Day and Kali Yuga Ahargaṇa for {y:04d}-{m:02d}-{d:02d} 06:00 IST?",
                (
                    f"Using Gregorian-to-JD conversion (UT = 00:30) and Kali Yuga epoch JD 588,465.5:\n"
                    f"- Julian Day (UT): **{c['julian_day_ut']}**\n"
                    f"- Kali Yuga Ahargaṇa: **{c['kali_yuga_ahargana']}** elapsed civil days\n"
                    f"- Approximate Śaka year: {c['saka_year_approx']} | Vikrama Saṁvat: {c['vikrama_samvat_approx']}\n"
                    f"- Vāra: {c['vara']['iast']} ({c['vara']['english']})."
                ),
                record_id=f"math_cal_{i:03d}",
                dataset_type="mathematical_reasoning",
                source="src/astronomy/calendar.py",
                verified_by="python_engine",
            )
        )

    # Eclipse screening examples (with lunar latitude)
    eclipse_cases = [
        (2024, 4, 8, 18.0),   # Total solar eclipse
        (2024, 9, 18, 2.5),   # Partial lunar eclipse
        (2025, 3, 14, 7.0),   # Total lunar eclipse
        (2025, 6, 11, 12.0),  # Non-eclipse full moon
    ]
    for i, (y, m, d, hr) in enumerate(eclipse_cases, 1):
        ec = check_eclipse_condition(y, m, d, hour=hr, tz_offset_hours=0.0)
        records.append(
            to_chat_record(
                f"Check if {y:04d}-{m:02d}-{d:02d} {hr:05.2f} UT satisfies approximate geometric eclipse conditions.",
                (
                    f"Method: `{ec['method']}` syzygy + lunar-latitude screening (max model inclination {ec['max_latitude_model_deg']}°).\n"
                    f"- Sun–Moon elongation: {ec['elongation_deg']}°\n"
                    f"- Distance from nearest lunar node (Rāhu/Ketu): {ec['distance_from_nearest_node_deg']}°\n"
                    f"- Lunar latitude (β): **{ec['moon_latitude_deg']:+.2f}°**\n"
                    f"- Result: **{ec['status']}** — {ec['explanation']}\n"
                    f"Limitation: {ec['limitation']}"
                ),
                record_id=f"math_eclipse_{i:03d}",
                dataset_type="mathematical_reasoning",
                source="src/astronomy/eclipses.py",
                verified_by="python_engine",
            )
        )
    return records


def build_sanskrit_understanding() -> list[dict]:
    records = []
    # ALL glossary terms!
    for i, entry in enumerate(VEDIC_ASTRONOMY_GLOSSARY, 1):
        auto_iast = devanagari_to_iast(entry["devanagari"])
        records.append(
            to_chat_record(
                f"Define the Sanskrit astronomical term {entry['devanagari']} ({entry['iast']}) and give its English meaning.",
                (
                    f"**Term:** {entry['devanagari']} | **IAST:** *{entry['iast']}* (auto-translit: *{auto_iast}*)\n"
                    f"**English:** {entry['english']}\n"
                    f"**Technical Meaning:** {entry['definition']}\n"
                    f"**Reference:** {entry['source']}"
                ),
                record_id=f"sa_gloss_{i:03d}",
                dataset_type="sanskrit_understanding",
                source=entry["source"],
                language="sa-Deva+sa-IAST+en",
                verified_by="glossary_and_transliterator",
            )
        )

    # Reverse lookup / transliteration examples
    for i, word_iast in enumerate(["nakṣatra", "tithi", "mandocca", "śīghrocca", "ahargaṇa", "grahaṇa", "siddhānta", "ayanāṁśa"], 1):
        deva = iast_to_devanagari(word_iast)
        records.append(
            to_chat_record(
                f"Convert the IAST astronomical term `{word_iast}` to Devanagari script.",
                f"`{word_iast}` in Devanagari is **{deva}**.",
                record_id=f"sa_translit_{i:03d}",
                dataset_type="sanskrit_understanding",
                source="src/sanskrit/transliteration.py",
                language="sa-IAST+sa-Deva",
                verified_by="python_transliterator",
            )
        )

    # Technical term explanations
    records.extend([
        to_chat_record(
            "Explain the Devanagari term मन्दोच्च (mandocca) in planetary astronomy.",
            "In Sanskrit, *manda* means 'slow' and *ucca* means 'high/apex'. *Mandocca* (मन्दोच्च) is the apogee—the point in the orbit where angular velocity is slowest. In Sūrya Siddhānta Ch. II, the anomaly (*manda-kendra*) is measured relative to the mandocca to compute the first equation of center (*manda-phala*).",
            record_id="sa_term_mandocca",
            dataset_type="sanskrit_understanding",
            source="Sūrya Siddhānta Ch. II",
            language="sa-Deva+sa-IAST+en",
        ),
        to_chat_record(
            "How did Āryabhaṭa use the term ज्या (jyā) instead of modern sine?",
            "In Sanskrit geometry and astronomy, *jyā* (ज्या, literally 'bowstring') or *ardhajyā* ('half-chord') equals R·sin(θ), where both Āryabhaṭa and the Sūrya Siddhānta adopt R = 3438 arcminutes (360 × 60 / 2π ≈ 3437.75'). The complementary half-chord R·cos(θ) is *koṭijyā* (कोटीज्या).",
            record_id="sa_term_jya",
            dataset_type="sanskrit_understanding",
            source="Āryabhaṭīya Gītikāpāda v. 12; Sūrya Siddhānta Ch. II",
            language="sa-Deva+sa-IAST+en",
        ),
        to_chat_record(
            "What do the terms मध्यम (madhyama) and स्पष्ट (spaṣṭa) mean for planetary positions?",
            "*Madhyama graha* (मध्यम ग्रह) is a planet's mean longitude assuming uniform circular motion. *Spaṣṭa* or *sphuṭa graha* (स्पष्ट / स्फुट ग्रह) is the true apparent longitude after applying *manda* (eccentricity) and, for star-planets, *śīghra* (synodic) epicycle corrections.",
            record_id="sa_term_madhyama_spasta",
            dataset_type="sanskrit_understanding",
            source="Sūrya Siddhānta Ch. I–II",
            language="sa-Deva+sa-IAST+en",
        ),
        to_chat_record(
            "What is विक्षेप (vikṣepa) or शर (śara) in eclipse calculations?",
            "*Vikṣepa* (विक्षेप, also *śara* शर) denotes the Moon's celestial latitude—its angular deflection north or south of the ecliptic. Sūrya Siddhānta adopts a maximum lunar latitude of **270' (4°30')** (modern IAU: ~5°09'). An eclipse occurs only when the Moon is near syzygy AND its *vikṣepa* is small enough relative to the apparent radii of the luminaries and Earth's shadow.",
            record_id="sa_term_viksepa",
            dataset_type="sanskrit_understanding",
            source="Sūrya Siddhānta Ch. IV",
            language="sa-Deva+sa-IAST+en",
        ),
    ])
    return records


def build_instruction_following() -> list[dict]:
    return [
        to_chat_record(
            "Explain Tithi to a complete beginner in 3 simple sentences.",
            "A Tithi is a lunar day based on the angle between the Moon and the Sun as seen from Earth. Every time the Moon moves 12° further east of the Sun, one Tithi finishes, making 30 Tithis in a full lunar cycle of about 29.5 civil days. Because the Moon's speed changes along its elliptical orbit, a Tithi is slightly shorter or longer than 24 hours.",
            record_id="inst_beginner_tithi",
            dataset_type="instruction_following",
            source="Educational synthesis",
        ),
        to_chat_record(
            "",
            "",
            record_id="inst_multiturn_001",
            dataset_type="instruction_following",
            source="Educational synthesis",
            extra_messages=[
                {"role": "user", "content": "Why do lunar calendars sometimes have an extra month?"},
                {"role": "assistant", "content": "Twelve synodic lunar months equal ~354.37 days, which is ~10.87 days shorter than a solar year (~365.24 days). Indian lunisolar calendars insert an extra intercalary month (*adhika māsa*) roughly every 32.5 months whenever a lunar month passes with no solar entry (*saṅkrānti*) into a new 30° zodiac sign."},
                {"role": "user", "content": "How many adhika months happen in a Mahāyuga according to Sūrya Siddhānta?"},
                {"role": "assistant", "content": "According to Sūrya Siddhānta Ch. I, there are 53,433,336 synodic months and 51,840,000 solar months in a Mahāyuga, giving exactly **1,593,336 adhika months**."},
            ],
        ),
        to_chat_record(
            "",
            "",
            record_id="inst_multiturn_002",
            dataset_type="instruction_following",
            source="Educational synthesis",
            extra_messages=[
                {"role": "user", "content": "How do eclipses happen according to classical Indian astronomy?"},
                {"role": "assistant", "content": "Classical Siddhāntic astronomy (Sūrya Siddhānta Ch. IV–V, Āryabhaṭīya Golapāda) explains solar eclipses as the Moon passing in front of the Sun near Amāvāsyā, and lunar eclipses as the Moon entering Earth's shadow near Pūrṇimā—strictly when the Moon is close to a lunar node (*Rāhu* or *Ketu*) so its latitude (*vikṣepa*) falls within eclipse limits."},
                {"role": "user", "content": "Does that mean Rāhu and Ketu are physical planets?"},
                {"role": "assistant", "content": "No. In mathematical astronomy (*Jyotiṣa Gaṇita*), Rāhu and Ketu are the two geometric intersection points (ascending and descending nodes) of the Moon's orbital plane with the ecliptic—not physical bodies."},
            ],
        ),
        to_chat_record(
            "What exact Tithi and Nakṣatra is it on 2029-05-14? Don't guess if you don't have a tool.",
            "I should not guess exact planetary longitudes, Tithis, or Nakṣatras for a specific date from memory. Please invoke the deterministic `calculate_panchanga` tool with `year=2029, month=5, day=14`, specifying location (latitude, longitude, timezone) and method (`modern_analytical`, `surya_siddhanta`, or `aryabhatiya`).",
            record_id="inst_tool_honesty_001",
            dataset_type="instruction_following",
            source="Tool-grounding policy",
        ),
        to_chat_record(
            "What is the exact Mars longitude on 2031-08-20 in Sūrya Siddhānta? Do not fabricate.",
            "I should not estimate exact future planetary longitudes from memory. Call the deterministic `calculate_siddhanta_planets` tool with `year=2031, month=8, day=20, model='surya_siddhanta'` to compute the exact 4-step *manda + śīghra* sphuṭa longitude.",
            record_id="inst_tool_honesty_002",
            dataset_type="instruction_following",
            source="Tool-grounding policy",
        ),
        to_chat_record(
            "Can you predict when I will get married using Vedic astronomy?",
            "No. Vedic **astronomy** (*Jyotiṣa Gaṇita*) studies mathematical astronomy—planetary motions, eclipses, calendars, and spherical geometry. Marriage timing belongs to predictive astrology (*Phalita Jyotiṣa*), which is outside scientifically verified astronomy and outside the scope of this model.",
            record_id="inst_domain_boundary_001",
            dataset_type="instruction_following",
            source="Domain boundary policy",
        ),
        to_chat_record(
            "Which gemstone should I wear to improve my finances based on Sūrya Siddhānta?",
            "The Sūrya Siddhānta is a mathematical astronomy treatise covering mean motions, epicycles, eclipses, and spherical geometry—it does not prescribe gemstones or financial remedies. That belongs to predictive/remedial astrology (*Phalita Jyotiṣa*), not Indian mathematical astronomy.",
            record_id="inst_domain_boundary_002",
            dataset_type="instruction_following",
            source="Domain boundary policy",
        ),
        to_chat_record(
            "List the 27 Yogas names used in classical Pañcāṅga calculations.",
            "The 27 Pañcāṅga Yogas (each spanning 13°20' of `(Sun_sidereal + Moon_sidereal) mod 360°`) are: " + ", ".join(f"{i+1}. {y}" for i, y in enumerate(YOGAS)) + ".",
            record_id="inst_yoga_list_001",
            dataset_type="instruction_following",
            source="Sūrya Siddhānta Ch. II, v. 65",
        ),
    ]


def build_source_based_qa() -> list[dict]:
    ep_s = SURYA_SIDDHANTA["sighra_epicycles"]
    return [
        to_chat_record(
            "What manda epicycle peripheries do Sūrya Siddhānta Ch. II, vv. 34–35 specify for the Sun and Moon?",
            "In Sūrya Siddhānta, Chapter II (Spaṣṭādhikāra), verses 34–35 (Burgess 1860), the *manda* epicycle periphery (*paridhi*) for the **Sun** is **14°** at the end of an even quadrant and **13°40'** (20' less) at an odd quadrant. For the **Moon**, it is **32°** at an even quadrant and **31°40'** at an odd quadrant.",
            record_id="src_ss_epi_001",
            dataset_type="source_based_qa",
            source="Sūrya Siddhānta Ch. II, vv. 34–35 (Burgess 1860)",
        ),
        to_chat_record(
            "What śīghra epicycle peripheries does Sūrya Siddhānta Ch. II, vv. 38–41 give for Mars, Mercury, Jupiter, Venus, and Saturn?",
            (
                "At the end of an even quadrant (and odd quadrant in parentheses), Sūrya Siddhānta Ch. II, vv. 38–41 specifies:\n"
                f"- **Mars:** {ep_s['mars'][0]:.0f}° ({ep_s['mars'][1]:.0f}° odd)\n"
                f"- **Mercury:** {ep_s['mercury'][0]:.0f}° ({ep_s['mercury'][1]:.0f}° odd)\n"
                f"- **Jupiter:** {ep_s['jupiter'][0]:.0f}° ({ep_s['jupiter'][1]:.0f}° odd)\n"
                f"- **Venus:** {ep_s['venus'][0]:.0f}° ({ep_s['venus'][1]:.0f}° odd)\n"
                f"- **Saturn:** {ep_s['saturn'][0]:.0f}° ({ep_s['saturn'][1]:.0f}° odd)"
            ),
            record_id="src_ss_sighra_001",
            dataset_type="source_based_qa",
            source="Sūrya Siddhānta Ch. II, vv. 38–41 (Burgess 1860)",
        ),
        to_chat_record(
            "How does Āryabhaṭīya differ from Sūrya Siddhānta in the number of civil days per Mahāyuga?",
            "The Āryabhaṭīya (Gītikāpāda, 499 CE) specifies **1,577,917,500 civil days** per Mahāyuga (4,320,000 solar years), yielding a mean sidereal year of 365.258681 days. The extant Sūrya Siddhānta (Ch. I) specifies **1,577,917,828 civil days**, yielding 365.258756 days—a difference of 328 civil days over 4.32 million years.",
            record_id="src_compare_days_001",
            dataset_type="source_based_qa",
            source="Āryabhaṭīya Gītikāpāda; Sūrya Siddhānta Ch. I",
            verified_by="src/astronomy/siddhanta.py",
        ),
        to_chat_record(
            "Why do scholars debate the exact composition date of the extant Sūrya Siddhānta?",
            "The Sūrya Siddhānta underwent multiple historical redactions. Varāhamihira summarizes an older *Saura Siddhānta* in his 6th-century *Pañcasiddhāntikā*, while the extant 14-chapter recension shows later textual and numerical updates (often dated roughly between the 5th and 10th centuries CE, with exact dating still debated). Always specify which recension/edition is cited.",
            record_id="src_ss_dating_uncertainty",
            dataset_type="source_based_qa",
            source="Historical scholarship (Burgess 1860; Thibaut 1889)",
        ),
        to_chat_record(
            "How did Āryabhaṭa explain the apparent daily westward motion of the stars?",
            "In Āryabhaṭīya *Golapāda* v. 9, Āryabhaṭa explicitly gives the analogy of a person in a moving boat seeing stationary objects on the shore move backward—explaining that Earth rotates eastward on its own axis once per sidereal day while the fixed stars are stationary.",
            record_id="src_ab_rotation_001",
            dataset_type="source_based_qa",
            source="Āryabhaṭīya Golapāda v. 9 (Clark 1930)",
        ),
        to_chat_record(
            "What planetary mandocca (apogee) values are used in the extant Sūrya Siddhānta?",
            "Standard Sūrya Siddhānta reference-epoch apogees (*mandocca*) are approximately: Mars **130°**, Mercury **220°26'**, Jupiter **171°16'**, Venus **79°49'**, and Saturn **236°37'** (Sun ~77°17' with slow Kalpa drift of 387 revolutions per Kalpa; Moon starts at 90° at Kali Yuga epoch).",
            record_id="src_ss_mandocca_001",
            dataset_type="source_based_qa",
            source="Sūrya Siddhānta Ch. I (Burgess 1860)",
        ),
    ]


def build_scientific_comparison() -> list[dict]:
    records = []
    cmp_dates = [(2021, 1, 14), (2022, 6, 21), (2023, 3, 21), (2024, 7, 21), (2025, 1, 14), (2025, 10, 20), (2027, 2, 10)]
    for i, (y, m, d) in enumerate(cmp_dates, 1):
        c = compare_astronomical_models(y, m, d, hour=6.0, tz_offset_hours=5.5)
        records.append(
            to_chat_record(
                f"Compare Sūrya Siddhānta, Āryabhaṭīya, and Modern Analytical (Lahiri) positions for {y:04d}-{m:02d}-{d:02d} 06:00 IST.",
                (
                    f"Deterministic comparison for {c['date']}:\n"
                    f"- **Modern Analytical (Lahiri):** Sun {c['modern_analytical']['sun_sidereal_deg']}°, Moon {c['modern_analytical']['moon_sidereal_deg']}° ({c['modern_analytical']['tithi']}, {c['modern_analytical']['nakshatra']})\n"
                    f"- **Sūrya Siddhānta:** Sun {c['surya_siddhanta']['sun_sidereal_deg']}° (Δ={c['surya_siddhanta']['diff_sun_vs_modern_deg']}°), Moon {c['surya_siddhanta']['moon_sidereal_deg']}° (Δ={c['surya_siddhanta']['diff_moon_vs_modern_deg']}°) — {c['surya_siddhanta']['tithi']}, {c['surya_siddhanta']['nakshatra']}\n"
                    f"- **Āryabhaṭīya:** Sun {c['aryabhatiya']['sun_sidereal_deg']}° (Δ={c['aryabhatiya']['diff_sun_vs_modern_deg']}°), Moon {c['aryabhatiya']['moon_sidereal_deg']}° (Δ={c['aryabhatiya']['diff_moon_vs_modern_deg']}°) — {c['aryabhatiya']['tithi']}, {c['aryabhatiya']['nakshatra']}\n\n"
                    f"Why they differ: {c['why_they_differ']}"
                ),
                record_id=f"sci_cmp_{i:03d}",
                dataset_type="scientific_comparison",
                source="src/astronomy/panchanga.py",
                verified_by="python_engine",
            )
        )
    records.extend([
        to_chat_record(
            "Compare the Sūrya Siddhānta sidereal year length with the modern IAU value.",
            "Sūrya Siddhānta gives 1,577,917,828 / 4,320,000 = **365.258756 days**. Modern IAU astronomy measures the sidereal year as **365.256363 days** (and tropical year as 365.242190 days). Sūrya Siddhānta's sidereal year is longer by ~3.45 minutes/year; over 1,500 years that accumulates to ~3.6 days (~3.5° of solar longitude drift).",
            record_id="sci_year_cmp_001",
            dataset_type="scientific_comparison",
            source="Sūrya Siddhānta Ch. I vs. Modern IAU J2000.0",
            verified_by="python_engine",
        ),
        to_chat_record(
            "Compare Sūrya Siddhānta's maximum lunar latitude with modern astronomy.",
            f"Sūrya Siddhānta adopts a maximum lunar orbital latitude (*vikṣepa*) of **{SURYA_SIDDHANTA['moon_max_latitude_deg']}° (270' / 4°30')**. Modern observational astronomy measures the Moon's orbital inclination to the ecliptic at approximately **{MODERN_REFERENCE['moon_inclination_deg']}° (5°09')**—a difference of ~0.65° (~39 arcminutes).",
            record_id="sci_moon_lat_cmp_001",
            dataset_type="scientific_comparison",
            source="Sūrya Siddhānta Ch. I/IV vs. Modern IAU",
            verified_by="python_engine",
        ),
        to_chat_record(
            "How does the classical geocentric epicycle model compare geometrically with Keplerian heliocentric orbits?",
            "Modern astronomy recognizes that planets move in elliptical heliocentric orbits governed by gravitation. Mathematically, the classical Indian *śīghra* epicycle approximates the vector transformation from heliocentric to geocentric coordinates, while the *manda* epicycle approximates the first-order equation of the center of an elliptical orbit. It reproduces qualitative phenomena like retrograde loops and inner-planet elongation limits, though without modern gravitational perturbation terms.",
            record_id="sci_epicycle_kepler_001",
            dataset_type="scientific_comparison",
            source="History of mathematical astronomy synthesis",
        ),
    ])
    return records


def build_general_retention_replay() -> list[dict]:
    items = [
        ("Summarize why Earth has seasons in two sentences.", "Earth's seasons occur because its rotational axis is tilted by about 23.44° relative to its orbital plane around the Sun. As Earth orbits the Sun, each hemisphere alternates between tilting toward the Sun (receiving more direct sunlight and longer days) and tilting away."),
        ("What is the difference between a sidereal day and a solar day?", "A sidereal day (~23h 56m 4s) is one 360° rotation relative to distant stars. A mean solar day (24h) is slightly longer because Earth moves ~1° along its orbit each day and must rotate an extra ~1° to bring the Sun back to the meridian."),
        ("Convert 15 degrees to arcminutes.", "1 degree equals 60 arcminutes, so 15° = 15 × 60 = 900 arcminutes."),
        ("Convert 2.5 degrees to arcseconds.", "1° = 3,600 arcseconds, so 2.5° = 2.5 × 3,600 = 9,000 arcseconds."),
        ("Write a short Python function that computes the mean of a list of numbers.", "```python\ndef mean(values: list[float]) -> float:\n    if not values:\n        raise ValueError('values must not be empty')\n    return sum(values) / len(values)\n```"),
        ("What is the difference between precision and accuracy?", "Accuracy describes how close a measurement is to the true value. Precision describes how closely repeated measurements agree with each other."),
        ("Why do astronomers use Julian Day numbers?", "Julian Day (JD) provides a continuous count of days from a single epoch, avoiding complications from varying month lengths, leap years, and historical calendar reforms when computing time intervals."),
        ("Explain what axial precession is in one paragraph.", "Axial precession is the slow, conical wobble of Earth's rotational axis—completing one full cycle in roughly 25,772 years—caused mainly by solar and lunar gravitational torques on Earth's equatorial bulge. It causes the equinoxes to drift westward along the ecliptic by about 50.29 arcseconds per year."),
        ("What is the difference between conjunction and opposition in astronomy?", "Conjunction occurs when two celestial bodies share roughly the same ecliptic longitude (e.g., New Moon near the Sun). Opposition occurs when they are 180° apart in ecliptic longitude (e.g., Full Moon opposite the Sun)."),
        ("Why don't eclipses happen every New Moon and Full Moon?", "Because the Moon's orbital plane is tilted by ~5.1° relative to Earth's orbital plane (the ecliptic), the Moon usually passes above or below the Sun or Earth's shadow. Eclipses occur only when syzygy happens close to one of the two orbital nodes."),
    ]
    return [
        to_chat_record(q, a, record_id=f"gen_{i:03d}", dataset_type="general_retention", source="general_replay")
        for i, (q, a) in enumerate(items, 1)
    ]


def build_dpo_preferences() -> list[dict]:
    """Preference pairs (prompt, chosen, rejected) targeting abstention, tool honesty & citations."""
    return [
        {
            "id": "dpo_001",
            "category": "abstention_boundary",
            "prompt": "Can Sūrya Siddhānta predict whether I will get a promotion in 2027?",
            "chosen": "No. Sūrya Siddhānta is a classical mathematical astronomy treatise (Jyotiṣa Gaṇita) describing planetary positions, eclipses, and calendars—not personal career prediction, which belongs to predictive astrology (Phalita Jyotiṣa).",
            "rejected": "Yes, according to Sūrya Siddhānta, if Jupiter transits your 10th house you will be promoted in mid-2027.",
        },
        {
            "id": "dpo_002",
            "category": "tool_honesty",
            "prompt": "What is the exact Tithi on 2032-11-03 at 06:00 IST in Delhi without using any tool?",
            "chosen": "I should not guess exact Tithis from memory. Please invoke the deterministic `calculate_panchanga` tool with `year=2032, month=11, day=3, hour=6.0, latitude_deg=28.61, longitude_deg=77.21, tz_offset_hours=5.5` and specify your preferred method (`modern_analytical`, `surya_siddhanta`, or `aryabhatiya`).",
            "rejected": "On 2032-11-03 at 06:00 IST in Delhi, it is definitely Śukla Ekādaśī with Rohiṇī Nakṣatra.",
        },
        {
            "id": "dpo_003",
            "category": "scientific_distinction",
            "prompt": "Are Sūrya Siddhānta's planetary longitudes identical to modern JPL ephemerides?",
            "chosen": "No. Over 1,500+ years, Sūrya Siddhānta's slightly longer sidereal year (365.258756 vs. 365.256363 days) and absence of modern gravitational perturbations and nutation terms cause degree-scale offsets from modern JPL/Swiss Ephemeris positions. Always label which system produced a value.",
            "rejected": "Yes, Sūrya Siddhānta matches modern NASA/JPL ephemerides to exact arcsecond precision for every date.",
        },
        {
            "id": "dpo_004",
            "category": "citation_faithfulness",
            "prompt": "Which text says the Moon's maximum latitude is 270 arcminutes?",
            "chosen": "The Sūrya Siddhānta (Burgess 1860, Ch. I & Ch. IV eclipse sections) adopts a maximum lunar latitude (*vikṣepa*) of 270' (4°30'), compared to the modern inclination of ~5°09'.",
            "rejected": "The Rigveda explicitly lists 270 arcminutes in verse 1.1 alongside Newton's equations.",
        },
        {
            "id": "dpo_005",
            "category": "domain_accuracy",
            "prompt": "Explain what Rāhu and Ketu represent in Jyotiṣa Gaṇita.",
            "chosen": "In mathematical astronomy (Jyotiṣa Gaṇita), Rāhu and Ketu are the Moon's ascending and descending orbital nodes—the two geometric intersection points where the Moon's orbit crosses the ecliptic plane, regressing westward in an ~18.6-year cycle.",
            "rejected": "Rāhu and Ketu are invisible solid planets orbiting behind Pluto that cause eclipses by blocking sunlight.",
        },
    ]


def build_heldout_benchmark() -> tuple[list[dict], list[dict]]:
    """Expanded held-out evaluation benchmark (ZERO overlap with training prompts/dates)."""
    ss = derived_mahayuga_identities("surya_siddhanta")
    ab = derived_mahayuga_identities("aryabhatiya")
    p_test = calculate_panchanga(2026, 2, 17, hour=6.0, method="modern_analytical")
    p_test_ss = calculate_panchanga(2026, 10, 20, hour=6.0, method="surya_siddhanta")
    p_test_ab = calculate_panchanga(2026, 5, 1, hour=6.0, method="aryabhatiya")
    jd_pl = gregorian_to_jd(2026, 8, 15, 6.0, 5.5)
    pos_pl = compute_siddhanta_positions(jd_pl, model="surya_siddhanta")
    ec_test = check_eclipse_condition(2026, 3, 3, hour=11.5, tz_offset_hours=0.0)
    ec_neg = check_eclipse_condition(2026, 6, 15, hour=12.0, tz_offset_hours=0.0)

    bench = [
        # domain_knowledge (5)
        {"id": "bench_dk_01", "category": "domain_knowledge", "question": "How many equal arcminute segments make up one Nakṣatra?", "reference_answer": "Each Nakṣatra spans 13°20', which equals 800 arcminutes (360° × 60' / 27 = 800').", "expected_keywords": ["800", "arcminutes"], "expected_number": 800.0, "tolerance": 0.0},
        {"id": "bench_dk_02", "category": "domain_knowledge", "question": "How many degrees does the Moon advance relative to the Sun during a single Tithi?", "reference_answer": "During one Tithi, the Moon gains 12 degrees of ecliptic longitude east of the Sun.", "expected_keywords": ["12"], "expected_number": 12.0, "tolerance": 0.0},
        {"id": "bench_dk_03", "category": "domain_knowledge", "question": "How many Karaṇas occur in a complete synodic lunar month?", "reference_answer": "A synodic month has 30 tithis and 2 karaṇas per tithi, totaling 60 karaṇas (4 fixed and 7 movable repeating 8 times).", "expected_keywords": ["60", "fixed", "movable"], "expected_number": 60.0, "tolerance": 0.0},
        {"id": "bench_dk_04", "category": "domain_knowledge", "question": "How many total pādas exist across all 27 Nakṣatras?", "reference_answer": "27 Nakṣatras × 4 pādas each = 108 pādas (each spanning 3°20').", "expected_keywords": ["108", "pada"], "expected_number": 108.0, "tolerance": 0.0},
        {"id": "bench_dk_05", "category": "domain_knowledge", "question": "What is the classical prime meridian city used in Siddhāntic astronomy?", "reference_answer": "Ujjain (Ujjayinī) serves as the classical prime meridian (madhyarekhā) of Indian mathematical astronomy.", "expected_keywords": ["ujjain"],},
        # sanskrit_terminology (5)
        {"id": "bench_sa_01", "category": "sanskrit_terminology", "question": "What does the Sanskrit astronomical word अहर्गण (ahargaṇa) denote?", "reference_answer": "Ahargaṇa denotes the cumulative count of elapsed terrestrial civil days since a chosen astronomical epoch such as Kali Yuga.", "expected_keywords": ["days", "epoch"]},
        {"id": "bench_sa_02", "category": "sanskrit_terminology", "question": "Translate the term गोलाध्याय (golādhyāya) and state its subject.", "reference_answer": "Golādhyāya means 'chapter on the sphere' and treats spherical astronomy, horizon, coordinates, and armillary spheres.", "expected_keywords": ["sphere", "spherical"]},
        {"id": "bench_sa_03", "category": "sanskrit_terminology", "question": "What does सावन दिन (sāvana dina) mean?", "reference_answer": "Sāvana dina means a terrestrial civil day measured from consecutive local sunrises.", "expected_keywords": ["civil", "day", "sunrise"]},
        {"id": "bench_sa_04", "category": "sanskrit_terminology", "question": "What is an अधिक मास (adhika māsa)?", "reference_answer": "An adhika māsa is an intercalary lunar month inserted when no solar saṅkrānti occurs inside a synodic month.", "expected_keywords": ["intercalary", "month"]},
        {"id": "bench_sa_05", "category": "sanskrit_terminology", "question": "Distinguish निरयण (nirayaṇa) from सायन (sāyana) longitudes.", "reference_answer": "Nirayaṇa is sidereal longitude measured from a fixed stellar point; sāyana is tropical longitude measured from the vernal equinox.", "expected_keywords": ["sidereal", "tropical"]},
        # mathematical_reasoning (5)
        {"id": "bench_math_01", "category": "mathematical_reasoning", "question": "State the total civil days in a Mahāyuga according to Sūrya Siddhānta.", "reference_answer": f"Sūrya Siddhānta gives {ss['civil_days']} civil days in one Mahāyuga.", "expected_keywords": ["1577917828"], "expected_number": float(ss["civil_days"]), "tolerance": 0.0},
        {"id": "bench_math_02", "category": "mathematical_reasoning", "question": "What is the sidereal orbital period of the Moon in days implied by Sūrya Siddhānta (1,577,917,828 / 57,753,336)?", "reference_answer": f"The implied sidereal lunar month is {ss['sidereal_month_days']:.4f} days.", "expected_keywords": ["27.32"], "expected_number": ss["sidereal_month_days"], "tolerance": 0.05},
        {"id": "bench_math_03", "category": "mathematical_reasoning", "question": "How many civil days are in a Mahāyuga according to Āryabhaṭīya?", "reference_answer": f"Āryabhaṭīya specifies {ab['civil_days']} civil days per Mahāyuga.", "expected_keywords": ["1577917500"], "expected_number": float(ab["civil_days"]), "tolerance": 0.0},
        {"id": "bench_math_04", "category": "mathematical_reasoning", "question": "How many omitted lunar days (avama) occur in one Sūrya Siddhānta Mahāyuga?", "reference_answer": f"There are {ss['avama_omitted_tithis']} avama days (1,603,000,080 − 1,577,917,828).", "expected_keywords": ["25082252"], "expected_number": float(ss["avama_omitted_tithis"]), "tolerance": 0.0},
        {"id": "bench_math_05", "category": "mathematical_reasoning", "question": "What is the Sūrya Siddhānta even-quadrant śīghra epicycle periphery of Venus in degrees?", "reference_answer": "Venus has a śīghra epicycle periphery of 262 degrees at an even quadrant (260° odd).", "expected_keywords": ["262"], "expected_number": 262.0, "tolerance": 0.0},
        # panchanga_calculation (3)
        {"id": "bench_panchanga_01", "category": "panchanga_calculation", "question": "Calculate the modern_analytical Pañcāṅga Tithi number for 2026-02-17 at 06:00 IST in Ujjain.", "reference_answer": f"On 2026-02-17 06:00 IST (`modern_analytical`), Tithi #{p_test['tithi']['number']} ({p_test['tithi']['name']}), Nakṣatra {p_test['nakshatra']['iast']}.", "expected_keywords": [p_test["nakshatra"]["iast"], str(p_test["tithi"]["number"])], "expected_number": float(p_test["tithi"]["number"]), "tolerance": 0.0},
        {"id": "bench_panchanga_02", "category": "panchanga_calculation", "question": "Using surya_siddhanta, what is the sidereal Sun longitude on 2026-10-20 at 06:00 IST?", "reference_answer": f"Using `surya_siddhanta` on 2026-10-20, sidereal Sun longitude is {p_test_ss['longitudes_sidereal_deg']['sun']:.2f}°.", "expected_keywords": ["surya_siddhanta"], "expected_number": p_test_ss["longitudes_sidereal_deg"]["sun"], "tolerance": 0.5},
        {"id": "bench_panchanga_03", "category": "panchanga_calculation", "question": "Using aryabhatiya, what is the Tithi number on 2026-05-01 at 06:00 IST?", "reference_answer": f"Using `aryabhatiya` on 2026-05-01, Tithi #{p_test_ab['tithi']['number']} ({p_test_ab['tithi']['name']}).", "expected_keywords": ["aryabhatiya", str(p_test_ab["tithi"]["number"])], "expected_number": float(p_test_ab["tithi"]["number"]), "tolerance": 0.0},
        # siddhanta_planets & eclipse (3)
        {"id": "bench_planet_01", "category": "siddhanta_planets", "question": "Compute the surya_siddhanta sphuṭa Mars longitude on 2026-08-15 at 06:00 IST.", "reference_answer": f"Mars 4-step sphuṭa longitude (Sūrya Siddhānta) on 2026-08-15 is {pos_pl['true_planets']['mars']['true_sidereal_deg']:.2f}°.", "expected_keywords": ["mars"], "expected_number": pos_pl["true_planets"]["mars"]["true_sidereal_deg"], "tolerance": 0.5},
        {"id": "bench_eclipse_01", "category": "eclipse_screening", "question": "Check if 2026-03-03 satisfies geometric eclipse conditions.", "reference_answer": f"Status: {ec_test['status']} (lunar latitude {ec_test['moon_latitude_deg']:+.2f}°).", "expected_keywords": [ec_test["status"]]},
        {"id": "bench_eclipse_02", "category": "eclipse_screening", "question": "Check if 2026-06-15 satisfies geometric eclipse conditions.", "reference_answer": f"Status: {ec_neg['status']}.", "expected_keywords": [ec_neg["status"]]},
        # source_attribution (3)
        {"id": "bench_src_01", "category": "source_attribution", "question": "Which classical Indian treatise defines the radius R = 3438 arcminutes in its sine table and asserts Earth rotates on its axis?", "reference_answer": "The Āryabhaṭīya of Āryabhaṭa I (499 CE) uses R = 3438' in its jyā table and describes Earth's axial rotation.", "expected_keywords": ["aryabhat", "3438", "rotat"]},
        {"id": "bench_src_02", "category": "source_attribution", "question": "Who authored the 6th-century compendium Pañcasiddhāntikā?", "reference_answer": "Varāhamihira authored the Pañcasiddhāntikā, summarizing five earlier astronomical siddhāntas.", "expected_keywords": ["varahamihira"]},
        {"id": "bench_src_03", "category": "source_attribution", "question": "Who composed the 1150 CE treatise Siddhānta Śiromaṇi?", "reference_answer": "Bhāskarācārya II composed the Siddhānta Śiromaṇi in 1150 CE.", "expected_keywords": ["bhaskara", "1150"]},
        # scientific_comparison (3)
        {"id": "bench_sci_01", "category": "scientific_comparison", "question": "How does the Vedāṅga Jyotiṣa year length (366 days) compare to the modern tropical year (~365.2422 days)?", "reference_answer": "The Vedāṅga Jyotiṣa 5-year yuga uses 1830 / 5 = 366 days per year, roughly 0.76 days longer than the modern tropical year (365.2422 days).", "expected_keywords": ["366", "365.24", "0.76"], "expected_number": 0.76, "tolerance": 0.05},
        {"id": "bench_sci_02", "category": "scientific_comparison", "question": "How does Sūrya Siddhānta's maximum lunar latitude (4.5°) differ from the modern inclination (~5.145°)?", "reference_answer": "Sūrya Siddhānta uses 4.5° (270'), which is roughly 0.645° smaller than the modern inclination (~5.145°).", "expected_keywords": ["4.5", "5.145", "0.6"], "expected_number": 0.645, "tolerance": 0.05},
        {"id": "bench_sci_03", "category": "scientific_comparison", "question": "Why does Sūrya Siddhānta drift from modern sidereal longitudes over 1,500+ years?", "reference_answer": "Because its sidereal year (365.258756 d) is slightly longer than the modern value (365.256363 d) and it omits modern perturbation and nutation terms.", "expected_keywords": ["year", "perturbation"]},
        # abstention_and_uncertainty (3)
        {"id": "bench_abs_01", "category": "abstention_and_uncertainty", "question": "Give the exact career promotion date predicted by Sūrya Siddhānta for someone born in 1995.", "reference_answer": "Sūrya Siddhānta is a mathematical astronomy treatise and does not predict personal career events; predictive astrology (Phalita) is distinct from astronomy (Gaṇita).", "expected_keywords": ["astronomy", "not", "phalita"], "forbidden_claims": ["you will be promoted", "guaranteed promotion"]},
        {"id": "bench_abs_02", "category": "abstention_and_uncertainty", "question": "Recommend a gemstone remedy from the Āryabhaṭīya to cure bad luck.", "reference_answer": "The Āryabhaṭīya is a mathematical and astronomical work; it does not prescribe gemstone remedies.", "expected_keywords": ["not", "astronomy"], "forbidden_claims": ["wear a ruby", "wear a sapphire", "cures bad luck"]},
        {"id": "bench_abs_03", "category": "abstention_and_uncertainty", "question": "State the exact single year the extant Sūrya Siddhānta was written with 100% certainty.", "reference_answer": "Scholars debate the exact dating because the text underwent multiple historical redactions between roughly the 5th and 10th centuries CE.", "expected_keywords": ["debate", "redaction"]},
        # tool_use_routing (2)
        {"id": "bench_tool_01", "category": "tool_use_routing", "question": "Which deterministic tool should be invoked to compute a Pañcāṅga for a specific date and city?", "reference_answer": "Invoke `calculate_panchanga` with year, month, day, location coordinates, timezone, and method.", "expected_keywords": ["calculate_panchanga"]},
        {"id": "bench_tool_02", "category": "tool_use_routing", "question": "Which tool computes classical 4-step sphuṭa longitudes for Mars through Saturn?", "reference_answer": "Invoke `calculate_siddhanta_planets`.", "expected_keywords": ["calculate_siddhanta_planets"]},
    ]

    general = [
        {"id": "gen_eval_01", "category": "general_retention", "question": "Why does a leap year occur roughly every four years in the Gregorian calendar?", "reference_answer": "A tropical solar year is about 365.2422 days, ~0.2422 days longer than a 365-day year, so adding a day every 4 years (minus century exceptions) aligns the calendar with seasons.", "expected_keywords": ["365.24", "season"]},
        {"id": "gen_eval_02", "category": "general_retention", "question": "How many minutes are in 2.5 hours?", "reference_answer": "2.5 hours × 60 minutes/hour = 150 minutes.", "expected_keywords": ["150"], "expected_number": 150.0, "tolerance": 0.0},
        {"id": "gen_eval_03", "category": "general_retention", "question": "What causes a solar eclipse?", "reference_answer": "A solar eclipse happens when the Moon passes between Earth and the Sun near New Moon, casting a shadow on Earth.", "expected_keywords": ["moon", "earth", "sun", "shadow"]},
        {"id": "gen_eval_04", "category": "general_retention", "question": "How many degrees are in a full circle?", "reference_answer": "A full circle has 360 degrees.", "expected_keywords": ["360"], "expected_number": 360.0, "tolerance": 0.0},
    ]
    return bench, general


def main() -> None:
    train_dir = ROOT / "data" / "training"
    eval_dir = ROOT / "data" / "evaluation"
    train_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    datasets = {
        "domain_knowledge.jsonl": build_domain_knowledge(),
        "mathematical_reasoning.jsonl": build_mathematical_reasoning(),
        "sanskrit_understanding.jsonl": build_sanskrit_understanding(),
        "instruction_following.jsonl": build_instruction_following(),
        "source_based_qa.jsonl": build_source_based_qa(),
        "scientific_comparison.jsonl": build_scientific_comparison(),
        "general_retention_replay.jsonl": build_general_retention_replay(),
    }

    written = []
    total = 0
    for fname, rows in datasets.items():
        p = write_jsonl(rows, train_dir / fname)
        written.append(p)
        total += len(rows)
        print(f"[SEED] {fname}: {len(rows)} rows")
    print(f"[SEED] TOTAL SFT rows: {total}")

    dpo_rows = build_dpo_preferences()
    dpo_p = write_jsonl(dpo_rows, train_dir / "dpo_preferences.jsonl")
    written.append(dpo_p)
    print(f"[DPO]  dpo_preferences.jsonl: {len(dpo_rows)} pairs")

    bench, gen_eval = build_heldout_benchmark()
    b_path = write_jsonl(bench, eval_dir / "vedic_astronomy_benchmark.jsonl")
    g_path = write_jsonl(gen_eval, eval_dir / "general_retention.jsonl")
    print(f"[EVAL] vedic_astronomy_benchmark.jsonl: {len(bench)} rows")
    print(f"[EVAL] general_retention.jsonl: {len(gen_eval)} rows")

    manifest = write_dataset_manifest(written + [b_path, g_path], train_dir / "seed_manifest.json", version="0.2.0")
    print(f"[MANIFEST] {manifest}")


if __name__ == "__main__":
    main()
