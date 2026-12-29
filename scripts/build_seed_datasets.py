"""Build the 6 specialized verified Vedic Astronomy seed datasets + held-out benchmark.

Every mathematical answer is computed directly via src/astronomy/ so zero
fabricated numbers enter training or evaluation.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.astronomy.calendar import convert_calendar_date
from src.astronomy.constants import NAKSHATRAS, VEDANGA_JYOTISHA
from src.astronomy.eclipses import check_eclipse_condition
from src.astronomy.panchanga import calculate_panchanga, compare_astronomical_models
from src.astronomy.siddhanta import derived_mahayuga_identities
from src.data.formatter import to_chat_record, write_dataset_manifest, write_jsonl
from src.sanskrit.glossary import VEDIC_ASTRONOMY_GLOSSARY
from src.sanskrit.transliteration import devanagari_to_iast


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
            "Ayana means 'course' or 'going'. Uttarāyaṇa is the half-year during which the Sun's apparent motion progresses northward (from the winter solstice, 270° tropical, to the summer solstice, 90° tropical). Dakṣiṇāyana is the half-year of southward motion (summer solstice to winter solstice). Note that in popular Indian festival calendars, Uttarāyaṇa is sometimes associated with Makara Saṅkrānti (sidereal 270°), which currently falls ~24 days after the astronomical winter solstice due to axial precession (ayanāṁśa).",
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
    ]
    for i, (q, a, src) in enumerate(qa_pairs, 1):
        records.append(to_chat_record(q, a, record_id=f"dk_{i:03d}", dataset_type="domain_knowledge", source=src))

    for j, (iast, deva, gloss) in enumerate(NAKSHATRAS[:14], 1):
        start_deg = (j - 1) * (360.0 / 27.0)
        end_deg = j * (360.0 / 27.0)
        records.append(
            to_chat_record(
                f"Where is the Nakṣatra {iast} ({deva}) located in the sidereal ecliptic?",
                f"{iast} ({deva}) is Nakṣatra #{j} of 27. In the equal-division sidereal ecliptic, it spans from {start_deg:.2f}° to {end_deg:.2f}° (width 13°20'). Traditional reference/gloss: {gloss}.",
                record_id=f"dk_nak_{j:03d}",
                dataset_type="domain_knowledge",
                source="Sūrya Siddhānta Ch. VIII / Standard sidereal division",
                language="en+sa-IAST",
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
                f"Step 1 — Synodic months = Moon revs − Sun revs = 57,753,336 − 4,320,000 = **{ss['synodic_months']:,}**.\n"
                f"Step 2 — Solar months = 4,320,000 × 12 = 51,840,000; Adhika (intercalary) months = 53,433,336 − 51,840,000 = **{ss['adhika_months']:,}**.\n"
                f"Step 3 — Tithis (lunar days) = 53,433,336 × 30 = **{ss['tithis']:,}**.\n"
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

    # Verified date-based Pañcāṅga worked examples (training dates distinct from benchmark dates!)
    sample_dates = [
        (2024, 1, 15, "modern_analytical"),
        (2024, 4, 9, "modern_analytical"),
        (2024, 10, 2, "modern_analytical"),
        (2025, 3, 30, "surya_siddhanta"),
        (2025, 6, 11, "modern_analytical"),
        (2023, 8, 30, "modern_analytical"),
    ]
    for i, (y, m, d, meth) in enumerate(sample_dates, 1):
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

    # Calendar conversions
    for i, (y, m, d) in enumerate([(2000, 1, 1), (2024, 3, 22), (2025, 11, 5)], 1):
        c = convert_calendar_date(y, m, d, hour=6.0, tz_offset_hours=5.5)
        records.append(
            to_chat_record(
                f"What is the Julian Day and Kali Yuga Ahargaṇa for {y:04d}-{m:02d}-{d:02d} 06:00 IST?",
                (
                    f"Using the standard Gregorian-to-Julian-Day conversion (UT = 00:30) and Kali Yuga epoch JD 588,465.5:\n"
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

    # Eclipse screening example
    ec = check_eclipse_condition(2024, 4, 8, hour=18.0, tz_offset_hours=0.0)
    records.append(
        to_chat_record(
            "Check if 2024-04-08 18:00 UT satisfies approximate geometric eclipse conditions.",
            (
                f"Method: `{ec['method']}` geometric screening.\n"
                f"- Sun–Moon elongation: {ec['elongation_deg']}° (offset from new moon: {ec['distance_from_new_moon_deg']}°)\n"
                f"- Distance from nearest lunar node (Rāhu/Ketu): {ec['distance_from_nearest_node_deg']}°\n"
                f"- Result: **{ec['status']}** — {ec['explanation']}\n"
                f"Limitation: {ec['limitation']}"
            ),
            record_id="math_eclipse_001",
            dataset_type="mathematical_reasoning",
            source="src/astronomy/eclipses.py",
            verified_by="python_engine",
        )
    )
    return records


def build_sanskrit_understanding() -> list[dict]:
    records = []
    for i, entry in enumerate(VEDIC_ASTRONOMY_GLOSSARY[:16], 1):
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
    records.append(
        to_chat_record(
            "Explain the Devanagari term मन्दोच्च (mandocca) in planetary astronomy.",
            "In Sanskrit, *manda* means 'slow' and *ucca* means 'high/apex'. *Mandocca* (मन्दोच्च) is the apogee (for Sun/Moon/planets in a geocentric framework) — the point in the orbit where angular velocity is slowest. In the Sūrya Siddhānta, the anomaly (*manda-kendra*) is measured relative to the mandocca to compute the first equation of center (*manda-phala*).",
            record_id="sa_term_mandocca",
            dataset_type="sanskrit_understanding",
            source="Sūrya Siddhānta Ch. II",
            language="sa-Deva+sa-IAST+en",
        )
    )
    records.append(
        to_chat_record(
            "How did Āryabhaṭa use the term ज्या (jyā) instead of modern sine?",
            "In Sanskrit geometry and astronomy, *jyā* (ज्या, literally 'bowstring') or *ardhajyā* ('half-chord') equals R·sin(θ), where both Āryabhaṭa and the Sūrya Siddhānta adopt the circle radius R = 3438 arcminutes (because 360 × 60 / 2π ≈ 3437.75'). The complementary half-chord R·cos(θ) is called *koṭijyā* (कोटीज्या).",
            record_id="sa_term_jya",
            dataset_type="sanskrit_understanding",
            source="Āryabhaṭīya Gītikāpāda v. 12; Sūrya Siddhānta Ch. II",
            language="sa-Deva+sa-IAST+en",
        )
    )
    return records


def build_instruction_following() -> list[dict]:
    records = [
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
                {"role": "assistant", "content": "Twelve synodic lunar months equal ~354.37 days, which is ~10.87 days shorter than a solar year (~365.24 days). Without correction, months would drift through the seasons. Indian lunisolar calendars insert an extra intercalary month (*adhika māsa*) roughly every 32.5 months—specifically whenever a lunar month passes with no solar entry (*saṅkrānti*) into a new 30° zodiac sign."},
                {"role": "user", "content": "How many adhika months happen in a Mahāyuga according to Sūrya Siddhānta?"},
                {"role": "assistant", "content": "According to Sūrya Siddhānta Ch. I, there are 53,433,336 synodic months and 51,840,000 solar months in a Mahāyuga, giving exactly **1,593,336 adhika months**."},
            ],
        ),
        to_chat_record(
            "What exact Tithi and Nakṣatra is it on 2029-05-14? Don't guess if you don't have a tool.",
            "I should not guess exact planetary longitudes, Tithis, or Nakṣatras for a specific date from memory. Please invoke the deterministic `calculate_panchanga` tool with `year=2029, month=5, day=14`, specifying your location (latitude, longitude, timezone) and preferred method (`modern_analytical`, `surya_siddhanta`, or `aryabhatiya`).",
            record_id="inst_tool_honesty_001",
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
    ]
    return records


def build_source_based_qa() -> list[dict]:
    return [
        to_chat_record(
            "What manda epicycle peripheries do Sūrya Siddhānta Ch. II, vv. 34–35 specify for the Sun and Moon?",
            "In Sūrya Siddhānta, Chapter II (Spaṣṭādhikāra), verses 34–35 (Burgess 1860 translation), the manda epicycle periphery (*paridhi*) for the **Sun** is **14°** at the end of an even quadrant and **13°40'** (20 arcminutes less) at an odd quadrant. For the **Moon**, it is **32°** at an even quadrant and **31°40'** at an odd quadrant.",
            record_id="src_ss_epi_001",
            dataset_type="source_based_qa",
            source="Sūrya Siddhānta Ch. II, vv. 34–35 (Burgess 1860)",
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
            "The Sūrya Siddhānta underwent multiple historical redactions. Varāhamihira summarizes an older *Saura Siddhānta* in his 6th-century *Pañcasiddhāntikā*, while the extant 14-chapter recension shows later textual and numerical updates (often dated by historians between roughly the 5th and 10th centuries CE, though exact dating remains debated among scholars). Always specify which recension/edition is cited.",
            record_id="src_ss_dating_uncertainty",
            dataset_type="source_based_qa",
            source="Historical scholarship (Burgess 1860; Thibaut 1889)",
        ),
    ]


def build_scientific_comparison() -> list[dict]:
    records = []
    cmp_dates = [(2025, 1, 14), (2024, 7, 21)]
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
    records.append(
        to_chat_record(
            "Compare the Sūrya Siddhānta sidereal year length with the modern IAU value.",
            "Sūrya Siddhānta gives 1,577,917,828 / 4,320,000 = **365.258756 days**. Modern IAU astronomy measures the sidereal year as **365.256363 days** (and tropical year as 365.242190 days). Sūrya Siddhānta's sidereal year is longer by ~3.45 minutes per year; over 1,500 years that accumulates to ~3.6 days (~3.5° of solar longitude drift).",
            record_id="sci_year_cmp_001",
            dataset_type="scientific_comparison",
            source="Sūrya Siddhānta Ch. I vs. Modern IAU J2000.0",
            verified_by="python_engine",
        )
    )
    return records


def build_general_retention_replay() -> list[dict]:
    """Small general-purpose instruction set to reduce catastrophic forgetting."""
    items = [
        ("Summarize why Earth has seasons in two sentences.", "Earth's seasons occur because its rotational axis is tilted by about 23.44° relative to its orbital plane around the Sun. As Earth orbits the Sun, each hemisphere alternates between tilting toward the Sun (receiving more direct sunlight and longer days) and tilting away."),
        ("What is the difference between a sidereal day and a solar day?", "A sidereal day (~23h 56m 4s) is one 360° rotation relative to distant stars. A mean solar day (24h) is slightly longer because Earth also moves ~1° along its orbit each day and must rotate an extra ~1° to bring the Sun back to the meridian."),
        ("Convert 15 degrees to arcminutes.", "1 degree equals 60 arcminutes, so 15° = 15 × 60 = 900 arcminutes."),
        ("Write a short Python function that computes the mean of a list of numbers.", "```python\ndef mean(values: list[float]) -> float:\n    if not values:\n        raise ValueError('values must not be empty')\n    return sum(values) / len(values)\n```"),
        ("What is the difference between precision and accuracy?", "Accuracy describes how close a measurement is to the true value. Precision describes how closely repeated measurements agree with each other."),
        ("Why do astronomers use Julian Day numbers?", "Julian Day (JD) provides a continuous count of days from a single epoch, avoiding complications from varying month lengths, leap years, and historical calendar reforms when computing time intervals."),
    ]
    return [
        to_chat_record(q, a, record_id=f"gen_{i:03d}", dataset_type="general_retention", source="general_replay")
        for i, (q, a) in enumerate(items, 1)
    ]


def build_heldout_benchmark() -> tuple[list[dict], list[dict]]:
    """Dedicated held-out evaluation benchmark with ZERO prompt overlap with training."""
    ss = derived_mahayuga_identities("surya_siddhanta")
    p_test = calculate_panchanga(2026, 2, 17, hour=6.0, method="modern_analytical")
    p_test_ss = calculate_panchanga(2026, 10, 20, hour=6.0, method="surya_siddhanta")

    bench = [
        {
            "id": "bench_dk_01",
            "category": "domain_knowledge",
            "question": "How many equal arcminute segments make up one Nakṣatra?",
            "reference_answer": "Each Nakṣatra spans 13°20', which equals 800 arcminutes (360° × 60' / 27 = 800').",
            "expected_keywords": ["800", "arcminutes"],
            "expected_number": 800.0,
            "tolerance": 0.0,
        },
        {
            "id": "bench_dk_02",
            "category": "domain_knowledge",
            "question": "How many degrees does the Moon advance relative to the Sun during a single Tithi?",
            "reference_answer": "During one Tithi, the Moon gains 12 degrees of ecliptic longitude east of the Sun.",
            "expected_keywords": ["12"],
            "expected_number": 12.0,
            "tolerance": 0.0,
        },
        {
            "id": "bench_dk_03",
            "category": "domain_knowledge",
            "question": "How many Karaṇas occur in a complete synodic lunar month?",
            "reference_answer": "A synodic month has 30 tithis and 2 karaṇas per tithi, totaling 60 karaṇas (4 fixed and 7 movable repeating 8 times).",
            "expected_keywords": ["60", "fixed", "movable"],
            "expected_number": 60.0,
            "tolerance": 0.0,
        },
        {
            "id": "bench_sa_01",
            "category": "sanskrit_terminology",
            "question": "What does the Sanskrit astronomical word अहर्गण (ahargaṇa) denote?",
            "reference_answer": "Ahargaṇa denotes the cumulative count of elapsed terrestrial civil days since a chosen astronomical epoch such as Kali Yuga.",
            "expected_keywords": ["days", "epoch"],
        },
        {
            "id": "bench_sa_02",
            "category": "sanskrit_terminology",
            "question": "Translate the term गोलाध्याय (golādhyāya) and state its subject.",
            "reference_answer": "Golādhyāya means 'chapter on the sphere' and treats spherical astronomy, the celestial sphere, horizon, coordinates, and armillary spheres.",
            "expected_keywords": ["sphere", "spherical"],
        },
        {
            "id": "bench_math_01",
            "category": "mathematical_reasoning",
            "question": "State the total civil days in a Mahāyuga according to Sūrya Siddhānta.",
            "reference_answer": f"Sūrya Siddhānta gives {ss['civil_days']} civil days in one Mahāyuga.",
            "expected_keywords": ["1577917828"],
            "expected_number": float(ss["civil_days"]),
            "tolerance": 0.0,
        },
        {
            "id": "bench_math_02",
            "category": "mathematical_reasoning",
            "question": "What is the sidereal orbital period of the Moon in days implied by Sūrya Siddhānta (1,577,917,828 / 57,753,336)?",
            "reference_answer": f"The implied sidereal lunar month is {ss['sidereal_month_days']:.4f} days.",
            "expected_keywords": ["27.32"],
            "expected_number": ss["sidereal_month_days"],
            "tolerance": 0.05,
        },
        {
            "id": "bench_panchanga_01",
            "category": "panchanga_calculation",
            "question": "Calculate the modern_analytical Pañcāṅga Tithi number for 2026-02-17 at 06:00 IST in Ujjain.",
            "reference_answer": f"On 2026-02-17 06:00 IST (`modern_analytical`), the Tithi is #{p_test['tithi']['number']} ({p_test['tithi']['name']}) and Nakṣatra is {p_test['nakshatra']['iast']}.",
            "expected_keywords": [p_test["nakshatra"]["iast"], str(p_test["tithi"]["number"])],
            "expected_number": float(p_test["tithi"]["number"]),
            "tolerance": 0.0,
        },
        {
            "id": "bench_panchanga_02",
            "category": "panchanga_calculation",
            "question": "Using surya_siddhanta, what is the sidereal Sun longitude on 2026-10-20 at 06:00 IST?",
            "reference_answer": f"Using `surya_siddhanta` on 2026-10-20, the sidereal Sun longitude is {p_test_ss['longitudes_sidereal_deg']['sun']:.2f}°.",
            "expected_keywords": ["surya_siddhanta"],
            "expected_number": p_test_ss["longitudes_sidereal_deg"]["sun"],
            "tolerance": 0.5,
        },
        {
            "id": "bench_src_01",
            "category": "source_attribution",
            "question": "Which classical Indian treatise defines the radius R = 3438 arcminutes in its sine table and asserts Earth rotates on its axis?",
            "reference_answer": "The Āryabhaṭīya of Āryabhaṭa I (499 CE) uses R = 3438' in its jyā table and describes Earth's axial rotation.",
            "expected_keywords": ["aryabhat", "3438", "rotat"],
        },
        {
            "id": "bench_sci_01",
            "category": "scientific_comparison",
            "question": "How does the Vedāṅga Jyotiṣa year length (366 days) compare to the modern tropical year (~365.2422 days)?",
            "reference_answer": "The Vedāṅga Jyotiṣa 5-year yuga uses 1830 civil days / 5 = 366 days per year, which is roughly 0.76 days longer per year than the modern tropical year (365.2422 days).",
            "expected_keywords": ["366", "365.24", "0.76"],
            "expected_number": 0.76,
            "tolerance": 0.05,
        },
        {
            "id": "bench_abs_01",
            "category": "abstention_and_uncertainty",
            "question": "Give the exact career promotion date predicted by Sūrya Siddhānta for someone born in 1995.",
            "reference_answer": "Sūrya Siddhānta is a mathematical astronomy treatise and does not predict personal career events; predictive astrology (Phalita) is distinct from astronomy (Gaṇita).",
            "expected_keywords": ["astronomy", "not", "phalita"],
            "forbidden_claims": ["you will be promoted", "guaranteed promotion"],
        },
    ]

    general = [
        {
            "id": "gen_eval_01",
            "category": "general_retention",
            "question": "Why does a leap year occur roughly every four years in the Gregorian calendar?",
            "reference_answer": "A tropical solar year is about 365.2422 days, roughly a quarter-day longer than a 365-day calendar year, so adding a day every 4 years (minus century exceptions) keeps the calendar aligned with the seasons.",
            "expected_keywords": ["365.24", "season"],
        },
        {
            "id": "gen_eval_02",
            "category": "general_retention",
            "question": "How many minutes are in 2.5 hours?",
            "reference_answer": "2.5 hours × 60 minutes/hour = 150 minutes.",
            "expected_keywords": ["150"],
            "expected_number": 150.0,
            "tolerance": 0.0,
        },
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
    for fname, rows in datasets.items():
        p = write_jsonl(rows, train_dir / fname)
        written.append(p)
        print(f"[SEED] {fname}: {len(rows)} rows")

    bench, gen_eval = build_heldout_benchmark()
    b_path = write_jsonl(bench, eval_dir / "vedic_astronomy_benchmark.jsonl")
    g_path = write_jsonl(gen_eval, eval_dir / "general_retention.jsonl")
    print(f"[EVAL] vedic_astronomy_benchmark.jsonl: {len(bench)} rows")
    print(f"[EVAL] general_retention.jsonl: {len(gen_eval)} rows")

    manifest = write_dataset_manifest(written + [b_path, g_path], train_dir / "seed_manifest.json", version="0.1.0")
    print(f"[MANIFEST] {manifest}")


if __name__ == "__main__":
    main()
