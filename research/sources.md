# Vedic Astronomy Primary & Digital Sources Research

> **Status note:** URLs, editions, and license summaries below were verified via web search on 2026-12-29. Local sandbox has no outbound network access, so automated downloads and Hugging Face dataset row inspections are designed to execute inside Google Colab (`notebooks/Vedic_Astronomy_LFM2_230M_Training.ipynb`).

## 1. Domain Distinction: Jyotiṣa Gaṇita vs. Phalita Jyotiṣa

Traditional Indian *Jyotiṣa* (*Vedāṅga*) historically encompasses three branches (*skandhas*):

1. **Siddhānta / Gaṇita (Mathematical Astronomy)** — **PRIMARY PROJECT SCOPE**: Planetary mean and true motions, eclipse prediction, spherical astronomy (*golādhyāya*), trigonometry (*jyā*, *koṭijyā*), calendar reckoning (*pañcāṅga*), intercalation (*adhika māsa*), precession (*ayana* / *ayanāṁśa*), and timekeeping.
2. **Saṁhitā (Mundane & Natural Observations)**: Eclipses, meteorology, architecture, omens, seasonal patterns. Only strictly astronomical portions (e.g., eclipse geometry, solstice/equinox notes, star lists) are in scope.
3. **Horā / Phalita (Predictive / Natal Astrology)**: Horoscopes, dashas, planetary dignities, predictive interpretations. **Out of scope** for astronomical accuracy; explicitly distinguished when users ask about them.

## 2. Core Classical Texts

| Text | Approx. Date | Primary Author / Recension | Key Astronomical Contributions | Public-Domain / Open Access Leads |
|---|---|---|---|---|
| **Vedāṅga Jyotiṣa** | c. 1200–700 BCE (text codification debated) | Lagadha (Ṛk & Yajus recensions) | 5-year *yuga* (62 synodic months, 67 sidereal lunar months, 1830 civil days), 27 nakṣatras, *tithi*, *parvan*, winter solstice (*uttarāyaṇa*) | Archive.org (R. Shama Sastry 1936; Kuppanna Sastry 1985 reference only) |
| **Pañcasiddhāntikā** | c. 505–550 CE | Varāhamihira | Compendium of 5 earlier siddhāntas (*Paitāmaha*, *Vāsiṣṭha*, *Romaka*, *Pauliśa*, old *Saura*) | Archive.org: Thibaut & Dvivedi (1889), `in.ernet.dli.2015.110157` (**PD**) |
| **Āryabhaṭīya** | 499 CE | Āryabhaṭa I | 4 *pādas* (121 verses), axial rotation of Earth, sine table (*jyā*, $R=3438'$), *mahāyuga* = 1,577,917,500 civil days, *kaṭapayādi*/alphabetic numeral notation | Archive.org: Clark (1930) (**verify jurisdiction**); GRETIL (T. Hayashi e-text, check TEI license) |
| **Sūrya Siddhānta** | c. 400–800 CE (extant recension ~8th–10th c.) | Anonymous (traditional attribution to Maya/Sūrya) | 14 chapters, *mahāyuga* = 1,577,917,828 civil days, *manda* & *śīghra* epicycles, eclipses, *mahāyuga* revolutions | Archive.org: Burgess (1860), `in.ernet.dli.2015.96668` (**PD**); Wikisource (**PD**) |
| **Brāhmasphuṭasiddhānta** | 628 CE | Brahmagupta | 24 chapters, rules for zero & negative numbers, cyclic quadrilaterals, planetary true longitudes, lunar parallax, eclipses | Archive.org: 1902 DLI scan (**verify**); 1966 4-vol edition (reference only) |
| **Siddhānta Śiromaṇi** | 1150 CE | Bhāskarācārya II | *Līlāvatī*, *Bījagaṇita*, *Gaṇitādhyāya*, *Golādhyāya*; instantaneous motion (*tātkālikī gati*), *sphuṭa* corrections | Wikisource: Bapu Deva Sastri & Wilkinson (1861) (**PD**) |

## 3. Verified Quantitative Constants (Cross-Checked)

- **Sūrya Siddhānta (Burgess 1860, Ch. I)**:
  - Mahāyuga solar years: `4,320,000`
  - Civil days (*sāvana dina*): `1,577,917,828`
  - Sidereal days: `1,582,237,828`
  - Revolutions per Mahāyuga: Sun `4,320,000`; Moon `57,753,336`; Mars `2,296,832`; Mercury (*śīghrocca*) `17,937,060`; Jupiter `364,220`; Venus (*śīghrocca*) `7,022,376`; Saturn `146,568`; Moon's apogee (*mandocca*) `488,203`; Moon's ascending node (*Rāhu*, retrograde) `232,238`.
  - Manda epicycle peripheries (Ch. II, vv. 34–35): Sun `14°` (even quad) / `13°40'` (odd quad); Moon `32°` (even) / `31°40'` (odd).
- **Āryabhaṭīya (Gītikāpāda)**:
  - Civil days: `1,577,917,500`; Earth rotations: `1,582,237,500`
  - Revolutions per Mahāyuga: Sun `4,320,000`; Moon `57,753,336`; Mars `2,296,824`; Mercury (*śīghrocca*) `17,937,020`; Jupiter `364,224`; Venus (*śīghrocca*) `7,022,388`; Saturn `146,564`.
- **Derived Identities (Sūrya Siddhānta)**:
  - Synodic months = `57,753,336 - 4,320,000 = 53,433,336`
  - Adhika (intercalary) months = `53,433,336 - 51,840,000 = 1,593,336`
  - Lunar days (tithis) = `53,433,336 × 30 = 1,603,000,080`
  - Omitted tithis (*avama*) = `1,603,000,080 - 1,577,917,828 = 25,082,252`

## 4. Open-Source Computational & Dataset Ecosystem

- **Code references**:
  - `kiranojhanp/surya-siddanta` — Public Domain Python implementation of Burgess (1858/1860).
  - `jyotisham/jyotisha` — MIT-licensed Python Pañcāṅga & traditional calendar toolkit.
  - `astrorigin/pyswisseph` — Optional high-precision Swiss Ephemeris wrapper (note: check AGPL/commercial licensing of Swiss Ephemeris before commercial deployment!).
- **Hugging Face datasets evaluated**:
  - `AmareshHebbar/jyotish-llm-sft` (Apache-2.0) — Heavy astrology focus; requires strict filtering.
  - `kalpesh77/marathi-jyotish-astronomy` (MIT/Apache-2.0 header discrepancy — verify) — Multilingual (mr/sa/en) mix of Jyotiṣa, astronomy, geometry, yantras.
  - `tirthdos/jyotisha-reference-dataset` — **No license declared** → excluded from auto-download.
