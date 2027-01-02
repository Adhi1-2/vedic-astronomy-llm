"""Classical Siddhāntic astronomy calculations (Sūrya Siddhānta & Āryabhaṭīya).

Implements exact Mahāyuga revolution arithmetic and classical *manda* epicycle
corrections strictly separated from modern observational ephemerides.
"""

from __future__ import annotations

import math
from typing import Any

from .calendar import kali_yuga_ahargana
from .constants import ARYABHATIYA, MODERN_REFERENCE, SURYA_SIDDHANTA


def _norm360(deg: float) -> float:
    return deg % 360.0


def get_model_constants(model: str = "surya_siddhanta") -> dict[str, Any]:
    key = model.lower().strip()
    if key in ("surya_siddhanta", "surya", "ss"):
        return SURYA_SIDDHANTA
    if key in ("aryabhatiya", "aryabhata", "ab"):
        return ARYABHATIYA
    raise ValueError(f"Unknown Siddhāntic model: {model!r}. Choose 'surya_siddhanta' or 'aryabhatiya'.")


def derived_mahayuga_identities(model: str = "surya_siddhanta") -> dict[str, Any]:
    """Compute exact derived orbital periods and calendar counts from Mahāyuga integers."""
    c = get_model_constants(model)
    days = c["civil_days"]
    revs = c["revolutions"]
    years = c["mahayuga_years"]

    synodic_months = revs["moon"] - revs["sun"]
    adhika_months = synodic_months - (years * 12)
    tithis = synodic_months * 30
    avama_days = tithis - days

    return {
        "model": c["name"],
        "source": c["source"],
        "mahayuga_years": years,
        "civil_days": days,
        "sidereal_days": c["sidereal_days"],
        "synodic_months": synodic_months,
        "adhika_months": adhika_months,
        "tithis": tithis,
        "avama_omitted_tithis": avama_days,
        "sidereal_year_days": round(days / revs["sun"], 6),
        "sidereal_month_days": round(days / revs["moon"], 6),
        "synodic_month_days": round(days / synodic_months, 6),
        "anomalistic_month_days": round(days / (revs["moon"] - revs["moon_apogee"]), 6),
        "draconic_month_days": round(days / (revs["moon"] + revs["moon_node_retro"]), 6),
        "comparison_modern_sidereal_year_diff_min": round(
            (days / revs["sun"] - MODERN_REFERENCE["sidereal_year_days"]) * 1440.0, 2
        ),
    }


def manda_correction_deg(mean_lon_deg: float, mandocca_deg: float, even_epi_deg: float, odd_epi_deg: float) -> float:
    """Compute classical *manda-phala* (equation of center) using variable epicycle.

    Per Sūrya Siddhānta Ch. II, vv. 34–39:
      kendra = mandocca - mean_lon
      periphery = even - (even - odd) * |sin(kendra)|
      sin(phala) = (periphery / 360) * sin(kendra)
      true_lon = mean_lon + phala   (with mandocca - mean_lon sign convention)
    """
    kendra_rad = math.radians(_norm360(mandocca_deg - mean_lon_deg))
    sin_k = math.sin(kendra_rad)
    periphery = even_epi_deg - (even_epi_deg - odd_epi_deg) * abs(sin_k)
    val = max(-1.0, min(1.0, (periphery / 360.0) * sin_k))
    return math.degrees(math.asin(val))


def sighra_correction_deg(planet_lon_deg: float, sighrocca_deg: float, even_epi_deg: float, odd_epi_deg: float) -> float:
    """Compute classical *śīghra-phala* (synodic/heliocentric-to-geocentric correction).

    Per Sūrya Siddhānta Ch. II, vv. 39–41:
      k = sighrocca - planet_lon
      periphery = even - (even - odd) * |sin(k)|
      r = periphery / 360
      tan(phala) = (r * sin(k)) / (1 + r * cos(k))
    """
    k_rad = math.radians(_norm360(sighrocca_deg - planet_lon_deg))
    sin_k = math.sin(k_rad)
    cos_k = math.cos(k_rad)
    periphery = even_epi_deg - (even_epi_deg - odd_epi_deg) * abs(sin_k)
    r = periphery / 360.0
    return math.degrees(math.atan2(r * sin_k, 1.0 + r * cos_k))


def lunar_latitude_deg(moon_lon_deg: float, rahu_lon_deg: float, max_lat_deg: float = 4.5) -> float:
    """Approximate lunar ecliptic latitude (*śara* / *vikṣepa*).

    Classical Sūrya Siddhānta uses max latitude 270' = 4.5°; modern IAU uses ~5.145°.
    """
    arg = math.radians(_norm360(moon_lon_deg - rahu_lon_deg))
    return math.degrees(math.asin(math.sin(math.radians(max_lat_deg)) * math.sin(arg)))


def _true_planet_four_step(
    mean_planet_deg: float,
    mandocca_deg: float,
    sighrocca_deg: float,
    manda_epi: tuple[float, float],
    sighra_epi: tuple[float, float],
) -> dict[str, float]:
    """Apply classical 4-step *sphuṭa* procedure (Sūrya Siddhānta Ch. II, vv. 43–45).

    1. Half śīghra correction -> p1
    2. Half manda correction  -> p2
    3. Full manda correction from p2 applied to original mean -> p3
    4. Full śīghra correction from p3 applied to p3 -> true geocentric longitude
    """
    s1 = sighra_correction_deg(mean_planet_deg, sighrocca_deg, sighra_epi[0], sighra_epi[1])
    p1 = _norm360(mean_planet_deg + 0.5 * s1)

    m1 = manda_correction_deg(p1, mandocca_deg, manda_epi[0], manda_epi[1])
    p2 = _norm360(p1 + 0.5 * m1)

    m2 = manda_correction_deg(p2, mandocca_deg, manda_epi[0], manda_epi[1])
    p3 = _norm360(mean_planet_deg + m2)

    s2 = sighra_correction_deg(p3, sighrocca_deg, sighra_epi[0], sighra_epi[1])
    true_lon = _norm360(p3 + s2)

    return {
        "mean_deg": round(_norm360(mean_planet_deg), 4),
        "sighrocca_deg": round(_norm360(sighrocca_deg), 4),
        "manda_phala_deg": round(m2, 4),
        "sighra_phala_deg": round(s2, 4),
        "true_sidereal_deg": round(true_lon, 4),
    }


def compute_siddhanta_positions(jd: float, model: str = "surya_siddhanta") -> dict[str, Any]:
    """Compute traditional mean and *sphuṭa* (true) sidereal longitudes for a Julian Day.

    Applies *manda* correction for Sun/Moon and classical 4-step *manda + śīghra*
    correction for Mars, Mercury, Jupiter, Venus, and Saturn (using Sūrya Siddhānta
    epicycle/mandocca tables when `model='aryabhatiya'` lacks per-planet constants).
    """
    c = get_model_constants(model)
    days = c["civil_days"]
    revs = c["revolutions"]
    ahargana = kali_yuga_ahargana(jd, c["kali_yuga_epoch_jd"])

    mean_lon: dict[str, float] = {}
    for body, rev_count in revs.items():
        if body == "moon_node_retro":
            base = c["epoch_mandocca_deg"]["rahu"]
            mean_lon["rahu"] = _norm360(base - (ahargana * rev_count / days) * 360.0)
        elif body == "moon_apogee":
            base = c["epoch_mandocca_deg"]["moon"]
            mean_lon["moon_apogee"] = _norm360(base + (ahargana * rev_count / days) * 360.0)
        else:
            mean_lon[body] = _norm360((ahargana * rev_count / days) * 360.0)

    # Sun mandocca (with Kalpa-scale slow drift if specified)
    sun_apogee_drift = 0.0
    if "apogee_rev_per_kalpa" in c and "sun" in c["apogee_rev_per_kalpa"]:
        kalpa_days = days * 1000.0
        sun_apogee_drift = (ahargana * c["apogee_rev_per_kalpa"]["sun"] / kalpa_days) * 360.0
    sun_mandocca = _norm360(c["epoch_mandocca_deg"]["sun"] + sun_apogee_drift)

    sun_even, sun_odd = c["manda_epicycles"]["sun"]
    moon_even, moon_odd = c["manda_epicycles"]["moon"]
    sun_manda = manda_correction_deg(mean_lon["sun"], sun_mandocca, sun_even, sun_odd)
    moon_manda = manda_correction_deg(mean_lon["moon"], mean_lon["moon_apogee"], moon_even, moon_odd)

    true_sun = _norm360(mean_lon["sun"] + sun_manda)
    true_moon = _norm360(mean_lon["moon"] + moon_manda)
    ketu = _norm360(mean_lon["rahu"] + 180.0)
    max_lat = float(c.get("moon_max_latitude_deg", SURYA_SIDDHANTA["moon_max_latitude_deg"]))
    moon_lat = lunar_latitude_deg(true_moon, mean_lon["rahu"], max_lat_deg=max_lat)

    # Classical 4-step sphuṭa longitudes for the 5 star-planets (tārāgrahas)
    # Fallback to Sūrya Siddhānta epicycle/mandocca tables for Āryabhaṭīya if missing.
    ss_ref = SURYA_SIDDHANTA
    manda_tbl = c.get("manda_epicycles", {})
    sighra_tbl = c.get("sighra_epicycles", ss_ref["sighra_epicycles"])
    mandocca_tbl = c.get("epoch_mandocca_deg", ss_ref["epoch_mandocca_deg"])

    planet_inputs = {
        "mars": (mean_lon["mars"], mean_lon["sun"]),
        "mercury": (mean_lon["sun"], mean_lon["mercury_sighra"]),
        "jupiter": (mean_lon["jupiter"], mean_lon["sun"]),
        "venus": (mean_lon["sun"], mean_lon["venus_sighra"]),
        "saturn": (mean_lon["saturn"], mean_lon["sun"]),
    }
    true_planets: dict[str, dict[str, float]] = {}
    for pname, (mp, sp) in planet_inputs.items():
        true_planets[pname] = _true_planet_four_step(
            mean_planet_deg=mp,
            mandocca_deg=float(mandocca_tbl.get(pname, ss_ref["epoch_mandocca_deg"][pname])),
            sighrocca_deg=sp,
            manda_epi=manda_tbl.get(pname, ss_ref["manda_epicycles"][pname]),
            sighra_epi=sighra_tbl.get(pname, ss_ref["sighra_epicycles"][pname]),
        )

    return {
        "method": model,
        "source": c["source"],
        "julian_day_ut": round(jd, 6),
        "ahargana": round(ahargana, 4),
        "sun_mean_sidereal_deg": round(mean_lon["sun"], 4),
        "sun_true_sidereal_deg": round(true_sun, 4),
        "sun_manda_phala_deg": round(sun_manda, 4),
        "sun_mandocca_deg": round(sun_mandocca, 4),
        "moon_mean_sidereal_deg": round(mean_lon["moon"], 4),
        "moon_true_sidereal_deg": round(true_moon, 4),
        "moon_manda_phala_deg": round(moon_manda, 4),
        "moon_latitude_deg": round(moon_lat, 4),
        "moon_apogee_deg": round(mean_lon["moon_apogee"], 4),
        "rahu_deg": round(mean_lon["rahu"], 4),
        "ketu_deg": round(ketu, 4),
        "mean_planets_deg": {
            "mars": round(mean_lon["mars"], 4),
            "mercury_sighra": round(mean_lon["mercury_sighra"], 4),
            "jupiter": round(mean_lon["jupiter"], 4),
            "venus_sighra": round(mean_lon["venus_sighra"], 4),
            "saturn": round(mean_lon["saturn"], 4),
        },
        "true_planets": true_planets,
        "note": (
            "Traditional geocentric nirayaṇa (sidereal) calculation using Mahāyuga integers, "
            "manda epicycle correction (Sun/Moon), and classical 4-step manda+śīghra correction "
            "(Mars, Mercury, Jupiter, Venus, Saturn) with lunar ecliptic latitude (vikṣepa). "
            "Note: Āryabhaṭīya falls back to Sūrya Siddhānta planetary epicycle/mandocca tables."
        ),
    }
