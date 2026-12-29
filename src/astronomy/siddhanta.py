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


def compute_siddhanta_positions(jd: float, model: str = "surya_siddhanta") -> dict[str, Any]:
    """Compute traditional mean and *manda*-corrected sidereal longitudes for a Julian Day."""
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
        "note": (
            "Traditional geocentric nirayaṇa (sidereal) calculation using Mahāyuga integers "
            "and manda epicycle correction. Planets beyond Sun/Moon report mean longitudes "
            "(śīghra correction for true geocentric planetary positions is omitted in this v0.1 engine)."
        ),
    }
