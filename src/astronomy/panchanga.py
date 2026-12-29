"""Pañcāṅga calculator (Tithi, Vāra, Nakṣatra, Yoga, Karaṇa) & cross-model comparison."""

from __future__ import annotations

from typing import Any

from .calendar import ayana_from_solar_longitude, gregorian_to_jd, ritu_from_solar_longitude, vara_from_jd
from .constants import (
    FIXED_KARANAS,
    KRISHNA_LAST_TITHI,
    MOVABLE_KARANAS,
    NAKSHATRAS,
    RASHIS,
    TITHI_NAMES,
    YOGAS,
)
from .modern_approx import approx_sunrise_sunset_local, compute_modern_positions
from .siddhanta import compute_siddhanta_positions


def _angular_diff(a: float, b: float) -> float:
    """Signed shortest angular difference (a - b) in [-180, 180]."""
    return (a - b + 180.0) % 360.0 - 180.0


def elements_from_longitudes(sun_sid_deg: float, moon_sid_deg: float) -> dict[str, Any]:
    """Compute the 4 angle-based Pañcāṅga limbs from sidereal Sun & Moon longitudes."""
    elongation = (moon_sid_deg - sun_sid_deg) % 360.0
    tithi_idx = int(elongation // 12.0)  # 0..29
    tithi_num = tithi_idx + 1
    paksha = "Śukla" if tithi_idx < 15 else "Kṛṣṇa"
    if tithi_idx < 15:
        tithi_name = TITHI_NAMES[tithi_idx]
    elif tithi_idx == 29:
        tithi_name = KRISHNA_LAST_TITHI
    else:
        tithi_name = TITHI_NAMES[tithi_idx - 15]
    tithi_elapsed_pct = round(((elongation % 12.0) / 12.0) * 100.0, 2)

    nak_span = 360.0 / 27.0  # 13°20'
    nak_idx = int((moon_sid_deg % 360.0) // nak_span)
    nak_iast, nak_deva, nak_gloss = NAKSHATRAS[nak_idx]
    nak_pada = int(((moon_sid_deg % nak_span) // (nak_span / 4.0))) + 1
    nak_elapsed_pct = round((((moon_sid_deg % nak_span) / nak_span) * 100.0), 2)

    yoga_sum = (sun_sid_deg + moon_sid_deg) % 360.0
    yoga_idx = int(yoga_sum // nak_span)
    yoga_name = YOGAS[yoga_idx]

    half_tithi_idx = int(elongation // 6.0)  # 0..59
    if half_tithi_idx in FIXED_KARANAS:
        karana_name = FIXED_KARANAS[half_tithi_idx]
        karana_type = "sthira (fixed)"
    else:
        karana_name = MOVABLE_KARANAS[(half_tithi_idx - 1) % 7]
        karana_type = "cara (movable)"

    moon_rashi_idx = int((moon_sid_deg % 360.0) // 30.0)
    sun_rashi_idx = int((sun_sid_deg % 360.0) // 30.0)

    return {
        "elongation_deg": round(elongation, 4),
        "tithi": {
            "number": tithi_num,
            "paksha": paksha,
            "name": f"{paksha} {tithi_name}",
            "elapsed_percent": tithi_elapsed_pct,
        },
        "nakshatra": {
            "number": nak_idx + 1,
            "iast": nak_iast,
            "devanagari": nak_deva,
            "gloss": nak_gloss,
            "pada": nak_pada,
            "elapsed_percent": nak_elapsed_pct,
        },
        "yoga": {"number": yoga_idx + 1, "name": yoga_name},
        "karana": {"index": half_tithi_idx + 1, "name": karana_name, "type": karana_type},
        "moon_rashi": {
            "iast": RASHIS[moon_rashi_idx][0],
            "devanagari": RASHIS[moon_rashi_idx][1],
            "english": RASHIS[moon_rashi_idx][2],
        },
        "sun_rashi": {
            "iast": RASHIS[sun_rashi_idx][0],
            "devanagari": RASHIS[sun_rashi_idx][1],
            "english": RASHIS[sun_rashi_idx][2],
        },
    }


def calculate_panchanga(
    year: int,
    month: int,
    day: int,
    hour: float | None = None,
    latitude_deg: float = 23.1765,     # Ujjain (traditional Indian prime meridian)
    longitude_deg: float = 75.7885,
    tz_offset_hours: float = 5.5,      # IST
    method: str = "modern_analytical",
) -> dict[str, Any]:
    """Calculate Pañcāṅga for a date, location, and explicit calculation system."""
    sun_times = approx_sunrise_sunset_local(year, month, day, latitude_deg, longitude_deg, tz_offset_hours)
    eval_hour = hour
    if eval_hour is None:
        eval_hour = float(sun_times.get("sunrise_hour_local") or 6.0)

    jd_ut = gregorian_to_jd(year, month, day, eval_hour, tz_offset_hours)
    local_jd = gregorian_to_jd(year, month, day, eval_hour, 0.0)
    vara = vara_from_jd(local_jd)

    method_key = method.lower().strip()
    if method_key in ("modern_analytical", "modern", "drik"):
        pos = compute_modern_positions(jd_ut)
        sun_sid = pos["sun_sidereal_deg"]
        moon_sid = pos["moon_sidereal_deg"]
        sun_trop = pos["sun_tropical_deg"]
        meta = {
            "system": pos["method"],
            "backend": pos["backend"],
            "ayanamsha_deg": pos["ayanamsha_deg"],
        }
    elif method_key in ("surya_siddhanta", "aryabhatiya"):
        pos = compute_siddhanta_positions(jd_ut, model=method_key)
        sun_sid = pos["sun_true_sidereal_deg"]
        moon_sid = pos["moon_true_sidereal_deg"]
        sun_trop = None
        meta = {
            "system": pos["method"],
            "source": pos["source"],
            "ahargana": pos["ahargana"],
        }
    else:
        raise ValueError(f"Unsupported method {method!r}. Use 'modern_analytical', 'surya_siddhanta', or 'aryabhatiya'.")

    limbs = elements_from_longitudes(sun_sid, moon_sid)
    ayana = ayana_from_solar_longitude(sun_trop if sun_trop is not None else sun_sid, "tropical" if sun_trop is not None else "sidereal")
    ritu = ritu_from_solar_longitude(sun_trop if sun_trop is not None else sun_sid, "tropical" if sun_trop is not None else "sidereal")

    return {
        "query": {
            "date": f"{year:04d}-{month:02d}-{day:02d}",
            "local_hour": round(eval_hour, 4),
            "tz_offset_hours": tz_offset_hours,
            "latitude_deg": latitude_deg,
            "longitude_deg": longitude_deg,
            "julian_day_ut": round(jd_ut, 6),
        },
        "method_metadata": meta,
        "sun_times_approx": sun_times,
        "longitudes_sidereal_deg": {"sun": sun_sid, "moon": moon_sid},
        "vara": vara,
        "ayana": ayana,
        "ritu": ritu,
        **limbs,
        "disclaimer": (
            "Computed deterministically. Modern analytical values differ slightly from full JPL DE440/Swiss Ephemeris "
            "(~0.1° Moon). Traditional Siddhāntic values intentionally follow historical Mahāyuga parameters without modern corrections."
        ),
    }


def compare_astronomical_models(
    year: int,
    month: int,
    day: int,
    hour: float = 6.0,
    tz_offset_hours: float = 5.5,
) -> dict[str, Any]:
    """Compare Modern Analytical (Lahiri), Sūrya Siddhānta, and Āryabhaṭīya side by side."""
    modern = calculate_panchanga(year, month, day, hour=hour, tz_offset_hours=tz_offset_hours, method="modern_analytical")
    surya = calculate_panchanga(year, month, day, hour=hour, tz_offset_hours=tz_offset_hours, method="surya_siddhanta")
    arya = calculate_panchanga(year, month, day, hour=hour, tz_offset_hours=tz_offset_hours, method="aryabhatiya")

    return {
        "date": f"{year:04d}-{month:02d}-{day:02d} {hour:05.2f} (UTC{tz_offset_hours:+.1f})",
        "modern_analytical": {
            "sun_sidereal_deg": modern["longitudes_sidereal_deg"]["sun"],
            "moon_sidereal_deg": modern["longitudes_sidereal_deg"]["moon"],
            "tithi": modern["tithi"]["name"],
            "nakshatra": modern["nakshatra"]["iast"],
        },
        "surya_siddhanta": {
            "sun_sidereal_deg": surya["longitudes_sidereal_deg"]["sun"],
            "moon_sidereal_deg": surya["longitudes_sidereal_deg"]["moon"],
            "tithi": surya["tithi"]["name"],
            "nakshatra": surya["nakshatra"]["iast"],
            "diff_sun_vs_modern_deg": round(_angular_diff(surya["longitudes_sidereal_deg"]["sun"], modern["longitudes_sidereal_deg"]["sun"]), 4),
            "diff_moon_vs_modern_deg": round(_angular_diff(surya["longitudes_sidereal_deg"]["moon"], modern["longitudes_sidereal_deg"]["moon"]), 4),
        },
        "aryabhatiya": {
            "sun_sidereal_deg": arya["longitudes_sidereal_deg"]["sun"],
            "moon_sidereal_deg": arya["longitudes_sidereal_deg"]["moon"],
            "tithi": arya["tithi"]["name"],
            "nakshatra": arya["nakshatra"]["iast"],
            "diff_sun_vs_modern_deg": round(_angular_diff(arya["longitudes_sidereal_deg"]["sun"], modern["longitudes_sidereal_deg"]["sun"]), 4),
            "diff_moon_vs_modern_deg": round(_angular_diff(arya["longitudes_sidereal_deg"]["moon"], modern["longitudes_sidereal_deg"]["moon"]), 4),
        },
        "why_they_differ": (
            "Over ~1500+ years since classical epoch adjustments, small differences in sidereal year length "
            "(Sūrya Siddhānta: 365.258756 d vs. modern: 365.256363 d), absence of modern perturbation/nutation terms, "
            "and lunar nodal/apogee rates accumulate into noticeable degree offsets."
        ),
    }
