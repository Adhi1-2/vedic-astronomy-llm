"""Modern analytical ephemeris (Meeus/VSOP87-derived) with optional Swiss Ephemeris hook.

Zero AGPL/external dependencies in default mode. Clearly tagged as modern
observational approximation for comparison against classical Siddhāntic systems.
"""

from __future__ import annotations

import math
from typing import Any

from .constants import MODERN_REFERENCE


def _norm360(deg: float) -> float:
    return deg % 360.0


def approx_lahiri_ayanamsha(jd: float) -> float:
    """Linear Chitra Pakṣa (Lahiri-style) ayanāṁśa approximation from J2000.0."""
    years_since_j2000 = (jd - MODERN_REFERENCE["j2000_jd"]) / 365.25
    rate_deg_per_yr = MODERN_REFERENCE["precession_arcsec_per_year"] / 3600.0
    return MODERN_REFERENCE["lahiri_ayanamsha_j2000_deg"] + years_since_j2000 * rate_deg_per_yr


def _sun_tropical_lon_meeus(jd: float) -> float:
    """Apparent tropical longitude of the Sun (Meeus Ch. 25, ~0.01° accuracy)."""
    t = (jd - MODERN_REFERENCE["j2000_jd"]) / 36525.0
    l0 = 280.46646 + 36000.76983 * t + 0.0003032 * (t**2)
    m = 357.52911 + 35999.05029 * t - 0.0001537 * (t**2)
    m_rad = math.radians(m)
    c = (
        (1.914602 - 0.004817 * t - 0.000014 * (t**2)) * math.sin(m_rad)
        + (0.019993 - 0.000101 * t) * math.sin(2 * m_rad)
        + 0.000289 * math.sin(3 * m_rad)
    )
    true_lon = l0 + c
    omega = 125.04 - 1934.136 * t
    apparent = true_lon - 0.00569 - 0.00478 * math.sin(math.radians(omega))
    return _norm360(apparent)


def _moon_tropical_lon_meeus(jd: float) -> tuple[float, float]:
    """Tropical longitude of the Moon & ascending node (Meeus Ch. 47 truncated series, ~0.1–0.2° accuracy)."""
    t = (jd - MODERN_REFERENCE["j2000_jd"]) / 36525.0
    lp = 218.3164477 + 481267.88123421 * t - 0.0015786 * (t**2)
    d = 297.8501921 + 445267.1114034 * t - 0.0018819 * (t**2)
    m = 357.5291092 + 35999.0502909 * t - 0.0001536 * (t**2)
    mp = 134.9633964 + 477198.8675055 * t + 0.0087414 * (t**2)
    f = 93.2720950 + 483202.0175233 * t - 0.0036539 * (t**2)
    omega = 125.04452 - 1934.136261 * t + 0.0020708 * (t**2)

    dr = math.radians(d)
    mr = math.radians(m)
    mpr = math.radians(mp)
    fr = math.radians(f)

    # Major periodic terms in degrees (converted from Meeus 1e-6 deg coefficients)
    sum_l = (
        6.288774 * math.sin(mpr)
        + 1.274027 * math.sin(2 * dr - mpr)
        + 0.658314 * math.sin(2 * dr)
        + 0.213618 * math.sin(2 * mpr)
        - 0.185116 * math.sin(mr)
        - 0.114332 * math.sin(2 * fr)
        + 0.058793 * math.sin(2 * dr - 2 * mpr)
        + 0.057066 * math.sin(2 * dr - mr - mpr)
        + 0.053322 * math.sin(2 * dr + mpr)
        + 0.045758 * math.sin(2 * dr - mr)
        - 0.040923 * math.sin(mr - mpr)
        - 0.034720 * math.sin(dr)
        - 0.030383 * math.sin(mr + mpr)
        + 0.015327 * math.sin(2 * dr - 2 * fr)
        - 0.012528 * math.sin(mpr + 2 * fr)
        + 0.010980 * math.sin(mpr - 2 * fr)
        + 0.010675 * math.sin(4 * dr - mpr)
        + 0.010034 * math.sin(3 * mpr)
        + 0.008548 * math.sin(4 * dr - 2 * mpr)
    )
    return _norm360(lp + sum_l), _norm360(omega)


def compute_modern_positions(jd: float, use_swisseph_if_available: bool = True) -> dict[str, Any]:
    """Compute modern tropical & Lahiri-sidereal Sun/Moon/node longitudes."""
    if use_swisseph_if_available:
        try:
            import swisseph as swe  # type: ignore

            swe.set_sid_mode(swe.SIDM_LAHIRI)
            sun_trop = swe.calc_ut(jd, swe.SUN)[0][0]
            moon_trop = swe.calc_ut(jd, swe.MOON)[0][0]
            node_trop = swe.calc_ut(jd, swe.MEAN_NODE)[0][0]
            ayan = swe.get_ayanamsa_ut(jd)
            return {
                "method": "modern_swisseph",
                "backend": "pyswisseph (Lahiri SIDM_LAHIRI)",
                "julian_day_ut": round(jd, 6),
                "ayanamsha_deg": round(ayan, 4),
                "sun_tropical_deg": round(_norm360(sun_trop), 4),
                "moon_tropical_deg": round(_norm360(moon_trop), 4),
                "sun_sidereal_deg": round(_norm360(sun_trop - ayan), 4),
                "moon_sidereal_deg": round(_norm360(moon_trop - ayan), 4),
                "rahu_sidereal_deg": round(_norm360(node_trop - ayan), 4),
                "ketu_sidereal_deg": round(_norm360(node_trop - ayan + 180.0), 4),
            }
        except Exception:
            pass

    ayan = approx_lahiri_ayanamsha(jd)
    sun_trop = _sun_tropical_lon_meeus(jd)
    moon_trop, node_trop = _moon_tropical_lon_meeus(jd)
    return {
        "method": "modern_analytical",
        "backend": "Meeus Ch. 25/47 pure-Python analytical series (linear Lahiri ayanāṁśa)",
        "julian_day_ut": round(jd, 6),
        "ayanamsha_deg": round(ayan, 4),
        "sun_tropical_deg": round(sun_trop, 4),
        "moon_tropical_deg": round(moon_trop, 4),
        "sun_sidereal_deg": round(_norm360(sun_trop - ayan), 4),
        "moon_sidereal_deg": round(_norm360(moon_trop - ayan), 4),
        "rahu_sidereal_deg": round(_norm360(node_trop - ayan), 4),
        "ketu_sidereal_deg": round(_norm360(node_trop - ayan + 180.0), 4),
        "estimated_accuracy": "Sun ~0.01 deg, Moon ~0.1–0.2 deg, ayanāṁśa ~0.02 deg near 1900–2100 CE.",
    }


def approx_sunrise_sunset_local(
    year: int,
    month: int,
    day: int,
    latitude_deg: float,
    longitude_deg: float,
    tz_offset_hours: float = 5.5,
) -> dict[str, str | float | None]:
    """Approximate local sunrise/sunset using NOAA solar declination & hour angle formula."""
    from datetime import date

    doy = date(year, month, day).timetuple().tm_yday
    gamma = 2.0 * math.pi / 365.0 * (doy - 1)
    eqtime = 229.18 * (
        0.000075
        + 0.001868 * math.cos(gamma)
        - 0.032077 * math.sin(gamma)
        - 0.014615 * math.cos(2 * gamma)
        - 0.040849 * math.sin(2 * gamma)
    )
    decl = (
        0.006918
        - 0.399912 * math.cos(gamma)
        + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2 * gamma)
        + 0.000907 * math.sin(2 * gamma)
        - 0.002697 * math.cos(3 * gamma)
        + 0.00148 * math.sin(3 * gamma)
    )
    lat_r = math.radians(latitude_deg)
    zenith_r = math.radians(90.833)
    cos_ha = (math.cos(zenith_r) / (math.cos(lat_r) * math.cos(decl))) - math.tan(lat_r) * math.tan(decl)
    if cos_ha < -1.0 or cos_ha > 1.0:
        return {"sunrise_local": None, "sunset_local": None, "note": "Polar day or night at given latitude."}
    ha_deg = math.degrees(math.acos(cos_ha))

    sunrise_utc_min = 720.0 - 4.0 * (longitude_deg + ha_deg) - eqtime
    sunset_utc_min = 720.0 - 4.0 * (longitude_deg - ha_deg) - eqtime

    def _fmt(mins_utc: float) -> str:
        local = (mins_utc + tz_offset_hours * 60.0) % 1440.0
        h = int(local // 60)
        m = int(round(local % 60))
        if m == 60:
            h = (h + 1) % 24
            m = 0
        return f"{h:02d}:{m:02d}"

    return {
        "sunrise_local": _fmt(sunrise_utc_min),
        "sunset_local": _fmt(sunset_utc_min),
        "sunrise_hour_local": round(((sunrise_utc_min + tz_offset_hours * 60.0) % 1440.0) / 60.0, 4),
        "note": "Approximate geometric sunrise/sunset (refraction 34' + semi-diameter 16', ignoring elevation).",
    }
