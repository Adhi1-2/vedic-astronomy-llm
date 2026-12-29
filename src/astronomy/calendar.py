"""Calendar conversions: Gregorian, Julian Day, Kali Yuga Ahargaṇa, Śaka, Vikrama, Ritu, Ayana."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from .constants import RITUS, SURYA_SIDDHANTA, VARAS


def gregorian_to_jd(
    year: int,
    month: int,
    day: int,
    hour: float = 0.0,
    tz_offset_hours: float = 0.0,
) -> float:
    """Convert Gregorian date and local time to Julian Day (UT).

    Implements Meeus, *Astronomical Algorithms* (Ch. 7).
    """
    ut_hour = hour - tz_offset_hours
    y, m = year, month
    if m <= 2:
        y -= 1
        m += 12
    a = y // 100
    b = 2 - a + (a // 4)
    day_frac = day + ut_hour / 24.0
    jd = int(365.25 * (y + 4716)) + int(30.6001 * (m + 1)) + day_frac + b - 1524.5
    return jd


def jd_to_gregorian(jd: float) -> dict[str, int | float]:
    """Convert Julian Day (UT) back to Gregorian calendar date & UT hour."""
    jd_plus = jd + 0.5
    z = int(jd_plus)
    f = jd_plus - z
    if z < 2299161:
        a = z
    else:
        alpha = int((z - 1867216.25) / 36524.25)
        a = z + 1 + alpha - (alpha // 4)
    b = a + 1524
    c = int((b - 122.1) / 365.25)
    d = int(365.25 * c)
    e = int((b - d) / 30.6001)
    day_float = b - d - int(30.6001 * e) + f
    day = int(day_float)
    hour = (day_float - day) * 24.0
    month = e - 1 if e < 14 else e - 13
    year = c - 4716 if month > 2 else c - 4715
    return {"year": year, "month": month, "day": day, "hour_ut": round(hour, 6)}


def kali_yuga_ahargana(jd: float, epoch_jd: float | None = None) -> float:
    """Elapsed civil days (*ahargaṇa*) since Kali Yuga epoch (Feb 18, 3102 BCE)."""
    ep = SURYA_SIDDHANTA["kali_yuga_epoch_jd"] if epoch_jd is None else epoch_jd
    return jd - ep


def vara_from_jd(jd: float) -> dict[str, str | int]:
    """Return weekday (*Vāra*) from local-day Julian Day."""
    # JD 2451545.0 (2000-01-01 12:00 UT) was Saturday -> index 6
    idx = int((jd + 1.5) % 7)
    iast, deva, en = VARAS[idx]
    return {"index": idx, "iast": iast, "devanagari": deva, "english": en}


def ayana_from_solar_longitude(sun_lon_deg: float, convention: str = "tropical") -> dict[str, str]:
    """Determine *Ayana* (*Uttarāyaṇa* or *Dakṣiṇāyana*).

    - Tropical (astronomical): Uttarāyaṇa spans winter solstice (270°) to summer solstice (90°).
    - Sidereal (Makara/Karkaṭa Saṅkrānti): same 270°–90° arc measured in sidereal nirayana longitude.
    """
    lon = sun_lon_deg % 360.0
    if lon >= 270.0 or lon < 90.0:
        return {
            "iast": "Uttarāyaṇa",
            "devanagari": "उत्तरायण",
            "meaning": "Northward apparent motion of the Sun (winter solstice to summer solstice)",
            "convention": convention,
        }
    return {
        "iast": "Dakṣiṇāyana",
        "devanagari": "दक्षिणायन",
        "meaning": "Southward apparent motion of the Sun (summer solstice to winter solstice)",
        "convention": convention,
    }


def ritu_from_solar_longitude(sun_lon_deg: float, convention: str = "tropical") -> dict[str, str]:
    """Determine traditional Indian season (*Ṛtu*) from solar longitude."""
    lon = sun_lon_deg % 360.0
    for iast, deva, en, start, end in RITUS:
        if start > end:
            if lon >= start or lon < end:
                return {"iast": iast, "devanagari": deva, "english": en, "convention": convention}
        elif start <= lon < end:
            return {"iast": iast, "devanagari": deva, "english": en, "convention": convention}
    return {"iast": "Vasanta", "devanagari": "वसन्त", "english": "Spring", "convention": convention}


def convert_calendar_date(
    year: int,
    month: int,
    day: int,
    hour: float = 6.0,
    tz_offset_hours: float = 5.5,
) -> dict[str, Any]:
    """Return Gregorian, JD, Kali Yuga Ahargaṇa, approximate Śaka/Vikrama years, and Vāra."""
    jd = gregorian_to_jd(year, month, day, hour, tz_offset_hours)
    local_jd = gregorian_to_jd(year, month, day, hour, 0.0)
    ahargana = kali_yuga_ahargana(jd)
    # Standard approximate era offsets (exact new year depends on lunisolar Chaitra Shukla Pratipada)
    before_new_year = (month < 3) or (month == 3 and day < 22)
    saka_year = year - 79 if before_new_year else year - 78
    vikrama_year = year + 56 if before_new_year else year + 57
    kali_year = int(ahargana / (SURYA_SIDDHANTA["civil_days"] / SURYA_SIDDHANTA["mahayuga_years"])) + 1
    return {
        "gregorian": f"{year:04d}-{month:02d}-{day:02d} {hour:05.2f} (UTC{tz_offset_hours:+.1f})",
        "julian_day_ut": round(jd, 6),
        "kali_yuga_ahargana": round(ahargana, 4),
        "kali_yuga_year_approx": kali_year,
        "saka_year_approx": saka_year,
        "vikrama_samvat_approx": vikrama_year,
        "vara": vara_from_jd(local_jd),
        "assumptions": "Śaka/Vikrama years use the standard March 22 civil boundary approximation; exact lunisolar year starts on Caitra Śukla Pratipadā.",
    }


def parse_iso_date(date_str: str) -> tuple[int, int, int]:
    """Parse YYYY-MM-DD strictly."""
    dt = datetime.strptime(date_str.strip(), "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return dt.year, dt.month, dt.day
