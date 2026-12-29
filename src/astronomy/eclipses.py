"""Eclipse possibility screening via syzygy & lunar node (Rāhu/Ketu) proximity."""

from __future__ import annotations

from typing import Any

from .calendar import gregorian_to_jd
from .modern_approx import compute_modern_positions
from .siddhanta import compute_siddhanta_positions


def _min_dist_to_node(moon_lon: float, rahu_lon: float) -> float:
    ketu_lon = (rahu_lon + 180.0) % 360.0
    d_rahu = abs((moon_lon - rahu_lon + 180.0) % 360.0 - 180.0)
    d_ketu = abs((moon_lon - ketu_lon + 180.0) % 360.0 - 180.0)
    return min(d_rahu, d_ketu)


def check_eclipse_condition(
    year: int,
    month: int,
    day: int,
    hour: float = 12.0,
    tz_offset_hours: float = 0.0,
    method: str = "modern_analytical",
) -> dict[str, Any]:
    """Screen whether a date/time satisfies approximate geometric eclipse conditions.

    NOT a Besselian path-of-totality predictor; flags syzygy + nodal proximity.
    """
    jd = gregorian_to_jd(year, month, day, hour, tz_offset_hours)
    if method.lower().strip() in ("surya_siddhanta", "aryabhatiya"):
        pos = compute_siddhanta_positions(jd, model=method.lower().strip())
        sun_lon = pos["sun_true_sidereal_deg"]
        moon_lon = pos["moon_true_sidereal_deg"]
        rahu_lon = pos["rahu_deg"]
    else:
        pos = compute_modern_positions(jd)
        sun_lon = pos["sun_sidereal_deg"]
        moon_lon = pos["moon_sidereal_deg"]
        rahu_lon = pos["rahu_sidereal_deg"]

    elong = (moon_lon - sun_lon) % 360.0
    dist_new_moon = min(elong, 360.0 - elong)
    dist_full_moon = abs(elong - 180.0)
    node_dist = _min_dist_to_node(moon_lon, rahu_lon)

    condition = "no_eclipse_condition"
    explanation = "Moon is neither close enough to syzygy (conjunction/opposition) nor within eclipse nodal limits."

    if dist_new_moon <= 15.0 and node_dist <= 18.5:
        condition = "possible_solar_eclipse_window"
        explanation = (
            f"Near Amāvāsyā (new moon offset {dist_new_moon:.2f}°) and Moon is {node_dist:.2f}° from node "
            "(Rāhu/Ketu). Solar eclipse possible within ±1 day if exact conjunction occurs within ~18.5° of node."
        )
    elif dist_full_moon <= 15.0 and node_dist <= 12.5:
        condition = "possible_lunar_eclipse_window"
        explanation = (
            f"Near Pūrṇimā (full moon offset {dist_full_moon:.2f}°) and Moon is {node_dist:.2f}° from node "
            "(Rāhu/Ketu). Lunar eclipse possible within ±1 day if exact opposition occurs within ~12.5° of node."
        )

    return {
        "date": f"{year:04d}-{month:02d}-{day:02d} {hour:05.2f} (UTC{tz_offset_hours:+.1f})",
        "method": method,
        "elongation_deg": round(elong, 4),
        "distance_from_new_moon_deg": round(dist_new_moon, 4),
        "distance_from_full_moon_deg": round(dist_full_moon, 4),
        "distance_from_nearest_node_deg": round(node_dist, 4),
        "status": condition,
        "explanation": explanation,
        "limitation": "Geometric screening only; exact eclipse magnitudes, contact times, and visibility require full ephemeris & parallax.",
    }
