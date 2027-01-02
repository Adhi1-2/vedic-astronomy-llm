"""Eclipse possibility screening via syzygy, lunar node (Rāhu/Ketu), and lunar latitude."""

from __future__ import annotations

from typing import Any

from .calendar import gregorian_to_jd
from .constants import MODERN_REFERENCE, SURYA_SIDDHANTA
from .modern_approx import compute_modern_positions
from .siddhanta import compute_siddhanta_positions, lunar_latitude_deg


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
        max_lat = SURYA_SIDDHANTA["moon_max_latitude_deg"]
    else:
        pos = compute_modern_positions(jd)
        sun_lon = pos["sun_sidereal_deg"]
        moon_lon = pos["moon_sidereal_deg"]
        rahu_lon = pos["rahu_sidereal_deg"]
        max_lat = MODERN_REFERENCE["moon_inclination_deg"]

    elong = (moon_lon - sun_lon) % 360.0
    dist_new_moon = min(elong, 360.0 - elong)
    dist_full_moon = abs(elong - 180.0)
    node_dist = _min_dist_to_node(moon_lon, rahu_lon)
    moon_lat = lunar_latitude_deg(moon_lon, rahu_lon, max_lat_deg=max_lat)
    abs_lat = abs(moon_lat)

    condition = "no_eclipse_condition"
    explanation = "Moon is neither close enough to syzygy (conjunction/opposition) nor within eclipse nodal/latitude limits."

    # Approximate geocentric eclipse limits: solar |β| <= ~1.58°, lunar (umbral+penumbral) |β| <= ~1.03°–1.60°
    if dist_new_moon <= 15.0 and node_dist <= 18.5 and abs_lat <= 1.65:
        condition = "possible_solar_eclipse_window"
        explanation = (
            f"Near Amāvāsyā (offset {dist_new_moon:.2f}°), {node_dist:.2f}° from node, lunar latitude {moon_lat:+.2f}°. "
            "Solar eclipse possible within ±1 day (solar limit |β| ≤ ~1.58°, node ≤ ~18.5°)."
        )
    elif dist_full_moon <= 15.0 and node_dist <= 12.5 and abs_lat <= 1.60:
        condition = "possible_lunar_eclipse_window"
        explanation = (
            f"Near Pūrṇimā (offset {dist_full_moon:.2f}°), {node_dist:.2f}° from node, lunar latitude {moon_lat:+.2f}°. "
            "Lunar eclipse possible within ±1 day (lunar limit |β| ≤ ~1.03° umbral / ~1.60° penumbral)."
        )

    return {
        "date": f"{year:04d}-{month:02d}-{day:02d} {hour:05.2f} (UTC{tz_offset_hours:+.1f})",
        "method": method,
        "elongation_deg": round(elong, 4),
        "distance_from_new_moon_deg": round(dist_new_moon, 4),
        "distance_from_full_moon_deg": round(dist_full_moon, 4),
        "distance_from_nearest_node_deg": round(node_dist, 4),
        "moon_latitude_deg": round(moon_lat, 4),
        "max_latitude_model_deg": max_lat,
        "status": condition,
        "explanation": explanation,
        "limitation": "Geocentric syzygy + latitude screening only; exact magnitudes, contact times, and visibility require topocentric parallax & Besselian elements.",
    }
