"""Deterministic tool registry and dispatcher for the hybrid LLM + Astronomy Engine."""

from __future__ import annotations

from typing import Any, Callable

from .calendar import convert_calendar_date, gregorian_to_jd
from .eclipses import check_eclipse_condition
from .panchanga import calculate_panchanga, compare_astronomical_models
from .siddhanta import compute_siddhanta_positions, derived_mahayuga_identities


def calculate_siddhanta_planets(
    year: int,
    month: int,
    day: int,
    hour: float = 6.0,
    tz_offset_hours: float = 5.5,
    model: str = "surya_siddhanta",
) -> dict[str, Any]:
    """Compute Sun, Moon, Rāhu/Ketu, lunar latitude, and 4-step sphuṭa planets."""
    jd = gregorian_to_jd(year, month, day, hour, tz_offset_hours)
    return compute_siddhanta_positions(jd, model=model)

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "calculate_panchanga",
        "description": "Compute Tithi, Vāra, Nakṣatra, Yoga, Karaṇa, Rāśi, Ayana, and Ṛtu for a date/location using an explicit method ('modern_analytical', 'surya_siddhanta', or 'aryabhatiya').",
        "parameters": {
            "year": "int",
            "month": "int",
            "day": "int",
            "hour": "float (optional, defaults to approx local sunrise)",
            "latitude_deg": "float (default 23.1765 Ujjain)",
            "longitude_deg": "float (default 75.7885 Ujjain)",
            "tz_offset_hours": "float (default 5.5 IST)",
            "method": "str ('modern_analytical' | 'surya_siddhanta' | 'aryabhatiya')",
        },
    },
    {
        "name": "compare_astronomical_models",
        "description": "Compare Modern Analytical (Lahiri), Sūrya Siddhānta, and Āryabhaṭīya longitudes, Tithi, and Nakṣatra side by side.",
        "parameters": {
            "year": "int",
            "month": "int",
            "day": "int",
            "hour": "float (default 6.0)",
            "tz_offset_hours": "float (default 5.5)",
        },
    },
    {
        "name": "get_siddhanta_identities",
        "description": "Return exact Mahāyuga integer counts and derived orbital periods for 'surya_siddhanta' or 'aryabhatiya'.",
        "parameters": {"model": "str ('surya_siddhanta' | 'aryabhatiya')"},
    },
    {
        "name": "check_eclipse_condition",
        "description": "Screen whether a given date lies inside a possible lunar or solar eclipse syzygy-node window.",
        "parameters": {
            "year": "int",
            "month": "int",
            "day": "int",
            "hour": "float (default 12.0)",
            "tz_offset_hours": "float (default 0.0)",
            "method": "str ('modern_analytical' | 'surya_siddhanta' | 'aryabhatiya')",
        },
    },
    {
        "name": "calculate_siddhanta_planets",
        "description": "Compute classical Sūrya Siddhānta or Āryabhaṭīya true geocentric (sphuṭa) longitudes for Sun, Moon, Mars, Mercury, Jupiter, Venus, Saturn, Rāhu/Ketu, and lunar latitude (vikṣepa).",
        "parameters": {
            "year": "int",
            "month": "int",
            "day": "int",
            "hour": "float (default 6.0)",
            "tz_offset_hours": "float (default 5.5)",
            "model": "str ('surya_siddhanta' | 'aryabhatiya')",
        },
    },
    {
        "name": "convert_calendar_date",
        "description": "Convert Gregorian date to Julian Day, Kali Yuga Ahargaṇa, approximate Śaka/Vikrama Saṁvat years, and Vāra.",
        "parameters": {
            "year": "int",
            "month": "int",
            "day": "int",
            "hour": "float (default 6.0)",
            "tz_offset_hours": "float (default 5.5)",
        },
    },
]

TOOL_DISPATCH: dict[str, Callable[..., dict[str, Any]]] = {
    "calculate_panchanga": calculate_panchanga,
    "compare_astronomical_models": compare_astronomical_models,
    "get_siddhanta_identities": derived_mahayuga_identities,
    "check_eclipse_condition": check_eclipse_condition,
    "calculate_siddhanta_planets": calculate_siddhanta_planets,
    "convert_calendar_date": convert_calendar_date,
}


def execute_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Execute a registered astronomy tool safely with structured output."""
    if name not in TOOL_DISPATCH:
        return {"error": f"Unknown tool: {name}", "available_tools": list(TOOL_DISPATCH.keys())}
    try:
        return {"tool": name, "ok": True, "result": TOOL_DISPATCH[name](**arguments)}
    except Exception as exc:
        return {"tool": name, "ok": False, "error": str(exc)}
