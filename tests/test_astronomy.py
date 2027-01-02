"""Unit tests for classical Siddhāntic and modern analytical astronomy modules."""

import pytest

from src.astronomy.calendar import (
    ayana_from_solar_longitude,
    convert_calendar_date,
    gregorian_to_jd,
    jd_to_gregorian,
    ritu_from_solar_longitude,
)
from src.astronomy.eclipses import check_eclipse_condition
from src.astronomy.panchanga import calculate_panchanga, compare_astronomical_models
from src.astronomy.siddhanta import compute_siddhanta_positions, derived_mahayuga_identities, manda_correction_deg
from src.astronomy.tools import execute_tool


def test_surya_siddhanta_mahayuga_identities():
    ss = derived_mahayuga_identities("surya_siddhanta")
    assert ss["mahayuga_years"] == 4_320_000
    assert ss["civil_days"] == 1_577_917_828
    assert ss["sidereal_days"] == 1_582_237_828
    assert ss["synodic_months"] == 53_433_336
    assert ss["adhika_months"] == 1_593_336
    assert ss["tithis"] == 1_603_000_080
    assert ss["avama_omitted_tithis"] == 25_082_252
    assert abs(ss["sidereal_year_days"] - 365.258756) < 1e-5


def test_aryabhatiya_mahayuga_identities():
    ab = derived_mahayuga_identities("aryabhatiya")
    assert ab["civil_days"] == 1_577_917_500
    assert abs(ab["sidereal_year_days"] - 365.258681) < 1e-5


def test_gregorian_jd_roundtrip():
    jd = gregorian_to_jd(2000, 1, 1, hour=12.0, tz_offset_hours=0.0)
    assert abs(jd - 2_451_545.0) < 1e-6
    back = jd_to_gregorian(jd)
    assert (back["year"], back["month"], back["day"]) == (2000, 1, 1)
    assert abs(back["hour_ut"] - 12.0) < 1e-4


def test_manda_correction_zero_at_apsides():
    assert abs(manda_correction_deg(77.0, 77.0, 14.0, 13.6667)) < 1e-9
    assert abs(manda_correction_deg(257.0, 77.0, 14.0, 13.6667)) < 1e-9
    # Max Sun equation of center ~ 2.18 deg using 13°40' odd epicycle
    corr = manda_correction_deg(77.0 - 90.0, 77.0, 14.0, 14.0 - 20.0 / 60.0)
    assert 2.1 < corr < 2.25


def test_siddhanta_positions_bounded():
    from src.astronomy.siddhanta import lunar_latitude_deg, sighra_correction_deg

    jd = gregorian_to_jd(2026, 2, 17, 6.0, 5.5)
    pos = compute_siddhanta_positions(jd, model="surya_siddhanta")
    assert 0.0 <= pos["sun_true_sidereal_deg"] < 360.0
    assert 0.0 <= pos["moon_true_sidereal_deg"] < 360.0
    assert 0.0 <= pos["rahu_deg"] < 360.0
    assert -4.51 <= pos["moon_latitude_deg"] <= 4.51
    assert set(pos["true_planets"].keys()) == {"mars", "mercury", "jupiter", "venus", "saturn"}
    for pdata in pos["true_planets"].values():
        assert 0.0 <= pdata["true_sidereal_deg"] < 360.0

    # Venus max śīghra elongation with 262°/260° epicycle must be ~45°–47°
    max_venus = sighra_correction_deg(0.0, 115.0, 262.0, 260.0)
    assert 40.0 < max_venus < 48.0
    # Lunar latitude peaks at 4.5° (270') when 90° from ascending node
    assert abs(lunar_latitude_deg(90.0, 0.0, 4.5) - 4.5) < 1e-6


def test_calculate_siddhanta_planets_tool():
    res = execute_tool("calculate_siddhanta_planets", {"year": 2026, "month": 8, "day": 15, "model": "surya_siddhanta"})
    assert res["ok"] is True
    assert "mars" in res["result"]["true_planets"]
    assert "moon_latitude_deg" in res["result"]


def test_panchanga_all_methods():
    for method in ("modern_analytical", "surya_siddhanta", "aryabhatiya"):
        p = calculate_panchanga(2026, 2, 17, hour=6.0, method=method)
        assert 1 <= p["tithi"]["number"] <= 30
        assert 1 <= p["nakshatra"]["number"] <= 27
        assert 1 <= p["yoga"]["number"] <= 27
        assert 1 <= p["karana"]["index"] <= 60


def test_compare_models_and_eclipse_window():
    cmp_res = compare_astronomical_models(2026, 2, 17)
    assert "surya_siddhanta" in cmp_res and "aryabhatiya" in cmp_res
    # April 8, 2024 was a famous total solar eclipse!
    ec = check_eclipse_condition(2024, 4, 8, hour=18.0, tz_offset_hours=0.0)
    assert ec["status"] == "possible_solar_eclipse_window"
    assert abs(ec["moon_latitude_deg"]) <= 1.65
    # June 15, 2026 is not an eclipse
    ec_neg = check_eclipse_condition(2026, 6, 15, hour=12.0, tz_offset_hours=0.0)
    assert ec_neg["status"] == "no_eclipse_condition"


def test_ayana_ritu_and_tools():
    assert ayana_from_solar_longitude(300.0)["iast"] == "Uttarāyaṇa"
    assert ayana_from_solar_longitude(120.0)["iast"] == "Dakṣiṇāyana"
    assert ritu_from_solar_longitude(0.0)["iast"] == "Vasanta"
    cal = convert_calendar_date(2026, 4, 15)
    assert cal["saka_year_approx"] == 1948
    res = execute_tool("calculate_panchanga", {"year": 2026, "month": 2, "day": 17})
    assert res["ok"] is True
    bad = execute_tool("nonexistent_tool", {})
    assert "error" in bad
    with pytest.raises(ValueError):
        derived_mahayuga_identities("unknown_model")
