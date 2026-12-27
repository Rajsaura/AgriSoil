"""Unit tests for the agronomic irrigation decision support engine."""

from __future__ import annotations

import pytest

from src.decision_engine import assess_irrigation_decision

REQUIRED_KEYS = {
    "irrigation_required",
    "crop_water_demand_mm",
    "effective_rainfall_mm",
    "water_deficit_mm",
    "urgency",
    "recommendation",
    "delay_impact",
}


def test_water_deficit_math_dry_field() -> None:
    row = {
        "district_id": "up_agra",
        "district_name": "Agra",
        "crop_type": "potato",
        "soil_texture": "sandy",
        "root_zone_depth_mm": 450.0,
        "wilting_point_pct": 9.0,
        "field_capacity_pct": 23.0,
        "saturation_pct": 41.0,
        "soil_moisture_pct": 14.0,
        "rainfall_mm": 0.0,
        "et0_mm": 4.0,
        "temp_c": 25.0,
        "crop_kc": 1.0,
        "is_critical_stage": 0,
        "soil_ec_ds_m": 1.2,
        "soil_ph": 7.6,
        "cgwb_status": "Critical",
        "extraction_pct": 94.0,
    }
    res = assess_irrigation_decision(row)
    assert REQUIRED_KEYS.issubset(res.keys())
    assert res["irrigation_required"] is True
    # Expected deficit: (23% - 14%) / 100 * 450 mm + 4.0 mm ETc - 0 mm rain = 44.5 mm
    expected_deficit = ((23.0 - 14.0) / 100.0) * 450.0 + 4.0
    assert res["crop_water_demand_mm"] == pytest.approx(4.0, abs=0.05)
    assert res["effective_rainfall_mm"] == pytest.approx(0.0, abs=0.05)
    assert res["water_deficit_mm"] == pytest.approx(expected_deficit, abs=0.1)
    # depletion = (23 - 14) / 14 = 64.3% (< 65% severe threshold), non-critical -> Medium
    assert res["depletion_fraction"] == pytest.approx(9.0 / 14.0, abs=0.01)
    assert res["urgency"] == "Medium"
    assert res["projected_moisture_3d_pct"] < res["projected_moisture_2d_pct"] < 14.0
    assert "2–3 days" in res["delay_impact"]

    # Slightly drier (13.5% -> 67.9% depletion >= 65% severe threshold) escalates to High
    severe = assess_irrigation_decision({**row, "soil_moisture_pct": 13.5})
    assert severe["urgency"] == "High"


def test_urgency_escalation_and_over_irrigation() -> None:
    base = {
        "district_id": "up_meerut",
        "district_name": "Meerut",
        "crop_type": "wheat",
        "soil_texture": "loamy",
        "root_zone_depth_mm": 600.0,
        "wilting_point_pct": 15.0,
        "field_capacity_pct": 33.0,
        "saturation_pct": 46.0,
        "rainfall_mm": 0.0,
        "et0_mm": 3.5,
        "temp_c": 22.0,
        "crop_kc": 1.0,
        "soil_ec_ds_m": 1.3,
        "soil_ph": 7.6,
        "cgwb_status": "Critical",
        "extraction_pct": 94.0,
    }

    optimal = assess_irrigation_decision({**base, "soil_moisture_pct": 30.0, "is_critical_stage": 0})
    critical_under = assess_irrigation_decision({**base, "soil_moisture_pct": 21.0, "is_critical_stage": 1})
    over = assess_irrigation_decision({**base, "soil_moisture_pct": 38.0, "is_critical_stage": 0})

    assert optimal["irrigation_required"] is False
    assert optimal["urgency"] == "Low"

    assert critical_under["irrigation_required"] is True
    assert critical_under["urgency"] == "High"

    assert over["irrigation_required"] is False
    assert over["water_deficit_mm"] == 0.0
    assert over["urgency"] == "Low"
    assert "Pause irrigation" in over["recommendation"]


def test_stress_flags_trigger_advisories() -> None:
    row = {
        "district_id": "up_ghaziabad",
        "district_name": "Ghaziabad",
        "crop_type": "wheat",
        "soil_texture": "loamy",
        "soil_moisture_pct": 26.0,
        "rainfall_mm": 0.0,
        "et0_mm": 4.0,
        "temp_c": 28.0,
        "is_critical_stage": 0,
        "soil_ec_ds_m": 2.6,
        "soil_ph": 8.6,
        "cgwb_status": "Over-Exploited",
        "extraction_pct": 124.0,
    }
    res = assess_irrigation_decision(row)
    assert "salinity_risk" in res["active_stress_flags"]
    assert "alkalinity_risk" in res["active_stress_flags"]
    assert "groundwater_stress" in res["active_stress_flags"]
    assert "leaching" in res["recommendation"].lower()
    assert "gypsum" in res["recommendation"].lower()
