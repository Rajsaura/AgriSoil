"""Agronomic Irrigation Decision Support Engine.

Evaluates a single field/district state row using simplified FAO-56 root-zone
soil-water balance equations and emits an actionable irrigation assessment:

- ``irrigation_required`` (bool)
- ``crop_water_demand_mm`` (float, daily ETc demand)
- ``effective_rainfall_mm`` (float, texture-adjusted infiltrated rain)
- ``water_deficit_mm`` (float, net irrigation depth needed to refill target root zone)
- ``urgency`` (``"Low"`` | ``"Medium"`` | ``"High"``)
- ``recommendation`` (plain-English agronomic advisory)
- ``delay_impact`` (projected 2–3 day moisture & stress impact if irrigation is deferred)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

try:
    from .preprocessing import (
        ALKALINITY_PH_THRESHOLD,
        CONFIG_PATH,
        DEFAULT_DISTRICT_TEXTURE_MAP,
        DEFAULT_KC_STAGES,
        DEFAULT_SOIL_TEXTURES,
        GROUNDWATER_STRESS_EXTRACTION_PCT,
        SALINITY_EC_THRESHOLD,
        SEVERE_DEPLETION_FRACTION,
        compute_crop_coefficient,
        compute_rainfall_partition,
    )
except ImportError:  # Direct script execution (`python src/decision_engine.py`)
    from preprocessing import (
        ALKALINITY_PH_THRESHOLD,
        CONFIG_PATH,
        DEFAULT_DISTRICT_TEXTURE_MAP,
        DEFAULT_KC_STAGES,
        DEFAULT_SOIL_TEXTURES,
        GROUNDWATER_STRESS_EXTRACTION_PCT,
        SALINITY_EC_THRESHOLD,
        SEVERE_DEPLETION_FRACTION,
        compute_crop_coefficient,
        compute_rainfall_partition,
    )

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "soil_weather_features.csv"

_REGION_CFG_CACHE: dict[str, dict[str, Any]] = {}


def _load_region_cfg(config_path: Path = CONFIG_PATH) -> dict[str, Any]:
    """Load and cache the active region block from configs/regions.yaml."""
    key = str(config_path)
    if key in _REGION_CFG_CACHE:
        return _REGION_CFG_CACHE[key]
    if not config_path.exists():
        return {}
    with config_path.open("r", encoding="utf-8") as fh:
        full_cfg = yaml.safe_load(fh)
    active = full_cfg["active_region"]
    cfg = full_cfg["regions"][active]
    _REGION_CFG_CACHE[key] = cfg
    return cfg


def _to_row_dict(row: dict[str, Any] | pd.Series | pd.DataFrame) -> dict[str, Any]:
    """Normalize dict, Series, or single-row DataFrame into a plain dictionary."""
    if isinstance(row, pd.DataFrame):
        if row.empty:
            raise ValueError("Input DataFrame is empty.")
        return row.iloc[0].to_dict()
    if isinstance(row, pd.Series):
        return row.to_dict()
    return dict(row)


def _get_float(d: dict[str, Any], key: str, default: float) -> float:
    val = d.get(key, default)
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return float(default)
    return float(val)


def assess_irrigation_decision(
    state_row: dict[str, Any] | pd.Series | pd.DataFrame,
    config_path: Path = CONFIG_PATH,
    irrigation_efficiency: float = 0.75,
) -> dict[str, Any]:
    """Generate a structured Irrigation Decision Support assessment for one field row.

    Parameters
    ----------
    state_row:
        Dictionary, Series, or single-row DataFrame containing daily soil/weather state.
    config_path:
        Path to ``configs/regions.yaml`` for texture and crop hydraulic lookup fallbacks.
    irrigation_efficiency:
        Application efficiency used to translate net deficit into suggested gross pump depth
        (default 0.75 for improved furrow/border irrigation; drip ~0.90).
    """
    row = _to_row_dict(state_row)
    region_cfg = _load_region_cfg(config_path)
    crops_cfg = region_cfg.get("crops", {})
    textures_cfg = region_cfg.get("soil_textures", DEFAULT_SOIL_TEXTURES)

    crop_type = str(row.get("crop_type", "wheat")).lower()
    crop_cfg = crops_cfg.get(crop_type, {})
    district_id = str(row.get("district_id", ""))
    district_name = str(row.get("district_name", district_id or "Field"))

    soil_texture = str(
        row.get("soil_texture") or DEFAULT_DISTRICT_TEXTURE_MAP.get(district_id, "loamy")
    ).lower()
    tex_cfg = textures_cfg.get(soil_texture, DEFAULT_SOIL_TEXTURES["loamy"])

    # Hydraulic bounds
    pwp_pct = _get_float(row, "wilting_point_pct", float(tex_cfg["wilting_point_pct"]))
    fc_pct = _get_float(row, "field_capacity_pct", float(tex_cfg["field_capacity_pct"]))
    sat_pct = _get_float(row, "saturation_pct", float(tex_cfg["saturation_pct"]))
    aeration_margin = float(tex_cfg.get("aeration_margin_pct", 2.0))
    root_depth_mm = _get_float(row, "root_zone_depth_mm", float(crop_cfg.get("root_zone_depth_mm", 600.0)))

    sw_pwp = (pwp_pct / 100.0) * root_depth_mm
    sw_fc = (fc_pct / 100.0) * root_depth_mm
    sw_sat = (sat_pct / 100.0) * root_depth_mm
    taw_mm = max(sw_fc - sw_pwp, 1e-6)

    # Current state
    soil_moisture_pct = _get_float(row, "soil_moisture_pct", fc_pct * 0.85)
    sw_curr = (soil_moisture_pct / 100.0) * root_depth_mm
    rainfall_mm = max(0.0, _get_float(row, "rainfall_mm", 0.0))
    et0_mm = max(0.0, _get_float(row, "et0_mm", 4.0))
    temp_c = _get_float(row, "temp_c", 26.0)
    das = int(_get_float(row, "days_after_sowing", 45.0))
    is_critical = bool(int(_get_float(row, "is_critical_stage", 0.0)) == 1)

    soil_ec = _get_float(row, "soil_ec_ds_m", 1.2)
    soil_ph = _get_float(row, "soil_ph", 7.6)
    cgwb_status = str(row.get("cgwb_status", "Critical"))
    extraction_pct = _get_float(row, "extraction_pct", 95.0)
    rolling_3d_rain = _get_float(row, "rolling_3d_rain_mm", rainfall_mm)

    # Crop water demand (daily ETc in mm)
    if "crop_kc" in row and pd.notna(row["crop_kc"]):
        kc = float(row["crop_kc"])
    elif crop_cfg:
        kc = compute_crop_coefficient(das, crop_cfg, is_critical)
    else:
        kc = float(DEFAULT_KC_STAGES["mid"] if is_critical else DEFAULT_KC_STAGES["development"])

    heat_mult = 1.0 + 0.012 * max(temp_c - 30.0, 0.0)
    crop_water_demand_mm = max(0.0, kc * et0_mm * heat_mult)

    # Effective rainfall (prefer precomputed mass-balanced flux when present)
    if "p_effective_mm" in row and pd.notna(row["p_effective_mm"]):
        effective_rainfall_mm = max(0.0, float(row["p_effective_mm"]))
    else:
        effective_rainfall_mm, _ = compute_rainfall_partition(
            rainfall_mm=rainfall_mm,
            sw_prev_mm=sw_curr,
            sw_pwp_mm=sw_pwp,
            sw_sat_mm=sw_sat,
            infiltration_cap_mm=float(tex_cfg["infiltration_cap_mm"]),
            runoff_coeff=float(tex_cfg["runoff_coeff"]),
        )

    # Crop & stage-specific moisture thresholds
    mad_normal = float(crop_cfg.get("mad_fraction", 0.50))
    mad_crit = float(crop_cfg.get("critical_mad_fraction", 0.38))
    mad_eff = mad_crit if is_critical else mad_normal

    awc_pct = max(fc_pct - pwp_pct, 1e-6)
    trigger_moisture_pct = pwp_pct + (1.0 - mad_eff) * awc_pct
    over_moisture_pct = fc_pct + aeration_margin
    depletion_frac = float(np.clip((fc_pct - soil_moisture_pct) / awc_pct, 0.0, 1.5))

    # Soil stress flags (compute fresh so function works on raw or processed rows)
    salinity_risk = bool(int(row["salinity_risk"]) == 1) if "salinity_risk" in row and pd.notna(row["salinity_risk"]) else (soil_ec >= SALINITY_EC_THRESHOLD)
    alkalinity_risk = bool(int(row["alkalinity_risk"]) == 1) if "alkalinity_risk" in row and pd.notna(row["alkalinity_risk"]) else (soil_ph >= ALKALINITY_PH_THRESHOLD)
    gw_stress = (
        bool(int(row["groundwater_stress"]) == 1)
        if "groundwater_stress" in row and pd.notna(row["groundwater_stress"])
        else (extraction_pct >= GROUNDWATER_STRESS_EXTRACTION_PCT or cgwb_status == "Over-Exploited")
    )
    depletion_stress = depletion_frac >= SEVERE_DEPLETION_FRACTION

    active_stress_flags = [
        name
        for name, active in [
            ("salinity_risk", salinity_risk),
            ("alkalinity_risk", alkalinity_risk),
            ("groundwater_stress", gw_stress),
            ("moisture_depletion_stress", depletion_stress),
        ]
        if active
    ]

    # Net water deficit to return root zone to Field Capacity after accounting for today's ETc & rain
    raw_refill_mm = (sw_fc - sw_curr) + crop_water_demand_mm - effective_rainfall_mm
    water_deficit_mm = max(0.0, raw_refill_mm)

    # Irrigation status & requirement decision
    if soil_moisture_pct < trigger_moisture_pct:
        irrigation_status = "Under-Irrigated"
        irrigation_required = True
    elif soil_moisture_pct > over_moisture_pct:
        irrigation_status = "Over-Irrigated"
        irrigation_required = False
    else:
        irrigation_status = "Optimal"
        # Require irrigation only if today's net deficit pushes moisture below trigger within 24h
        sw_next_day = sw_curr + effective_rainfall_mm - crop_water_demand_mm
        sm_next_day = (sw_next_day / root_depth_mm) * 100.0
        irrigation_required = sm_next_day < trigger_moisture_pct

    # Special case: recent heavy rainfall postpones minor borderline irrigation
    if irrigation_required and rolling_3d_rain >= 25.0 and not depletion_stress and soil_moisture_pct >= (trigger_moisture_pct - 1.5):
        irrigation_required = False

    # Projected moisture if irrigation is delayed 2 to 3 days (assume zero new rain; stress-throttled ETc)
    def _project_moisture(days: int) -> float:
        sw_proj = sw_curr
        raw_mm = mad_normal * taw_mm
        for d_idx in range(days):
            dr = max(0.0, sw_fc - sw_proj)
            ks = 1.0 if dr <= raw_mm else float(np.clip((taw_mm - dr) / max(taw_mm - raw_mm, 1e-6), 0.15, 1.0))
            eff_rain_day = effective_rainfall_mm if d_idx == 0 else 0.0
            sw_proj = max(
                (max(4.0, pwp_pct - 3.5) / 100.0) * root_depth_mm,
                sw_proj + eff_rain_day - crop_water_demand_mm * ks,
            )
            # Include minor gravitational drainage when projecting from over-field-capacity soil
            if sw_proj > sw_fc:
                sw_proj -= float(tex_cfg["drainage_coeff"]) * (sw_proj - sw_fc)
        return (sw_proj / root_depth_mm) * 100.0

    sm_2d = _project_moisture(2)
    sm_3d = _project_moisture(3)
    depletion_3d = float(np.clip((fc_pct - sm_3d) / awc_pct, 0.0, 1.5))

    # Days until moisture breaches irrigation trigger (0 if already below)
    if soil_moisture_pct < trigger_moisture_pct:
        days_to_stress = 0.0
    elif crop_water_demand_mm > 0.0:
        margin_mm = ((soil_moisture_pct - trigger_moisture_pct) / 100.0) * root_depth_mm
        days_to_stress = margin_mm / crop_water_demand_mm
    else:
        days_to_stress = 99.0

    # Urgency tiering
    if depletion_stress or (irrigation_required and is_critical) or (irrigation_required and sm_2d < pwp_pct + 0.25 * awc_pct):
        urgency = "High"
    elif irrigation_required or sm_3d < trigger_moisture_pct or (salinity_risk and depletion_frac >= 0.45):
        urgency = "Medium"
    else:
        urgency = "Low"

    # Suggested gross irrigation depth (accounting for application efficiency; cap excessive volumes)
    gross_depth_mm = (
        round(water_deficit_mm / max(irrigation_efficiency, 0.35), 1)
        if irrigation_required
        else 0.0
    )
    if irrigation_required and salinity_risk and not (soil_moisture_pct > over_moisture_pct):
        # Modest 10% leaching fraction when EC is elevated, subject to groundwater caution
        gross_depth_mm = round(gross_depth_mm * 1.10, 1)

    stage_label = crop_cfg.get("critical_stage", "critical stage") if is_critical else "non-critical stage"

    # Build plain-English recommendation
    rec_parts: list[str] = []
    if irrigation_status == "Over-Irrigated":
        rec_parts.append(
            f"Pause irrigation in {district_name} ({soil_texture} soil, {crop_type.title()}): "
            f"current moisture ({soil_moisture_pct:.1f}%) exceeds the aerated upper limit ({over_moisture_pct:.1f}%), "
            f"risking waterlogging and nitrate leaching."
        )
    elif irrigation_required:
        rec_parts.append(
            f"Irrigate {district_name} ({crop_type.title()}, {stage_label}, {soil_texture} soil): "
            f"net root-zone deficit is {water_deficit_mm:.1f} mm "
            f"(~{gross_depth_mm:.1f} mm gross at {int(irrigation_efficiency * 100)}% application efficiency) "
            f"to refill moisture from {soil_moisture_pct:.1f}% toward field capacity ({fc_pct:.1f}%)."
        )
        if soil_texture == "sandy":
            rec_parts.append("Split into lighter, more frequent doses to minimize deep drainage loss on sandy soil.")
        elif soil_texture == "clayey":
            rec_parts.append("Apply slowly to limit surface runoff and temporary waterlogging on clayey soil.")
    else:
        rec_parts.append(
            f"Hold irrigation in {district_name} ({crop_type.title()}, {soil_texture} soil): "
            f"moisture ({soil_moisture_pct:.1f}%) is within the optimal band ({trigger_moisture_pct:.1f}%–{over_moisture_pct:.1f}%)."
        )
        if effective_rainfall_mm >= 5.0:
            rec_parts.append(f"Recent effective rainfall ({effective_rainfall_mm:.1f} mm) offsets today's {crop_water_demand_mm:.1f} mm crop demand.")

    if salinity_risk:
        rec_parts.append(
            f"Salinity flag (EC={soil_ec:.2f} dS/m >= {SALINITY_EC_THRESHOLD}): "
            f"prefer canal/low-EC water and include a modest leaching fraction (~10%) rather than brackish tubewell water."
        )
    if alkalinity_risk:
        rec_parts.append(
            f"Alkalinity flag (pH={soil_ph:.2f} >= {ALKALINITY_PH_THRESHOLD}): "
            f"evaluate soil gypsum amendment and organic matter incorporation."
        )
    if gw_stress:
        rec_parts.append(
            f"CGWB {cgwb_status} ({extraction_pct:.0f}% extraction): avoid unnecessary flood pumping; prioritize deficit/micro-irrigation."
        )

    # Build quantitative 2-3 day delay impact statement
    if soil_moisture_pct > over_moisture_pct:
        if sm_3d > over_moisture_pct:
            delay_impact = (
                f"Deferring irrigation 2–3 days is beneficial: moisture is projected to drain naturally "
                f"from {soil_moisture_pct:.1f}% to {sm_2d:.1f}% (day 2) and {sm_3d:.1f}% (day 3), "
                f"still above the upper aeration threshold ({over_moisture_pct:.1f}%)."
            )
        else:
            delay_impact = (
                f"Deferring irrigation 2–3 days is beneficial: soil drains from {soil_moisture_pct:.1f}% "
                f"into the optimal band (~{sm_2d:.1f}%–{sm_3d:.1f}%)."
            )
    elif sm_3d <= pwp_pct + 0.15 * awc_pct or depletion_3d >= SEVERE_DEPLETION_FRACTION:
        delay_impact = (
            f"Severe stress if delayed 2–3 days: at {crop_water_demand_mm:.1f} mm/day ETc, moisture drops "
            f"from {soil_moisture_pct:.1f}% to {sm_2d:.1f}% (day 2) and {sm_3d:.1f}% (day 3; "
            f"{depletion_3d * 100:.0f}% depletion), breaching the severe depletion threshold "
            f"(>= {int(SEVERE_DEPLETION_FRACTION * 100)}%) toward permanent wilting point ({pwp_pct:.1f}%) "
            f"with high risk of stomatal closure and yield loss"
            + (f" during the {stage_label} stage." if is_critical else ".")
        )
    elif sm_3d < trigger_moisture_pct:
        delay_impact = (
            f"Moderate stress if delayed 2–3 days: moisture falls from {soil_moisture_pct:.1f}% "
            f"to {sm_2d:.1f}% (day 2) and {sm_3d:.1f}% (day 3; {depletion_3d * 100:.0f}% depletion), "
            f"breaching the {crop_type} trigger ({trigger_moisture_pct:.1f}%) and initiating water stress"
            + (f" in the sensitive {stage_label} stage." if is_critical else ".")
        )
    else:
        delay_impact = (
            f"Low impact if delayed 2–3 days: moisture declines gently from {soil_moisture_pct:.1f}% "
            f"to {sm_2d:.1f}% (day 2) and {sm_3d:.1f}% (day 3; {depletion_3d * 100:.0f}% depletion), "
            f"remaining above the stress trigger ({trigger_moisture_pct:.1f}%)."
        )

    return {
        "irrigation_required": bool(irrigation_required),
        "crop_water_demand_mm": round(crop_water_demand_mm, 2),
        "effective_rainfall_mm": round(effective_rainfall_mm, 2),
        "water_deficit_mm": round(water_deficit_mm, 2),
        "urgency": urgency,
        "recommendation": " ".join(rec_parts),
        "delay_impact": delay_impact,
        # Supporting agronomic diagnostics
        "irrigation_status": irrigation_status,
        "gross_irrigation_mm": gross_depth_mm,
        "soil_texture": soil_texture,
        "crop_type": crop_type,
        "is_critical_stage": is_critical,
        "soil_moisture_pct": round(soil_moisture_pct, 2),
        "trigger_moisture_pct": round(trigger_moisture_pct, 2),
        "field_capacity_pct": round(fc_pct, 2),
        "wilting_point_pct": round(pwp_pct, 2),
        "depletion_fraction": round(depletion_frac, 4),
        "projected_moisture_2d_pct": round(sm_2d, 2),
        "projected_moisture_3d_pct": round(sm_3d, 2),
        "days_to_stress_estimate": round(days_to_stress, 1),
        "active_stress_flags": active_stress_flags,
    }


def main() -> None:
    """Smoke-test the decision engine across representative agronomic regimes."""
    df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])

    cases = [
        ("Under-Irrigated + Critical", df[(df["irrigation_status"] == 0) & (df["is_critical_stage"] == 1)]),
        ("Under-Irrigated + Depletion Stress", df[df["moisture_depletion_stress"] == 1]),
        ("Optimal", df[(df["irrigation_status"] == 1) & (df["salinity_risk"] == 0)]),
        ("Over-Irrigated", df[df["irrigation_status"] == 2]),
        ("Saline + Alkaline + Over-Exploited", df[(df["salinity_risk"] == 1) & (df["alkalinity_risk"] == 1)]),
    ]

    print("=== IRRIGATION DECISION ENGINE SMOKE TEST ===")
    for label, subset in cases:
        if subset.empty:
            print(f"\n[{label}] — no matching row in dataset.")
            continue
        row = subset.iloc[0]
        decision = assess_irrigation_decision(row)
        print(f"\n--- {label} ({row['district_name']} | {row['timestamp'].date()} | {row['soil_texture']} | {row['crop_type']}) ---")
        for key in (
            "irrigation_required",
            "crop_water_demand_mm",
            "effective_rainfall_mm",
            "water_deficit_mm",
            "gross_irrigation_mm",
            "urgency",
            "days_to_stress_estimate",
            "active_stress_flags",
            "recommendation",
            "delay_impact",
        ):
            print(f"  {key:<24}: {decision[key]}")


if __name__ == "__main__":
    main()
