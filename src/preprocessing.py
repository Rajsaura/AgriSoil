"""Preprocess weather data, run a simplified soil-water balance simulation, and engineer features.

Reads ``data/raw/western_up_weather.csv`` and ``configs/regions.yaml``, runs a
mass-conserving daily root-zone soil-water balance differentiated by soil texture
(sandy, loamy, clayey) and crop growth stage (FAO-56 Kc), models gradual salinity
and pH dynamics via solute concentration/leaching, engineers leak-free rolling/lag
agronomic features, and emits decoupled target outputs:

- ``irrigation_status`` (0: Under-Irrigated, 1: Optimal, 2: Over-Irrigated)
- Multi-flag stress indicators: ``salinity_risk``, ``alkalinity_risk``,
  ``groundwater_stress``, ``moisture_depletion_stress``
- Backward-compatible ``risk_label`` / ``risk_name`` (0–3)

Saves the processed dataset to ``data/processed/soil_weather_features.csv``.
"""

from __future__ import annotations

import hashlib
import logging
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "regions.yaml"
WEATHER_PATH = PROJECT_ROOT / "data" / "raw" / "western_up_weather.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "soil_weather_features.csv"

SALINITY_EC_THRESHOLD = 2.2
ALKALINITY_PH_THRESHOLD = 8.4
SEVERE_DEPLETION_FRACTION = 0.65
GROUNDWATER_STRESS_EXTRACTION_PCT = 100.0
RAIN_EC_DS_M = 0.15

# Default soil texture hydraulics if omitted from configs/regions.yaml
DEFAULT_SOIL_TEXTURES: dict[str, dict[str, Any]] = {
    "sandy": {
        "wilting_point_pct": 9.0,
        "field_capacity_pct": 23.0,
        "saturation_pct": 41.0,
        "drainage_coeff": 0.45,
        "infiltration_cap_mm": 55.0,
        "runoff_coeff": 0.15,
        "ec_leach_efficiency": 0.65,
        "salt_retention_factor": 0.85,
        "aeration_margin_pct": 2.0,
    },
    "loamy": {
        "wilting_point_pct": 15.0,
        "field_capacity_pct": 33.0,
        "saturation_pct": 46.0,
        "drainage_coeff": 0.25,
        "infiltration_cap_mm": 32.0,
        "runoff_coeff": 0.35,
        "ec_leach_efficiency": 0.45,
        "salt_retention_factor": 1.00,
        "aeration_margin_pct": 2.0,
    },
    "clayey": {
        "wilting_point_pct": 20.0,
        "field_capacity_pct": 40.0,
        "saturation_pct": 50.0,
        "drainage_coeff": 0.12,
        "infiltration_cap_mm": 18.0,
        "runoff_coeff": 0.55,
        "ec_leach_efficiency": 0.28,
        "salt_retention_factor": 1.20,
        "aeration_margin_pct": 1.5,
    },
}

DEFAULT_DISTRICT_TEXTURE_MAP: dict[str, str] = {
    "up_agra": "sandy",
    "up_gbn": "sandy",
    "up_meerut": "loamy",
    "up_ghaziabad": "loamy",
    "up_baghpat": "loamy",
    "up_bulandshahr": "loamy",
    "up_shamli": "clayey",
    "up_saharanpur": "clayey",
}

DEFAULT_KC_STAGES = {
    "initial": 0.45,
    "development": 0.85,
    "mid": 1.15,
    "late": 0.60,
    "fallow": 0.35,
}

IRRIGATION_STATUS_NAMES = {
    0: "Under-Irrigated",
    1: "Optimal",
    2: "Over-Irrigated",
}

RISK_NAMES = {
    0: "Under-Irrigation",
    1: "Optimal",
    2: "Over-Irrigation",
    3: "Salinity/Alkalinity",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: Path = CONFIG_PATH) -> tuple[str, dict[str, Any]]:
    """Load the active region identifier and its YAML configuration block."""
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as fh:
        full_cfg = yaml.safe_load(fh)

    active_region = full_cfg["active_region"]
    region_cfg = full_cfg["regions"][active_region]
    return active_region, region_cfg


def load_weather(weather_path: Path = WEATHER_PATH) -> pd.DataFrame:
    """Load raw daily weather data and enforce chronological ordering."""
    if not weather_path.exists():
        raise FileNotFoundError(
            f"Raw weather file not found: {weather_path}. Run `python src/fetch_weather.py` first."
        )

    df = pd.read_csv(weather_path, parse_dates=["timestamp"])
    df = df.sort_values(["district_id", "timestamp"]).reset_index(drop=True)
    return df


def _district_seed(region_id: str, district_id: str) -> int:
    """Return a stable, reproducible integer seed for a region/district pair."""
    digest = hashlib.sha256(f"{region_id}:{district_id}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def resolve_soil_texture(district_meta: dict[str, Any], soil_textures_cfg: dict[str, Any]) -> tuple[str, dict[str, float]]:
    """Resolve soil texture label and hydraulic parameters for a district."""
    district_id = str(district_meta["id"])
    raw_texture = district_meta.get("soil_texture") or DEFAULT_DISTRICT_TEXTURE_MAP.get(district_id)
    if not raw_texture:
        # Deterministic fallback across sandy/loamy/clayey
        bucket = _district_seed("texture", district_id) % 3
        raw_texture = ("sandy", "loamy", "clayey")[bucket]

    texture = str(raw_texture).lower()
    if texture not in soil_textures_cfg:
        logger.warning("Unknown soil_texture '%s' for %s; falling back to 'loamy'.", texture, district_id)
        texture = "loamy"

    params = {
        k: float(v)
        for k, v in soil_textures_cfg[texture].items()
        if isinstance(v, (int, float))
    }
    return texture, params


def assign_district_crops(districts: list[dict[str, Any]]) -> dict[str, str]:
    """Assign each district a dominant crop from YAML while balancing coverage."""
    counts: Counter[str] = Counter()
    mapping: dict[str, str] = {}

    for district in districts:
        candidates = district.get("dominant_crops", ["wheat"])
        chosen = min(candidates, key=lambda c: (counts[c], candidates.index(c)))
        mapping[district["id"]] = chosen
        counts[chosen] = counts[chosen] + 1

    return mapping


def _compute_days_after_sowing(timestamps: pd.Series, sowing_months: list[int]) -> np.ndarray:
    """Compute annual cycle days elapsed since the crop's primary sowing month."""
    sow_month = sowing_months[0]
    das_values = np.empty(len(timestamps), dtype=int)

    for i, ts in enumerate(timestamps):
        sow_year = ts.year if ts.month >= sow_month else ts.year - 1
        sow_date = pd.Timestamp(year=sow_year, month=sow_month, day=1)
        das_values[i] = int((ts - sow_date).days)

    return das_values


def compute_crop_coefficient(das: int, crop_cfg: dict[str, Any], is_critical: bool) -> float:
    """Compute FAO-56 stage-based crop coefficient (Kc) from days after sowing."""
    kc_stages = crop_cfg.get("kc_stages", DEFAULT_KC_STAGES)
    season_len = float(crop_cfg.get("season_length_days", 150))

    if is_critical:
        return float(kc_stages["mid"])

    if das < 0 or das > season_len:
        return float(kc_stages.get("fallow", 0.35))

    frac = das / max(season_len, 1.0)
    if frac < 0.15:
        return float(kc_stages["initial"])
    if frac < 0.40:
        # Linear ramp from initial to mid during canopy development
        alpha = (frac - 0.15) / 0.25
        return float(kc_stages["initial"] + alpha * (kc_stages["mid"] - kc_stages["initial"]))
    if frac <= 0.80:
        return float(kc_stages["mid"])
    # Linear decline during late senescence
    alpha = (frac - 0.80) / 0.20
    return float(kc_stages["mid"] + alpha * (kc_stages["late"] - kc_stages["mid"]))


def compute_rainfall_partition(
    rainfall_mm: float,
    sw_prev_mm: float,
    sw_pwp_mm: float,
    sw_sat_mm: float,
    infiltration_cap_mm: float,
    runoff_coeff: float,
) -> tuple[float, float]:
    """Partition daily gross rainfall into infiltration and intensity-excess runoff (mm)."""
    rain = max(0.0, float(rainfall_mm))
    if rain == 0.0:
        return 0.0, 0.0

    wetness_ratio = float(np.clip((sw_prev_mm - sw_pwp_mm) / max(sw_sat_mm - sw_pwp_mm, 1e-6), 0.0, 1.0))
    eff_infil_cap = infiltration_cap_mm * (1.0 - 0.35 * wetness_ratio)

    # Storm intensity runoff above infiltration capacity + mild wet-surface runoff
    intensity_runoff = runoff_coeff * max(0.0, rain - eff_infil_cap)
    wet_surface_runoff = min(rain, eff_infil_cap) * (0.06 * runoff_coeff * wetness_ratio)
    runoff_mm = min(rain, intensity_runoff + wet_surface_runoff)
    infiltrated_mm = rain - runoff_mm
    return infiltrated_mm, runoff_mm


def simulate_district_soil(
    dist_df: pd.DataFrame,
    region_id: str,
    district_meta: dict[str, Any],
    crop_type: str,
    crop_cfg: dict[str, Any],
    soil_texture: str,
    tex_params: dict[str, float],
    gw_weights: dict[str, float],
) -> pd.DataFrame:
    """Simulate daily mass-conserving soil-water balance, gradual salinity/pH, and NPK.

    Root-zone storage ``SW`` (mm) over effective depth ``Z_r`` (mm) evolves daily as:
        SW_t = SW_{t-1} + P_t + I_t - ET_c,t - D_t - R_t
    with ``P_effective,t`` reporting rainfall retained in the root zone after surface
    runoff, ``ET_c,t = Kc * ET0 * Ks * heat_factor``, ``D_t`` gravitational drainage
    above field capacity, ``R_t`` infiltration- and saturation-excess surface runoff,
    and ``I_t`` simulated canal/tubewell irrigation depth.
    Volumetric soil moisture is ``SM_t (%) = 100 * SW_t / Z_r``.
    """
    df = dist_df.sort_values("timestamp").copy().reset_index(drop=True)
    rng = np.random.default_rng(_district_seed(region_id, district_meta["id"]))

    das_min, das_max = crop_cfg["critical_days_after_sowing"]
    sowing_months = crop_cfg["sowing_months"]
    root_depth_mm = float(crop_cfg.get("root_zone_depth_mm", 600.0))
    mad_base = float(crop_cfg.get("mad_fraction", 0.50))

    gw_status = str(district_meta["cgwb_status"])
    gw_weight = float(gw_weights.get(gw_status, 1.0))
    extraction_pct = float(district_meta.get("extraction_pct", 90.0))

    pwp_pct = float(tex_params["wilting_point_pct"])
    fc_pct = float(tex_params["field_capacity_pct"])
    sat_pct = float(tex_params["saturation_pct"])
    drainage_coeff = float(tex_params["drainage_coeff"])
    infil_cap_mm = float(tex_params["infiltration_cap_mm"])
    runoff_coeff = float(tex_params["runoff_coeff"])
    ec_leach_eff = float(tex_params["ec_leach_efficiency"])
    salt_retention = float(tex_params["salt_retention_factor"])
    aeration_margin = float(tex_params.get("aeration_margin_pct", 2.0))

    sw_min = (max(4.0, pwp_pct - 3.5) / 100.0) * root_depth_mm
    sw_pwp = (pwp_pct / 100.0) * root_depth_mm
    sw_fc = (fc_pct / 100.0) * root_depth_mm
    sw_sat = (sat_pct / 100.0) * root_depth_mm
    taw_mm = max(sw_fc - sw_pwp, 1e-6)

    das = _compute_days_after_sowing(df["timestamp"], sowing_months)
    n_days = len(df)

    rain = df["rainfall_mm"].to_numpy(dtype=float)
    et0 = df["et0_mm"].to_numpy(dtype=float)
    temp = df["temp_c"].to_numpy(dtype=float)

    moisture = np.empty(n_days, dtype=float)
    kc_arr = np.empty(n_days, dtype=float)
    p_eff_arr = np.empty(n_days, dtype=float)
    et_c_arr = np.empty(n_days, dtype=float)
    drain_arr = np.empty(n_days, dtype=float)
    runoff_arr = np.empty(n_days, dtype=float)
    irr_arr = np.empty(n_days, dtype=float)
    wb_resid_arr = np.empty(n_days, dtype=float)
    soil_ph = np.empty(n_days, dtype=float)
    soil_ec = np.empty(n_days, dtype=float)
    soil_n = np.empty(n_days, dtype=float)
    soil_p = np.empty(n_days, dtype=float)
    soil_k = np.empty(n_days, dtype=float)

    # District-specific baseline chemistry influenced by groundwater exploitation & texture
    stress_factor = max(0.0, (extraction_pct - 85.0) / 40.0)
    base_ph = float(np.clip(7.52 + 0.95 * stress_factor + 0.12 * (salt_retention - 1.0) + rng.normal(0, 0.14), 7.00, 8.55))
    base_ec = float(np.clip(1.18 + 1.05 * stress_factor + 0.24 * (salt_retention - 1.0) + rng.normal(0, 0.12), 0.70, 2.45))
    irr_ec_base = float(np.clip(1.15 + 2.35 * stress_factor + rng.normal(0, 0.08), 0.80, 3.70))
    irr_ph_base = float(np.clip(7.78 + 1.32 * stress_factor + rng.normal(0, 0.06), 7.35, 9.05))

    base_n = float(np.clip(260.0 + rng.normal(0, 22.0), 195.0, 325.0))
    base_p = float(np.clip(24.0 + rng.normal(0, 4.0), 14.0, 34.0))
    base_k = float(np.clip(215.0 + rng.normal(0, 22.0), 150.0, 280.0))

    # Start near 75% available water capacity
    sw_prev = float(np.clip(sw_pwp + (0.75 + rng.normal(0, 0.06)) * taw_mm, sw_pwp + 0.25 * taw_mm, sw_fc))
    ec_prev = float(np.clip(base_ec + rng.normal(0, 0.06), 0.45, 3.8))
    ph_prev = float(np.clip(base_ph + rng.normal(0, 0.04), 6.4, 9.1))

    dry_streak = 0
    days_since_irr = 7
    wet_surge_days = 0

    for t in range(n_days):
        is_crit = bool(das_min <= das[t] <= das_max)
        kc = compute_crop_coefficient(int(das[t]), crop_cfg, is_crit)
        kc_effective = float(np.clip(kc * (1.0 + rng.normal(0.0, 0.025)), 0.20, 1.40))
        kc_arr[t] = kc_effective

        # 1. Rainfall partitioning into infiltration and intensity-excess runoff
        p_infil, r_infil = compute_rainfall_partition(
            rainfall_mm=rain[t],
            sw_prev_mm=sw_prev,
            sw_pwp_mm=sw_pwp,
            sw_sat_mm=sw_sat,
            infiltration_cap_mm=infil_cap_mm,
            runoff_coeff=runoff_coeff,
        )

        # 2. FAO-56 water-stress coefficient (Ks) throttles ETc below RAW threshold
        dr_prev = max(0.0, sw_fc - sw_prev)
        raw_mm = mad_base * taw_mm
        if dr_prev <= raw_mm:
            ks = 1.0
        else:
            ks = float(np.clip((taw_mm - dr_prev) / max(taw_mm - raw_mm, 1e-6), 0.15, 1.0))

        heat_mult = 1.0 + 0.012 * max(temp[t] - 30.0, 0.0)
        et_c_pot = kc_effective * et0[t] * ks * heat_mult

        # 3. Simulated farmer irrigation events (flood/furrow schedules in Western UP)
        if rain[t] < 1.5:
            dry_streak += 1
        else:
            dry_streak = 0

        rel_avail_prev = (sw_prev - sw_pwp) / taw_mm
        irr_mm = 0.0
        if rel_avail_prev < 0.45 and rain[t] < 2.0 and dry_streak >= 6 and days_since_irr >= 7:
            trigger_prob = 0.16 if is_crit else 0.11
            if rng.random() < trigger_prob:
                deficit_to_fc = max(0.0, sw_fc - sw_prev)
                # Blend adequate refills with occasional flood over-application
                irr_mm = float(np.clip(deficit_to_fc * rng.uniform(0.65, 1.35) + rng.uniform(12.0, 42.0), 25.0, 105.0))
                dry_streak = 0
                days_since_irr = 0
        elif 0.55 <= rel_avail_prev <= 1.08 and rain[t] < 0.8 and days_since_irr >= 8 and rng.random() < 0.085:
            # Routine unmetered canal/tubewell turn creating temporary over-irrigation
            irr_mm = float(rng.uniform(48.0, 88.0))
            days_since_irr = 0

        if irr_mm == 0.0:
            days_since_irr += 1

        # 4. Water balance pre-drainage & saturation-excess surface runoff
        sw_pre_sat = sw_prev + p_infil + irr_mm - et_c_pot
        et_c_actual = et_c_pot
        if sw_pre_sat < sw_min:
            # Cannot transpire below hygroscopic floor; throttle actual ETc to preserve mass balance
            shortfall = sw_min - sw_pre_sat
            et_c_actual = max(0.0, et_c_pot - shortfall)
            sw_pre_sat = sw_min

        r_sat = max(0.0, sw_pre_sat - sw_sat)
        sw_after_sat = sw_pre_sat - r_sat
        total_runoff = r_infil + r_sat
        # Effective rainfall retained (saturation runoff removes rain first, then irrigation tailwater)
        p_eff = max(0.0, p_infil - min(r_sat, p_infil))

        # 5. Deep drainage above field capacity (texture-dependent gravitational rate)
        drain_mm = drainage_coeff * max(0.0, sw_after_sat - sw_fc)
        sw_curr = sw_after_sat - drain_mm

        # Mass-balance closure diagnostic (exact to ~1e-12 mm)
        wb_resid_arr[t] = (sw_curr - sw_prev) - (rain[t] + irr_mm - et_c_actual - drain_mm - total_runoff)

        p_eff_arr[t] = p_eff
        et_c_arr[t] = et_c_actual
        drain_arr[t] = drain_mm
        runoff_arr[t] = total_runoff
        irr_arr[t] = irr_mm

        curr_m = (sw_curr / root_depth_mm) * 100.0
        moisture[t] = curr_m

        if curr_m > (fc_pct + aeration_margin):
            wet_surge_days += 1
        else:
            wet_surge_days = max(0, wet_surge_days - 1)

        # 6. Gradual salinity (EC) solute balance — no abrupt arbitrary spikes
        irr_ec_t = irr_ec_base + float(rng.normal(0.0, 0.03))
        irr_ph_t = irr_ph_base + float(rng.normal(0.0, 0.02))

        # True conservative mixing term for irrigation water salinity + gentle evaporative concentration
        # (prevents unrealistic jumps when applying large flood irrigation volumes)
        ec_add_irr = (irr_mm / root_depth_mm) * (irr_ec_t - ec_prev) * 0.55 * salt_retention
        ec_evap_conc = (et_c_actual / root_depth_mm) * ec_prev * 0.65 * salt_retention
        leach_flux = (drain_mm + 0.25 * p_eff) / root_depth_mm
        ec_leach_loss = ec_leach_eff * leach_flux * max(0.0, ec_prev - RAIN_EC_DS_M) * 2.2
        ec_buffer = 0.012 * (base_ec - ec_prev)
        ec_curr = float(np.clip(
            ec_prev + ec_add_irr + ec_evap_conc - ec_leach_loss + ec_buffer + rng.normal(0.0, 0.010),
            0.35,
            4.20,
        ))
        soil_ec[t] = ec_curr

        # Gradual pH dynamics (mild sodic irrigation & evaporation vs rain/organic buffering)
        ph_add_irr = (irr_mm / root_depth_mm) * (irr_ph_t - ph_prev) * 0.65 * salt_retention
        ph_evap = (et_c_actual / root_depth_mm) * 0.42 * (1.0 + 0.45 * stress_factor)
        ph_leach = ec_leach_eff * leach_flux * max(0.0, ph_prev - 6.8) * 0.95
        ph_buffer = 0.014 * (base_ph - ph_prev)
        ph_curr = float(np.clip(
            ph_prev + ph_add_irr + ph_evap - ph_leach + ph_buffer + rng.normal(0.0, 0.010),
            6.20,
            9.30,
        ))
        soil_ph[t] = ph_curr

        # 7. NPK dynamics with gradual leaching tied to physical drainage & rainfall
        n_leach = 2.2 * wet_surge_days + 0.32 * drain_mm + 0.08 * min(p_eff, 40.0)
        soil_n[t] = float(np.clip(base_n - n_leach + rng.normal(0, 12.0), 110.0, 390.0))
        soil_p[t] = float(np.clip(base_p - 0.10 * wet_surge_days + rng.normal(0, 2.2), 8.0, 48.0))
        soil_k[t] = float(np.clip(base_k - 0.35 * wet_surge_days - 0.05 * drain_mm + rng.normal(0, 11.0), 100.0, 340.0))

        sw_prev = sw_curr
        ec_prev = ec_curr
        ph_prev = ph_curr

    df["region_id"] = region_id
    df["crop_type"] = crop_type
    df["soil_texture"] = soil_texture
    df["extraction_pct"] = extraction_pct
    df["gw_stress_weight"] = gw_weight
    df["root_zone_depth_mm"] = root_depth_mm
    df["wilting_point_pct"] = pwp_pct
    df["field_capacity_pct"] = fc_pct
    df["saturation_pct"] = sat_pct
    df["days_after_sowing"] = das
    df["crop_kc"] = np.round(kc_arr, 3)
    df["p_effective_mm"] = np.round(p_eff_arr, 2)
    df["et_c_mm"] = np.round(et_c_arr, 2)
    df["deep_drainage_mm"] = np.round(drain_arr, 2)
    df["surface_runoff_mm"] = np.round(runoff_arr, 2)
    df["irrigation_mm"] = np.round(irr_arr, 2)
    df["water_balance_residual_mm"] = np.round(wb_resid_arr, 6)
    df["soil_moisture_pct"] = np.round(moisture, 2)
    df["soil_ph"] = np.round(soil_ph, 2)
    df["soil_ec_ds_m"] = np.round(soil_ec, 3)
    df["soil_n"] = np.round(soil_n, 1)
    df["soil_p"] = np.round(soil_p, 1)
    df["soil_k"] = np.round(soil_k, 1)
    return df


def engineer_features(df: pd.DataFrame, crops_cfg: dict[str, Any]) -> pd.DataFrame:
    """Compute leak-free per-district time-series, depletion, and crop-stage features."""
    df = df.sort_values(["district_id", "timestamp"]).copy().reset_index(drop=True)
    grp = df.groupby("district_id", sort=False)

    df["moisture_drying_rate"] = grp["soil_moisture_pct"].diff(1).fillna(0.0)
    df["ec_daily_change"] = grp["soil_ec_ds_m"].diff(1).fillna(0.0)
    df["rolling_3d_rain_mm"] = grp["rainfall_mm"].transform(
        lambda s: s.rolling(3, min_periods=1).sum()
    )
    df["rolling_3d_et0_mm"] = grp["et0_mm"].transform(
        lambda s: s.rolling(3, min_periods=1).sum()
    )
    df["water_balance_3d"] = df["rolling_3d_rain_mm"] - df["rolling_3d_et0_mm"]

    # Texture-relative soil water status (FAO-56 root-zone depletion fraction Dr / TAW)
    awc_pct = (df["field_capacity_pct"] - df["wilting_point_pct"]).clip(lower=1e-6)
    df["available_water_pct"] = ((df["soil_moisture_pct"] - df["wilting_point_pct"]) / awc_pct).clip(0.0, 1.5)
    df["depletion_fraction"] = ((df["field_capacity_pct"] - df["soil_moisture_pct"]) / awc_pct).clip(0.0, 1.5)

    crit_low = df["crop_type"].map(lambda c: crops_cfg[c]["critical_days_after_sowing"][0])
    crit_high = df["crop_type"].map(lambda c: crops_cfg[c]["critical_days_after_sowing"][1])
    df["is_critical_stage"] = (
        (df["days_after_sowing"] >= crit_low) & (df["days_after_sowing"] <= crit_high)
    ).astype(int)

    for col in (
        "moisture_drying_rate",
        "rolling_3d_rain_mm",
        "rolling_3d_et0_mm",
        "water_balance_3d",
    ):
        df[col] = df[col].round(2)
    for col in ("ec_daily_change", "available_water_pct", "depletion_fraction"):
        df[col] = df[col].round(4)

    return df


def assign_decoupled_labels(
    df: pd.DataFrame,
    crops_cfg: dict[str, Any],
    soil_textures_cfg: dict[str, Any],
) -> pd.DataFrame:
    """Assign decoupled irrigation status, multi-flag stress indicators, and legacy risk_label."""
    df = df.copy()

    mad_normal = df["crop_type"].map(lambda c: float(crops_cfg[c].get("mad_fraction", 0.50)))
    mad_crit = df["crop_type"].map(lambda c: float(crops_cfg[c].get("critical_mad_fraction", 0.38)))
    mad_eff = np.where(df["is_critical_stage"] == 1, mad_crit, mad_normal)

    aeration_margin = df["soil_texture"].map(
        lambda tex: float(soil_textures_cfg.get(tex, DEFAULT_SOIL_TEXTURES["loamy"]).get("aeration_margin_pct", 2.0))
    )

    awc_pct = df["field_capacity_pct"] - df["wilting_point_pct"]
    effective_min_pct = df["wilting_point_pct"] + (1.0 - mad_eff) * awc_pct
    effective_max_pct = df["field_capacity_pct"] + aeration_margin

    # Decoupled Target A: irrigation_status (0=Under-Irrigated, 1=Optimal, 2=Over-Irrigated)
    under_mask = df["soil_moisture_pct"] < effective_min_pct
    over_mask = df["soil_moisture_pct"] > effective_max_pct
    df["irrigation_status"] = np.select(
        [under_mask, over_mask],
        [0, 2],
        default=1,
    ).astype(int)
    df["irrigation_status_name"] = df["irrigation_status"].map(IRRIGATION_STATUS_NAMES)

    # Decoupled Target B: independent multi-flag soil stress indicators (0/1)
    df["salinity_risk"] = (df["soil_ec_ds_m"] >= SALINITY_EC_THRESHOLD).astype(int)
    df["alkalinity_risk"] = (df["soil_ph"] >= ALKALINITY_PH_THRESHOLD).astype(int)
    df["groundwater_stress"] = (
        (df["extraction_pct"] >= GROUNDWATER_STRESS_EXTRACTION_PCT)
        | (df["cgwb_status"] == "Over-Exploited")
    ).astype(int)
    df["moisture_depletion_stress"] = (df["depletion_fraction"] >= SEVERE_DEPLETION_FRACTION).astype(int)

    # Backward-compatible composite risk_label (0-3)
    chem_stress_mask = (df["salinity_risk"] == 1) | (df["alkalinity_risk"] == 1)
    df["risk_label"] = np.select(
        [chem_stress_mask, df["irrigation_status"] == 0, df["irrigation_status"] == 2],
        [3, 0, 2],
        default=1,
    ).astype(int)
    df["risk_name"] = df["risk_label"].map(RISK_NAMES)
    return df


def run_preprocessing(
    config_path: Path = CONFIG_PATH,
    weather_path: Path = WEATHER_PATH,
    output_path: Path = OUTPUT_PATH,
) -> pd.DataFrame:
    """Run the full preprocessing, water-balance simulation, and labeling pipeline."""
    active_region, region_cfg = load_config(config_path)
    weather_df = load_weather(weather_path)

    districts = region_cfg["districts"]
    crops_cfg = region_cfg["crops"]
    gw_weights = region_cfg["groundwater_stress_weights"]
    soil_textures_cfg = region_cfg.get("soil_textures", DEFAULT_SOIL_TEXTURES)

    district_meta_map = {d["id"]: d for d in districts}
    crop_map = assign_district_crops(districts)
    texture_map = {
        d["id"]: resolve_soil_texture(d, soil_textures_cfg)
        for d in districts
    }
    logger.info("Region '%s' crop assignments   : %s", active_region, crop_map)
    logger.info("Region '%s' texture assignments: %s", active_region, {k: v[0] for k, v in texture_map.items()})

    simulated_frames: list[pd.DataFrame] = []
    for district_id, dist_df in weather_df.groupby("district_id", sort=True):
        if district_id not in district_meta_map:
            logger.warning("Skipping unconfigured district_id '%s'.", district_id)
            continue
        meta = district_meta_map[district_id]
        tex_name, tex_params = texture_map[district_id]
        sim_df = simulate_district_soil(
            dist_df=dist_df,
            region_id=active_region,
            district_meta=meta,
            crop_type=crop_map[district_id],
            crop_cfg=crops_cfg[crop_map[district_id]],
            soil_texture=tex_name,
            tex_params=tex_params,
            gw_weights=gw_weights,
        )
        simulated_frames.append(sim_df)

    df = pd.concat(simulated_frames, ignore_index=True)
    df = engineer_features(df, crops_cfg)
    df = assign_decoupled_labels(df, crops_cfg, soil_textures_cfg)

    num_cols = df.select_dtypes(include=[np.number]).columns
    if df[num_cols].isna().any().any():
        df[num_cols] = df.groupby("district_id")[num_cols].transform(lambda s: s.ffill().bfill())

    output_cols = [
        # Identification & metadata
        "timestamp",
        "region_id",
        "district_id",
        "district_name",
        "cgwb_status",
        "extraction_pct",
        "gw_stress_weight",
        "crop_type",
        "soil_texture",
        "root_zone_depth_mm",
        "wilting_point_pct",
        "field_capacity_pct",
        "saturation_pct",
        "days_after_sowing",
        "is_critical_stage",
        "crop_kc",
        # Real weather (Open-Meteo Archive API)
        "temp_c",
        "rainfall_mm",
        "et0_mm",
        "wind_speed_kmh",
        # Simulated soil-water balance components
        "p_effective_mm",
        "et_c_mm",
        "deep_drainage_mm",
        "surface_runoff_mm",
        "irrigation_mm",
        "water_balance_residual_mm",
        "soil_moisture_pct",
        "available_water_pct",
        "depletion_fraction",
        # Engineered rolling / lag features
        "moisture_drying_rate",
        "rolling_3d_rain_mm",
        "rolling_3d_et0_mm",
        "water_balance_3d",
        # Simulated soil chemistry & nutrients
        "soil_ph",
        "soil_ec_ds_m",
        "ec_daily_change",
        "soil_n",
        "soil_p",
        "soil_k",
        # Decoupled targets
        "irrigation_status",
        "irrigation_status_name",
        "salinity_risk",
        "alkalinity_risk",
        "groundwater_stress",
        "moisture_depletion_stress",
        # Backward-compatible composite target
        "risk_label",
        "risk_name",
    ]
    df = df[output_cols].sort_values(["district_id", "timestamp"]).reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, date_format="%Y-%m-%d")
    logger.info("Saved processed dataset to %s (%d rows, %d cols)", output_path, len(df), len(df.columns))
    return df


def main() -> None:
    """Execute preprocessing pipeline and print scientific validation diagnostics."""
    df = run_preprocessing()

    print("\n=== UPGRADE PHASE 1: PREPROCESSING VERIFICATION ===")
    print(f"Output path : {OUTPUT_PATH}")
    print(f"df.shape    : {df.shape}")
    print(f"Null total  : {int(df.isna().sum().sum())}")
    print(f"Max |water balance residual| (mm): {df['water_balance_residual_mm'].abs().max():.6f}")
    print(f"Max |daily EC change| (dS/m)     : {df['ec_daily_change'].abs().max():.4f}")
    print(f"Mean |daily EC change| (dS/m)    : {df['ec_daily_change'].abs().mean():.4f}")

    print("\nSoil texture moisture summary (%):")
    print(df.groupby("soil_texture")[["soil_moisture_pct", "p_effective_mm", "deep_drainage_mm", "surface_runoff_mm", "soil_ec_ds_m", "soil_ph"]].agg(["mean", "min", "max"]).round(2).to_string())

    print("\nirrigation_status class distribution (decoupled):")
    vc_irr = df["irrigation_status"].value_counts().sort_index()
    for label, count in vc_irr.items():
        print(f"  {label} ({IRRIGATION_STATUS_NAMES[label]:<16}): {count:5d} ({100.0 * count / len(df):5.2f}%)")

    print("\nMulti-flag soil stress indicator prevalence:")
    for col in ("salinity_risk", "alkalinity_risk", "groundwater_stress", "moisture_depletion_stress"):
        cnt = int(df[col].sum())
        print(f"  {col:<27}: {cnt:5d} ({100.0 * cnt / len(df):5.2f}%)")

    print("\nLegacy risk_label class distribution (backward compatible):")
    vc_risk = df["risk_label"].value_counts().sort_index()
    for label, count in vc_risk.items():
        print(f"  {label} ({RISK_NAMES[label]:<19}): {count:5d} ({100.0 * count / len(df):5.2f}%)")


if __name__ == "__main__":
    main()
