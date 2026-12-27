"""Cached data/model services delegating all ML and agronomic logic to ``src/``."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.decision_engine import assess_irrigation_decision
from src.eda_engine import (
    cluster_soil_regimes,
    compute_correlations,
    decompose_moisture_series,
    detect_anomalies,
)
from src.model_train import (
    BEST_MODEL_PATH,
    FEATURE_META_PATH,
    IRR_FEATURE_META_PATH,
    IRR_MODEL_PATH,
    METRICS_PATH,
)
from src.preprocessing import (
    CONFIG_PATH,
    DEFAULT_SOIL_TEXTURES,
    IRRIGATION_STATUS_NAMES,
    OUTPUT_PATH as PROCESSED_DATA_PATH,
    assign_district_crops,
)
from src.risk_predictor import (
    explain_prediction,
    load_artifacts,
    load_calibrated_model,
    predict_irrigation_status,
    predict_risk,
)
from src.simulator import run_what_if

from .schemas import FieldStateInput

SYNTHETIC_BENCHMARK_NOTE = (
    "Soil moisture, chemistry, NPK, and risk/status labels are simulated via physics-inspired "
    "rules driven by real Open-Meteo weather and CGWB district metadata."
)


class DistrictNotFoundError(LookupError):
    """Raised when a requested district_id is not present in configuration or dataset."""


class RecordNotFoundError(LookupError):
    """Raised when a requested district/date slice has no matching record."""


# --- Simple mtime-aware module caches ---
_CONFIG_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_DATASET_CACHE: dict[str, tuple[float, pd.DataFrame]] = {}
_METRICS_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_EDA_GLOBAL_CACHE: dict[str, tuple[float, str, dict[str, Any]]] = {}


def _clean_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return f


def _serialize_value(val: Any) -> Any:
    if isinstance(val, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(val).strftime("%Y-%m-%d")
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating, float)):
        return _clean_float(val)
    if isinstance(val, (np.bool_, bool)):
        return bool(val)
    if pd.isna(val):
        return None
    return val


def _row_to_clean_dict(row: pd.Series | dict[str, Any]) -> dict[str, Any]:
    items = row.to_dict().items() if isinstance(row, pd.Series) else row.items()
    return {str(k): _serialize_value(v) for k, v in items}


def load_config_cached(config_path: Path = CONFIG_PATH) -> dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(f"Config file missing: {config_path}")
    mtime = config_path.stat().st_mtime
    key = str(config_path)
    if key in _CONFIG_CACHE and _CONFIG_CACHE[key][0] == mtime:
        return _CONFIG_CACHE[key][1]
    with config_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    _CONFIG_CACHE[key] = (mtime, cfg)
    return cfg


def load_dataset_cached(data_path: Path = PROCESSED_DATA_PATH) -> pd.DataFrame:
    if not data_path.exists():
        raise FileNotFoundError(f"Processed dataset missing: {data_path}. Run `python src/preprocessing.py`.")
    mtime = data_path.stat().st_mtime
    key = str(data_path)
    if key in _DATASET_CACHE and _DATASET_CACHE[key][0] == mtime:
        return _DATASET_CACHE[key][1]
    df = pd.read_csv(data_path, parse_dates=["timestamp"])
    df = df.sort_values(["district_id", "timestamp"]).reset_index(drop=True)
    _DATASET_CACHE[key] = (mtime, df)
    return df


def load_metrics_cached(metrics_path: Path = METRICS_PATH) -> dict[str, Any]:
    if not metrics_path.exists():
        raise FileNotFoundError(f"Model metrics missing: {metrics_path}. Run `python src/model_train.py`.")
    mtime = metrics_path.stat().st_mtime
    key = str(metrics_path)
    if key in _METRICS_CACHE and _METRICS_CACHE[key][0] == mtime:
        return _METRICS_CACHE[key][1]
    with metrics_path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    _METRICS_CACHE[key] = (mtime, payload)
    return payload


def _get_active_region_cfg() -> tuple[str, dict[str, Any]]:
    full_cfg = load_config_cached()
    active_region = str(full_cfg["active_region"])
    return active_region, full_cfg["regions"][active_region]


def _validate_district_id(district_id: str) -> None:
    df = load_dataset_cached()
    _, region_cfg = _get_active_region_cfg()
    cfg_ids = {str(d["id"]) for d in region_cfg.get("districts", [])}
    data_ids = set(df["district_id"].astype(str).unique().tolist())
    if district_id not in (cfg_ids | data_ids):
        raise DistrictNotFoundError(
            f"Unknown district_id '{district_id}'. Valid districts: {sorted(data_ids)}"
        )


def get_health_payload() -> dict[str, Any]:
    df = load_dataset_cached()
    metrics = load_metrics_cached()

    model_specs = [
        ("risk_label", BEST_MODEL_PATH, FEATURE_META_PATH),
        ("irrigation_status", IRR_MODEL_PATH, IRR_FEATURE_META_PATH),
    ]
    model_items: list[dict[str, Any]] = []
    all_ok = True
    for target, m_path, meta_path in model_specs:
        try:
            _, meta = load_artifacts(m_path, meta_path)
            cal = load_calibrated_model(m_path, metadata=meta)
            model_items.append({
                "target": target,
                "loaded": True,
                "best_model_name": meta.get("best_model_name"),
                "calibrated_loaded": cal is not None,
                "split_cutoff_date": meta.get("split_cutoff_date"),
            })
        except FileNotFoundError:
            all_ok = False
            model_items.append({
                "target": target,
                "loaded": False,
                "best_model_name": None,
                "calibrated_loaded": False,
                "split_cutoff_date": None,
            })

    return {
        "status": "ok" if all_ok else "degraded",
        "dataset_rows": int(len(df)),
        "dataset_columns": int(len(df.columns)),
        "districts_count": int(df["district_id"].nunique()),
        "date_range": (
            df["timestamp"].min().strftime("%Y-%m-%d"),
            df["timestamp"].max().strftime("%Y-%m-%d"),
        ),
        "models": model_items,
        "metric_label": str(metrics.get("metric_label", "synthetic-label benchmark performance")),
    }


def get_regions_payload() -> dict[str, Any]:
    full_cfg = load_config_cached()
    df = load_dataset_cached()
    active_region = str(full_cfg["active_region"])

    regions_out: list[dict[str, Any]] = []
    for region_id, rcfg in full_cfg.get("regions", {}).items():
        districts_raw = rcfg.get("districts", [])
        assigned_crops = assign_district_crops(districts_raw) if districts_raw else {}
        textures_raw = rcfg.get("soil_textures", DEFAULT_SOIL_TEXTURES)

        crops_out = [
            {"id": cid, **cdata}
            for cid, cdata in rcfg.get("crops", {}).items()
        ]
        textures_out = [
            {"id": tid, **tdata}
            for tid, tdata in textures_raw.items()
        ]
        districts_out = []
        for d in districts_raw:
            did = str(d["id"])
            # Prefer soil_texture from YAML, falling back to dataset value
            tex = d.get("soil_texture")
            if not tex and did in set(df["district_id"]):
                tex = str(df.loc[df["district_id"] == did, "soil_texture"].iloc[0])
            districts_out.append({
                "id": did,
                "name": str(d["name"]),
                "lat": float(d["lat"]),
                "lon": float(d["lon"]),
                "cgwb_status": str(d["cgwb_status"]),
                "extraction_pct": _clean_float(d.get("extraction_pct")),
                "soil_texture": str(tex or "loamy"),
                "dominant_crops": list(d.get("dominant_crops", [])),
                "assigned_crop": assigned_crops.get(did),
            })

        regions_out.append({
            "id": str(region_id),
            "name": str(rcfg["name"]),
            "agro_zone": str(rcfg["agro_zone"]),
            "default_soil_type": str(rcfg.get("default_soil_type", "")),
            "groundwater_stress_weights": {
                k: float(v) for k, v in rcfg.get("groundwater_stress_weights", {}).items()
            },
            "soil_textures": textures_out,
            "crops": crops_out,
            "districts": districts_out,
        })

    return {"active_region": active_region, "regions": regions_out}


def get_overview_payload(district_id: str | None = None, window_days: int = 180) -> dict[str, Any]:
    df = load_dataset_cached()
    if district_id is not None:
        _validate_district_id(district_id)
        sub = df[df["district_id"] == district_id].sort_values("timestamp").reset_index(drop=True)
        if sub.empty:
            raise RecordNotFoundError(f"No data found for district_id '{district_id}'.")
        scope = "district"
        unique_dates = sub["timestamp"].sort_values().unique()
        cutoff_dates = unique_dates[-window_days:]
        win_df = sub[sub["timestamp"].isin(cutoff_dates)].copy()

        latest_row = sub.iloc[-1]
        decision = assess_irrigation_decision(latest_row)

        trend_series = [
            {
                "date": row["timestamp"].strftime("%Y-%m-%d"),
                "soil_moisture_pct": round(float(row["soil_moisture_pct"]), 2),
                "rainfall_mm": round(float(row["rainfall_mm"]), 2),
                "et0_mm": round(float(row["et0_mm"]), 2),
                "temp_c": round(float(row["temp_c"]), 2),
                "soil_ec_ds_m": round(float(row["soil_ec_ds_m"]), 3),
                "p_effective_mm": round(float(row["p_effective_mm"]), 2),
                "et_c_mm": round(float(row["et_c_mm"]), 2),
            }
            for _, row in win_df.iterrows()
        ]
        kpis = {
            "scope": scope,
            "latest_date": latest_row["timestamp"].strftime("%Y-%m-%d"),
            "district_id": str(latest_row["district_id"]),
            "district_name": str(latest_row["district_name"]),
            "crop_type": str(latest_row["crop_type"]),
            "soil_texture": str(latest_row["soil_texture"]),
            "cgwb_status": str(latest_row["cgwb_status"]),
            "extraction_pct": round(float(latest_row["extraction_pct"]), 1),
            "avg_soil_moisture_pct": round(float(win_df["soil_moisture_pct"].mean()), 2),
            "latest_soil_moisture_pct": round(float(latest_row["soil_moisture_pct"]), 2),
            "avg_temp_c": round(float(win_df["temp_c"].mean()), 2),
            "avg_et0_mm": round(float(win_df["et0_mm"].mean()), 2),
            "total_rainfall_mm": round(float(win_df["rainfall_mm"].sum()), 2),
            "avg_soil_ec_ds_m": round(float(win_df["soil_ec_ds_m"].mean()), 3),
            "avg_soil_ph": round(float(win_df["soil_ph"].mean()), 2),
            "latest_irrigation_status": str(latest_row["irrigation_status_name"]),
            "latest_urgency": str(decision["urgency"]),
        }
        active_latest_flags = list(decision["active_stress_flags"])
        source_total = sub
    else:
        scope = "region"
        unique_dates = np.sort(df["timestamp"].unique())
        cutoff_dates = unique_dates[-window_days:]
        win_df = df[df["timestamp"].isin(cutoff_dates)].copy()

        daily_agg = (
            win_df.groupby("timestamp", as_index=False)
            .agg(
                soil_moisture_pct=("soil_moisture_pct", "mean"),
                rainfall_mm=("rainfall_mm", "mean"),
                et0_mm=("et0_mm", "mean"),
                temp_c=("temp_c", "mean"),
                soil_ec_ds_m=("soil_ec_ds_m", "mean"),
                p_effective_mm=("p_effective_mm", "mean"),
                et_c_mm=("et_c_mm", "mean"),
            )
            .sort_values("timestamp")
        )
        latest_day = df[df["timestamp"] == df["timestamp"].max()]
        trend_series = [
            {
                "date": row["timestamp"].strftime("%Y-%m-%d"),
                "soil_moisture_pct": round(float(row["soil_moisture_pct"]), 2),
                "rainfall_mm": round(float(row["rainfall_mm"]), 2),
                "et0_mm": round(float(row["et0_mm"]), 2),
                "temp_c": round(float(row["temp_c"]), 2),
                "soil_ec_ds_m": round(float(row["soil_ec_ds_m"]), 3),
                "p_effective_mm": round(float(row["p_effective_mm"]), 2),
                "et_c_mm": round(float(row["et_c_mm"]), 2),
            }
            for _, row in daily_agg.iterrows()
        ]
        kpis = {
            "scope": scope,
            "latest_date": df["timestamp"].max().strftime("%Y-%m-%d"),
            "avg_soil_moisture_pct": round(float(win_df["soil_moisture_pct"].mean()), 2),
            "latest_soil_moisture_pct": round(float(latest_day["soil_moisture_pct"].mean()), 2),
            "avg_temp_c": round(float(win_df["temp_c"].mean()), 2),
            "avg_et0_mm": round(float(win_df["et0_mm"].mean()), 2),
            "total_rainfall_mm": round(float(daily_agg["rainfall_mm"].sum()), 2),
            "avg_soil_ec_ds_m": round(float(win_df["soil_ec_ds_m"].mean()), 3),
            "avg_soil_ph": round(float(win_df["soil_ph"].mean()), 2),
        }
        active_latest_flags = [
            flag
            for flag in ("salinity_risk", "alkalinity_risk", "groundwater_stress", "moisture_depletion_stress")
            if int(latest_day[flag].sum()) > 0
        ]
        source_total = df

    vc_irr = source_total["irrigation_status"].value_counts().to_dict()
    irr_dist = {
        label: int(vc_irr.get(code, 0))
        for code, label in IRRIGATION_STATUS_NAMES.items()
    }

    def _stress_counts(frame: pd.DataFrame) -> dict[str, int]:
        return {
            "salinity_risk": int(frame["salinity_risk"].sum()),
            "alkalinity_risk": int(frame["alkalinity_risk"].sum()),
            "groundwater_stress": int(frame["groundwater_stress"].sum()),
            "moisture_depletion_stress": int(frame["moisture_depletion_stress"].sum()),
        }

    return {
        "scope": scope,
        "district_id": district_id,
        "window_days": int(len(cutoff_dates)),
        "total_records": int(len(source_total)),
        "kpis": kpis,
        "trend_series": trend_series,
        "irrigation_status_distribution": irr_dist,
        "stress_counts_window": _stress_counts(win_df),
        "stress_counts_total": _stress_counts(source_total),
        "active_latest_flags": active_latest_flags,
        "data_note": SYNTHETIC_BENCHMARK_NOTE,
    }


def _compute_cached_eda_bundle(scope_key: str, source_df: pd.DataFrame) -> dict[str, Any]:
    mtime = PROCESSED_DATA_PATH.stat().st_mtime if PROCESSED_DATA_PATH.exists() else 0.0
    cached = _EDA_GLOBAL_CACHE.get(scope_key)
    if cached and cached[0] == mtime and cached[1] == scope_key:
        return cached[2]

    anom_df, _ = detect_anomalies(source_df)
    corr_df, lag_df, _ = compute_correlations(source_df)
    clustered_df, cluster_summary, _ = cluster_soil_regimes(source_df, n_clusters=3)

    # Deterministic balanced subsample of PCA points for lightweight JSON rendering
    max_pca_points = 600
    if len(clustered_df) > max_pca_points:
        step = max(1, len(clustered_df) // max_pca_points)
        sampled_df = clustered_df.iloc[::step].head(max_pca_points)
    else:
        sampled_df = clustered_df

    bundle = {
        "anom_df": anom_df,
        "corr_df": corr_df,
        "lag_df": lag_df,
        "cluster_summary": cluster_summary,
        "sampled_pca": sampled_df,
        "total_pca_points": int(len(clustered_df)),
    }
    _EDA_GLOBAL_CACHE[scope_key] = (mtime, scope_key, bundle)
    return bundle


def get_eda_payload(district_id: str | None = None, decomp_days: int = 365) -> dict[str, Any]:
    df = load_dataset_cached()
    if district_id is not None:
        _validate_district_id(district_id)
        selected_id = district_id
        scope = "district"
        source_df = df[df["district_id"] == selected_id].sort_values("timestamp").reset_index(drop=True)
    else:
        selected_id = str(df["district_id"].iloc[0])
        scope = "region"
        source_df = df

    district_name = str(df.loc[df["district_id"] == selected_id, "district_name"].iloc[0])
    bundle = _compute_cached_eda_bundle(scope_key=f"{scope}:{selected_id if scope == 'district' else 'all'}", source_df=source_df)

    # Anomalies
    anom_df = bundle["anom_df"]
    flagged_df = anom_df[anom_df["is_anomaly"]].sort_values("timestamp", ascending=False).head(50)
    reason_counts = {str(k): int(v) for k, v in anom_df["anomaly_reason"].value_counts().to_dict().items()}
    recent_flagged = [
        {
            "timestamp": row["timestamp"].strftime("%Y-%m-%d"),
            "district_id": str(row["district_id"]),
            "district_name": str(row["district_name"]),
            "soil_moisture_pct": round(float(row["soil_moisture_pct"]), 2),
            "moisture_drying_rate": round(float(row["moisture_drying_rate"]), 2),
            "temp_c": round(float(row["temp_c"]), 2),
            "et0_mm": round(float(row["et0_mm"]), 2),
            "anomaly_reason": str(row["anomaly_reason"]),
        }
        for _, row in flagged_df.iterrows()
    ]

    # Correlations & lags
    corr_df = bundle["corr_df"]
    corr_features = list(corr_df.columns)
    corr_matrix = [[_clean_float(v) for v in row] for row in corr_df.to_numpy()]
    lag_items = [
        {
            "driver_day_t": str(r["driver_day_t"]),
            "target": str(r["target"]),
            "lag_days": str(r["lag_days"]),
            "pearson_r": _clean_float(r["pearson_r"]),
        }
        for _, r in bundle["lag_df"].iterrows()
    ]

    # Reuse src/eda_engine.decompose_moisture_series directly (no duplicate statsmodels call)
    decomp_fig = decompose_moisture_series(df, district_id=selected_id, period=30)
    trace_by_name = {trace.name: trace for trace in decomp_fig.data}
    obs_trace = trace_by_name["Observed"]
    dates = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in obs_trace.x]
    obs_vals = [_clean_float(v) for v in obs_trace.y]
    trend_vals = [_clean_float(v) for v in trace_by_name["Trend"].y]
    seas_vals = [_clean_float(v) for v in trace_by_name["Seasonal"].y]
    resid_vals = [_clean_float(v) for v in trace_by_name["Residual"].y]
    all_points = [
        {
            "date": d,
            "observed": round(o, 3) if o is not None else None,
            "trend": round(t, 3) if t is not None else None,
            "seasonal": round(s, 3) if s is not None else None,
            "residual": round(r, 3) if r is not None else None,
        }
        for d, o, t, s, r in zip(dates, obs_vals, trend_vals, seas_vals, resid_vals)
    ]
    decomp_points = all_points[-decomp_days:] if decomp_days > 0 else all_points

    # PCA clusters
    cluster_summary = [
        {
            "regime_cluster": int(r["regime_cluster"]),
            "regime_name": str(r["regime_name"]),
            "count": int(r["count"]),
            "share_pct": float(r["share_pct"]),
            "soil_moisture_pct": float(r["soil_moisture_pct"]),
            "moisture_drying_rate": float(r["moisture_drying_rate"]),
            "et0_mm": float(r["et0_mm"]),
            "temp_c": float(r["temp_c"]),
            "water_balance_3d": float(r["water_balance_3d"]),
            "soil_ec_ds_m": float(r["soil_ec_ds_m"]),
        }
        for _, r in bundle["cluster_summary"].iterrows()
    ]
    sampled_points = [
        {
            "pca_1": float(r["pca_1"]),
            "pca_2": float(r["pca_2"]),
            "regime_cluster": int(r["regime_cluster"]),
            "regime_name": str(r["regime_name"]),
            "district_id": str(r["district_id"]),
            "district_name": str(r["district_name"]),
            "timestamp": pd.Timestamp(r["timestamp"]).strftime("%Y-%m-%d"),
            "soil_moisture_pct": round(float(r["soil_moisture_pct"]), 2),
            "et0_mm": round(float(r["et0_mm"]), 2),
            "soil_ec_ds_m": round(float(r["soil_ec_ds_m"]), 3),
        }
        for _, r in bundle["sampled_pca"].iterrows()
    ]

    return {
        "district_id": selected_id,
        "district_name": district_name,
        "scope": scope,
        "anomalies": {
            "total_records": int(len(anom_df)),
            "total_flagged": int(anom_df["is_anomaly"].sum()),
            "counts_by_reason": reason_counts,
            "recent_flagged": recent_flagged,
        },
        "correlation_matrix": {
            "features": corr_features,
            "matrix": corr_matrix,
        },
        "lag_correlations": lag_items,
        "seasonal_decomposition": {
            "district_id": selected_id,
            "district_name": district_name,
            "period": 30,
            "points": decomp_points,
        },
        "clusters": {
            "summary": cluster_summary,
            "sampled_points": sampled_points,
            "total_points": bundle["total_pca_points"],
        },
    }


def resolve_state_row(state_input: FieldStateInput) -> dict[str, Any]:
    """Resolve a FieldStateInput into a complete field state dictionary."""
    df = load_dataset_cached()

    if state_input.district_id is not None:
        _validate_district_id(state_input.district_id)
        dist_df = df[df["district_id"] == state_input.district_id].sort_values("timestamp")
        if dist_df.empty:
            raise RecordNotFoundError(f"No records available for district_id '{state_input.district_id}'.")
        if state_input.date is not None:
            target_ts = pd.to_datetime(state_input.date, errors="coerce")
            if pd.isna(target_ts):
                raise ValueError(f"Invalid date format '{state_input.date}'. Expected YYYY-MM-DD.")
            match = dist_df[dist_df["timestamp"] == target_ts]
            if match.empty:
                raise RecordNotFoundError(
                    f"No record found for district_id '{state_input.district_id}' on {state_input.date}."
                )
            base_row = match.iloc[0].to_dict()
        else:
            base_row = dist_df.iloc[-1].to_dict()
    else:
        # Standalone field payload defaults to median-like Western UP loamy wheat baseline
        base_row = {
            "district_id": "custom_field",
            "district_name": "Custom Field",
            "crop_type": "wheat",
            "soil_texture": "loamy",
            "cgwb_status": "Critical",
            "extraction_pct": 95.0,
            "gw_stress_weight": 1.25,
            "days_after_sowing": 30,
            "is_critical_stage": 0,
            "temp_c": 25.0,
            "rainfall_mm": 0.0,
            "et0_mm": 4.0,
            "wind_speed_kmh": 12.0,
            "soil_moisture_pct": 28.0,
            "moisture_drying_rate": -0.3,
            "rolling_3d_rain_mm": 0.0,
            "rolling_3d_et0_mm": 12.0,
            "water_balance_3d": -12.0,
            "soil_ph": 7.7,
            "soil_ec_ds_m": 1.4,
            "soil_n": 250.0,
            "soil_p": 24.0,
            "soil_k": 210.0,
        }

    # Drop precomputed target/flag/hydraulic columns when key drivers are overridden so
    # decision_engine recomputes fresh flags & thresholds instead of trusting stale ones.
    explicit = state_input.model_dump(exclude_none=True, exclude={"district_id", "date", "overrides"})
    overrides = dict(state_input.overrides or {})
    merged_updates = {**explicit, **overrides}

    if any(k in merged_updates for k in ("soil_ec_ds_m", "soil_ph", "cgwb_status", "extraction_pct", "soil_moisture_pct", "soil_texture", "crop_type")):
        for stale_key in (
            "salinity_risk",
            "alkalinity_risk",
            "groundwater_stress",
            "moisture_depletion_stress",
            "irrigation_status",
            "irrigation_status_name",
            "risk_label",
            "risk_name",
        ):
            base_row.pop(stale_key, None)

    if any(k in merged_updates for k in ("soil_texture", "crop_type")):
        for stale_hyd in ("wilting_point_pct", "field_capacity_pct", "saturation_pct", "root_zone_depth_mm", "crop_kc", "p_effective_mm"):
            if stale_hyd not in merged_updates:
                base_row.pop(stale_hyd, None)

    if "rainfall_mm" in merged_updates and "p_effective_mm" not in merged_updates:
        base_row.pop("p_effective_mm", None)

    if ("rolling_3d_rain_mm" in merged_updates or "rolling_3d_et0_mm" in merged_updates) and "water_balance_3d" not in merged_updates:
        rr = float(merged_updates.get("rolling_3d_rain_mm", base_row.get("rolling_3d_rain_mm", 0.0)))
        re = float(merged_updates.get("rolling_3d_et0_mm", base_row.get("rolling_3d_et0_mm", 0.0)))
        merged_updates["water_balance_3d"] = round(rr - re, 2)

    base_row.update(merged_updates)
    return base_row


def get_predict_payload(state_input: FieldStateInput) -> dict[str, Any]:
    state_row = resolve_state_row(state_input)

    # Reuse src/ modules directly
    irr_df = predict_irrigation_status(state_row)
    irr_exp = explain_prediction(
        state_row,
        top_k=3,
        model_path=IRR_MODEL_PATH,
        metadata_path=IRR_FEATURE_META_PATH,
    )
    risk_df = predict_risk(state_row)
    risk_exp = explain_prediction(
        state_row,
        top_k=4,
        model_path=BEST_MODEL_PATH,
        metadata_path=FEATURE_META_PATH,
    )
    decision = assess_irrigation_decision(state_row)

    active_flags = list(decision["active_stress_flags"])
    stress_flags = {
        "salinity_risk": "salinity_risk" in active_flags,
        "alkalinity_risk": "alkalinity_risk" in active_flags,
        "groundwater_stress": "groundwater_stress" in active_flags,
        "moisture_depletion_stress": "moisture_depletion_stress" in active_flags,
        "active_flags": active_flags,
    }

    def _build_pred_block(pred_row: pd.Series, exp: dict[str, Any]) -> dict[str, Any]:
        return {
            "predicted_class": int(pred_row["predicted_class"]),
            "predicted_label": str(pred_row["predicted_label"]),
            "confidence": float(pred_row["confidence"]),
            "confidence_tier": str(pred_row["confidence_tier"]),
            "entropy": float(pred_row["entropy"]),
            "normalized_entropy": float(pred_row["normalized_entropy"]),
            "is_calibrated_prob": bool(pred_row["is_calibrated_prob"]),
            "probabilities": {k: float(v) for k, v in exp["probabilities"].items()},
            "ood_check": exp["ood_check"],
            "uncertainty": exp["uncertainty"],
        }

    return {
        "resolved_state": _row_to_clean_dict(state_row),
        "irrigation_status": _build_pred_block(irr_df.iloc[0], irr_exp),
        "legacy_risk": _build_pred_block(risk_df.iloc[0], risk_exp),
        "soil_stress_flags": stress_flags,
        "decision_support": decision,
        "shap_explanation": {
            "summary": str(risk_exp["explanation"]),
            "top_positive_features": risk_exp["top_positive_features"],
            "top_negative_features": risk_exp["top_negative_features"],
        },
        "disclaimer": (
            "ML probabilities and labels reflect synthetic-label benchmark models trained on "
            "simulated soil dynamics (not field-calibrated IoT measurements)."
        ),
    }


def get_simulate_payload(
    base_state: FieldStateInput,
    rainfall_delta: float,
    temp_delta: float,
    soil_moisture_delta: float,
    zero_tillage_enabled: bool,
) -> dict[str, Any]:
    resolved_base = resolve_state_row(base_state)
    sim_out = run_what_if(
        base_row=resolved_base,
        rainfall_delta=rainfall_delta,
        temp_delta=temp_delta,
        soil_moisture_delta=soil_moisture_delta,
        zero_tillage_enabled=zero_tillage_enabled,
    )

    b_row = sim_out["baseline_row"]
    s_row = sim_out["simulated_row"]

    b_irr = predict_irrigation_status(b_row).iloc[0].to_dict()
    s_irr = predict_irrigation_status(s_row).iloc[0].to_dict()

    delta_cols = [
        "rainfall_mm",
        "temp_c",
        "et0_mm",
        "soil_moisture_pct",
        "moisture_drying_rate",
        "rolling_3d_rain_mm",
        "rolling_3d_et0_mm",
        "water_balance_3d",
    ]
    feature_deltas = [
        {
            "feature": col,
            "baseline": round(float(b_row.get(col, 0.0)), 2),
            "simulated": round(float(s_row.get(col, 0.0)), 2),
            "change": round(float(s_row.get(col, 0.0)) - float(b_row.get(col, 0.0)), 2),
        }
        for col in delta_cols
    ]

    return {
        "baseline_risk_prediction": _row_to_clean_dict(sim_out["baseline_pred"]),
        "simulated_risk_prediction": _row_to_clean_dict(sim_out["simulated_pred"]),
        "baseline_irrigation_status": _row_to_clean_dict(b_irr),
        "simulated_irrigation_status": _row_to_clean_dict(s_irr),
        "feature_deltas": feature_deltas,
        "estimated_water_saved_pct": float(sim_out["estimated_water_saved_pct"]),
        "baseline_row": _row_to_clean_dict(b_row),
        "simulated_row": _row_to_clean_dict(s_row),
    }


def get_model_lab_payload() -> dict[str, Any]:
    return load_metrics_cached()
