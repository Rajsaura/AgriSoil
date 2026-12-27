"""What-if scenario simulation and live sensor-stream replay utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from .risk_predictor import predict_risk
except ImportError:  # Direct script execution (`python src/simulator.py`)
    from risk_predictor import predict_risk

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "soil_weather_features.csv"

MOISTURE_MIN = 8.0
MOISTURE_MAX = 48.0
ZERO_TILLAGE_ET0_FACTOR = 0.78      # ~22% evaporative loss reduction via crop residue cover
ZERO_TILLAGE_MOISTURE_BOOST = 2.5   # percentage points retained soil moisture
SYNTHETIC_DROP_DELTA = -9.5         # exceeds -6.0 threshold in eda_engine.detect_anomalies


def _as_series(row: pd.Series | dict[str, Any] | pd.DataFrame) -> pd.Series:
    """Return a detached copy of a single row as a pandas Series."""
    if isinstance(row, pd.DataFrame):
        return row.iloc[0].copy()
    if isinstance(row, pd.Series):
        return row.copy()
    return pd.Series(dict(row))


def _estimate_water_saved_pct(
    baseline_et0: float,
    sim_rain: float,
    sim_et0: float,
    sim_label: str,
    zero_tillage_enabled: bool,
) -> float:
    """Estimate irrigation water savings (%) vs a fixed-schedule baseline."""
    fixed_baseline_mm = max(1.0, baseline_et0 * 1.15)
    effective_rain_mm = 0.55 * sim_rain

    # Adaptive irrigation only applies water when stress/leaching warrants it
    if sim_label in ("Optimal", "Over-Irrigation"):
        adaptive_need_mm = 0.0
    elif sim_label == "Salinity/Alkalinity":
        adaptive_need_mm = max(0.0, (sim_et0 - effective_rain_mm) * 0.70)
    else:  # Under-Irrigation
        adaptive_need_mm = max(0.0, sim_et0 - effective_rain_mm)

    raw_saved = (fixed_baseline_mm - adaptive_need_mm) / fixed_baseline_mm * 100.0
    if zero_tillage_enabled:
        raw_saved = max(raw_saved, 22.0)

    return round(float(np.clip(raw_saved, 0.0, 100.0)), 1)


def run_what_if(
    base_row: pd.Series | dict[str, Any] | pd.DataFrame,
    rainfall_delta: float = 0.0,
    temp_delta: float = 0.0,
    soil_moisture_delta: float = 0.0,
    zero_tillage_enabled: bool = False,
) -> dict[str, Any]:
    """Simulate climate and management shocks without mutating ``base_row``."""
    baseline = _as_series(base_row)
    simulated = baseline.copy()

    base_rain = float(baseline["rainfall_mm"])
    base_temp = float(baseline["temp_c"])
    base_et0 = float(baseline["et0_mm"])
    base_moisture = float(baseline["soil_moisture_pct"])

    # Apply direct weather and soil moisture perturbations
    new_rain = max(0.0, base_rain + float(rainfall_delta))
    new_temp = base_temp + float(temp_delta)

    # Scale reference evapotranspiration proportionally with temperature delta (~4% / °C)
    et0_temp_factor = max(0.25, 1.0 + 0.04 * float(temp_delta))
    new_et0 = max(0.0, base_et0 * et0_temp_factor)
    new_moisture = base_moisture + float(soil_moisture_delta)

    if zero_tillage_enabled:
        new_et0 *= ZERO_TILLAGE_ET0_FACTOR
        new_moisture += ZERO_TILLAGE_MOISTURE_BOOST

    new_moisture = float(np.clip(new_moisture, MOISTURE_MIN, MOISTURE_MAX))

    # Recompute rolling 3-day hydro-meteorological features consistently
    base_roll_rain = float(baseline.get("rolling_3d_rain_mm", base_rain))
    base_roll_et0 = float(baseline.get("rolling_3d_et0_mm", base_et0))
    new_roll_rain = max(0.0, base_roll_rain + (new_rain - base_rain))
    new_roll_et0 = max(0.0, base_roll_et0 + (new_et0 - base_et0))
    new_water_balance = new_roll_rain - new_roll_et0

    base_drying_rate = float(baseline.get("moisture_drying_rate", 0.0))
    new_drying_rate = base_drying_rate + (new_moisture - base_moisture)

    simulated["rainfall_mm"] = round(new_rain, 2)
    simulated["temp_c"] = round(new_temp, 2)
    simulated["et0_mm"] = round(new_et0, 2)
    simulated["soil_moisture_pct"] = round(new_moisture, 2)
    simulated["moisture_drying_rate"] = round(new_drying_rate, 2)
    simulated["rolling_3d_rain_mm"] = round(new_roll_rain, 2)
    simulated["rolling_3d_et0_mm"] = round(new_roll_et0, 2)
    simulated["water_balance_3d"] = round(new_water_balance, 2)

    baseline_pred = predict_risk(baseline).iloc[0].to_dict()
    simulated_pred = predict_risk(simulated).iloc[0].to_dict()

    water_saved_pct = _estimate_water_saved_pct(
        baseline_et0=base_et0,
        sim_rain=new_rain,
        sim_et0=new_et0,
        sim_label=str(simulated_pred["predicted_label"]),
        zero_tillage_enabled=zero_tillage_enabled,
    )

    return {
        "baseline_pred": baseline_pred,
        "simulated_pred": simulated_pred,
        "baseline_row": baseline,
        "simulated_row": simulated,
        "estimated_water_saved_pct": water_saved_pct,
    }


def replay_stream(
    df: pd.DataFrame,
    index: int,
    inject_anomaly: bool = False,
) -> tuple[pd.DataFrame, pd.Series]:
    """Return historical slice up to ``index`` plus the current (optionally gloved) row.

    When ``inject_anomaly=True``, injects a synthetic sudden moisture drop on the
    latest row only, leaving the source DataFrame untouched.
    """
    if df.empty:
        raise ValueError("Cannot replay an empty DataFrame.")

    ordered = df.sort_values("timestamp").reset_index(drop=True)
    clamped_idx = max(0, min(int(index), len(ordered) - 1))
    history = ordered.iloc[: clamped_idx + 1].copy().reset_index(drop=True)

    if inject_anomaly:
        latest_idx = history.index[-1]
        prev_moisture = float(history.loc[latest_idx, "soil_moisture_pct"])
        glitched_moisture = max(MOISTURE_MIN, prev_moisture + SYNTHETIC_DROP_DELTA)
        history.loc[latest_idx, "soil_moisture_pct"] = round(glitched_moisture, 2)
        history.loc[latest_idx, "moisture_drying_rate"] = round(SYNTHETIC_DROP_DELTA, 2)

    current_row = history.iloc[-1].copy()
    return history, current_row


def main() -> None:
    """Smoke-test run_what_if and replay_stream on the processed dataset."""
    df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
    district_df = df[df["district_id"] == "up_meerut"].sort_values("timestamp").reset_index(drop=True)

    # Test 1: Normal replay + What-If scenario
    history, current_row = replay_stream(district_df, index=len(district_df) - 1, inject_anomaly=False)
    orig_moisture = float(current_row["soil_moisture_pct"])

    res = run_what_if(
        current_row,
        rainfall_delta=15.0,
        temp_delta=-2.0,
        soil_moisture_delta=4.0,
        zero_tillage_enabled=True,
    )
    assert float(current_row["soil_moisture_pct"]) == orig_moisture, "base_row was mutated!"

    print("=== SIMULATOR SMOKE TEST ===")
    print(f"District: {current_row['district_name']} | Date: {current_row['timestamp'].date()}")
    print(f"Baseline  : {res['baseline_pred']['predicted_label']} ({res['baseline_pred']['confidence']*100:.1f}%) | SM={orig_moisture:.2f}% | ET0={current_row['et0_mm']:.2f}")
    print(
        f"Simulated : {res['simulated_pred']['predicted_label']} ({res['simulated_pred']['confidence']*100:.1f}%) | "
        f"SM={res['simulated_row']['soil_moisture_pct']:.2f}% | ET0={res['simulated_row']['et0_mm']:.2f}"
    )
    print(f"Estimated Water Saved: {res['estimated_water_saved_pct']:.1f}%")

    # Test 2: Replay with injected synthetic anomaly
    _, anom_row = replay_stream(district_df, index=len(district_df) - 1, inject_anomaly=True)
    print(
        f"\nInjected anomaly check -> SM: {orig_moisture:.2f}% -> {anom_row['soil_moisture_pct']:.2f}% "
        f"(drying_rate={anom_row['moisture_drying_rate']:+.2f}%/day, history_len={len(history)})"
    )


if __name__ == "__main__":
    main()
