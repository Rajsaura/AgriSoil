"""Unit tests for upgraded preprocessing, water balance, and decoupled labels."""

from __future__ import annotations

import pandas as pd


STRESS_FLAG_COLS = [
    "salinity_risk",
    "alkalinity_risk",
    "groundwater_stress",
    "moisture_depletion_stress",
]


def test_no_missing_values(processed_df: pd.DataFrame) -> None:
    assert int(processed_df.isna().sum().sum()) == 0
    assert len(processed_df) > 0


def test_mass_balance_residual_near_zero(processed_df: pd.DataFrame) -> None:
    max_resid = float(processed_df["water_balance_residual_mm"].abs().max())
    assert max_resid < 1e-4, f"Water-balance residual too large: {max_resid}"


def test_decoupled_targets_and_stress_flags(processed_df: pd.DataFrame) -> None:
    assert "irrigation_status" in processed_df.columns
    assert "irrigation_status_name" in processed_df.columns
    assert set(processed_df["irrigation_status"].unique()).issubset({0, 1, 2})
    assert set(processed_df["irrigation_status"].unique()) == {0, 1, 2}

    for col in STRESS_FLAG_COLS:
        assert col in processed_df.columns, f"Missing stress flag column: {col}"
        assert set(processed_df[col].unique()).issubset({0, 1})

    # Backward-compatible risk_label remains valid and respects priority rules
    assert set(processed_df["risk_label"].unique()).issubset({0, 1, 2, 3})
    chem_mask = (processed_df["salinity_risk"] == 1) | (processed_df["alkalinity_risk"] == 1)
    assert (processed_df.loc[chem_mask, "risk_label"] == 3).all()
    assert (processed_df.loc[~chem_mask & (processed_df["irrigation_status"] == 0), "risk_label"] == 0).all()
    assert (processed_df.loc[~chem_mask & (processed_df["irrigation_status"] == 2), "risk_label"] == 2).all()
    assert (processed_df.loc[~chem_mask & (processed_df["irrigation_status"] == 1), "risk_label"] == 1).all()


def test_soil_texture_differentiation(processed_df: pd.DataFrame) -> None:
    textures = set(processed_df["soil_texture"].unique())
    assert textures == {"sandy", "loamy", "clayey"}

    fc_by_tex = processed_df.groupby("soil_texture")["field_capacity_pct"].mean()
    assert fc_by_tex["sandy"] < fc_by_tex["loamy"] < fc_by_tex["clayey"]

    drain_by_tex = processed_df.groupby("soil_texture")["deep_drainage_mm"].mean()
    assert drain_by_tex["sandy"] > drain_by_tex["loamy"] > drain_by_tex["clayey"]


def test_gradual_salinity_changes(processed_df: pd.DataFrame) -> None:
    abs_delta = processed_df["ec_daily_change"].abs()
    assert float(abs_delta.median()) < 0.03
    assert float(abs_delta.quantile(0.99)) < 0.10
