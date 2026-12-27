"""Unit tests for risk_predictor calibration, uncertainty tiers, and OOD checks."""

from __future__ import annotations

import pandas as pd
import pytest

from src.risk_predictor import (
    explain_prediction,
    load_artifacts,
    predict_irrigation_status,
    predict_risk,
)


def _sample_test_row(processed_df: pd.DataFrame) -> pd.Series:
    _, meta = load_artifacts()
    cutoff = pd.Timestamp(meta["split_cutoff_date"])
    test_df = processed_df[processed_df["timestamp"] >= cutoff]
    return test_df.iloc[0].copy()


def test_calibrated_probabilities_and_uncertainty(processed_df: pd.DataFrame) -> None:
    sample = _sample_test_row(processed_df)

    risk_df = predict_risk(sample)
    risk_row = risk_df.iloc[0]
    risk_prob_cols = [c for c in risk_df.columns if c.startswith("prob_")]
    assert len(risk_prob_cols) == 4
    assert float(risk_row[risk_prob_cols].sum()) == pytest.approx(1.0, abs=0.01)
    assert risk_row["confidence_tier"] in {"High", "Medium", "Low"}
    assert float(risk_row["entropy"]) >= 0.0
    assert 0.0 <= float(risk_row["normalized_entropy"]) <= 1.0
    assert bool(risk_row["is_calibrated_prob"]) is True
    assert bool(risk_row["is_ood"]) is False

    irr_df = predict_irrigation_status(sample)
    irr_row = irr_df.iloc[0]
    irr_prob_cols = [c for c in irr_df.columns if c.startswith("prob_")]
    assert len(irr_prob_cols) == 3
    assert float(irr_row[irr_prob_cols].sum()) == pytest.approx(1.0, abs=0.01)
    assert irr_row["confidence_tier"] in {"High", "Medium", "Low"}


def test_ood_detection_flags_extreme_inputs(processed_df: pd.DataFrame) -> None:
    extreme = _sample_test_row(processed_df)
    extreme["temp_c"] = 52.0
    extreme["soil_ec_ds_m"] = 6.5
    extreme["soil_texture"] = "peat"

    result = explain_prediction(extreme)
    ood = result["ood_check"]
    assert ood["is_ood"] is True
    assert ood["ood_feature_count"] >= 3
    assert any("temp_c" in w for w in ood["warnings"])
    assert any("soil_ec_ds_m" in w for w in ood["warnings"])
    assert any("soil_texture" in w for w in ood["warnings"])
    # Confidence tier is never left at High when OOD
    assert result["confidence_tier"] in {"Medium", "Low"}
    assert "OOD warning" in result["explanation"]


def test_explain_prediction_returns_shap_contributions(processed_df: pd.DataFrame) -> None:
    sample = _sample_test_row(processed_df)
    result = explain_prediction(sample, top_k=3)
    assert isinstance(result["explanation"], str) and len(result["explanation"]) > 10
    assert len(result["top_positive_features"]) + len(result["top_negative_features"]) > 0
