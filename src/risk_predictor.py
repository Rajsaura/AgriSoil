"""Inference, uncertainty estimation, OOD checks, and SHAP explainability."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

try:
    from .model_train import (
        BEST_MODEL_PATH,
        CALIBRATED_IRR_MODEL_PATH,
        CALIBRATED_MODEL_PATH,
        DATA_PATH,
        FEATURE_META_PATH,
        IRR_FEATURE_META_PATH,
        IRR_MODEL_PATH,
        encode_features,
    )
except ImportError:  # Direct script execution (`python src/risk_predictor.py`)
    from model_train import (
        BEST_MODEL_PATH,
        CALIBRATED_IRR_MODEL_PATH,
        CALIBRATED_MODEL_PATH,
        DATA_PATH,
        FEATURE_META_PATH,
        IRR_FEATURE_META_PATH,
        IRR_MODEL_PATH,
        encode_features,
    )

_MODEL_CACHE: dict[str, Any] = {}
_CALIBRATED_CACHE: dict[str, Any] = {}

CONFIDENCE_HIGH_PROB = 0.85
CONFIDENCE_MEDIUM_PROB = 0.60
CONFIDENCE_HIGH_NORM_ENTROPY = 0.35
CONFIDENCE_MEDIUM_NORM_ENTROPY = 0.65


def load_artifacts(
    model_path: Path = BEST_MODEL_PATH,
    metadata_path: Path = FEATURE_META_PATH,
) -> tuple[Any, dict[str, Any]]:
    """Load and cache the trained tree model artifact and feature encoding metadata."""
    cache_key = f"{model_path}:{metadata_path}"
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    if not model_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(
            "Model artifacts not found. Run `python src/model_train.py` first."
        )

    model = joblib.load(model_path)
    with metadata_path.open("r", encoding="utf-8") as fh:
        metadata = json.load(fh)

    _MODEL_CACHE[cache_key] = (model, metadata)
    return model, metadata


def load_calibrated_model(
    model_path: Path = BEST_MODEL_PATH,
    metadata: dict[str, Any] | None = None,
    calibrated_path: Path | None = None,
) -> Any | None:
    """Load cached calibrated classifier wrapper if present beside the tree model."""
    resolved = calibrated_path
    if resolved is None and metadata and metadata.get("calibrated_model_file"):
        candidate = model_path.parent / str(metadata["calibrated_model_file"])
        if candidate.exists():
            resolved = candidate
    if resolved is None:
        if model_path == BEST_MODEL_PATH and CALIBRATED_MODEL_PATH.exists():
            resolved = CALIBRATED_MODEL_PATH
        elif model_path == IRR_MODEL_PATH and CALIBRATED_IRR_MODEL_PATH.exists():
            resolved = CALIBRATED_IRR_MODEL_PATH

    if resolved is None or not resolved.exists():
        return None

    key = str(resolved)
    if key not in _CALIBRATED_CACHE:
        _CALIBRATED_CACHE[key] = joblib.load(resolved)
    return _CALIBRATED_CACHE[key]


def _to_dataframe(input_data: pd.DataFrame | pd.Series | dict[str, Any]) -> pd.DataFrame:
    """Normalize dict/Series/DataFrame input into a DataFrame."""
    if isinstance(input_data, pd.DataFrame):
        return input_data.copy()
    if isinstance(input_data, pd.Series):
        return input_data.to_frame().T.reset_index(drop=True)
    return pd.DataFrame([input_data])


def _compute_uncertainty(prob_vec: np.ndarray, is_ood: bool = False) -> dict[str, Any]:
    """Compute Shannon entropy, normalized entropy, and confidence tier."""
    probs = np.clip(np.asarray(prob_vec, dtype=float), 1e-12, 1.0)
    probs = probs / probs.sum()
    n_classes = len(probs)
    max_prob = float(probs.max())

    entropy = float(-np.sum(probs * np.log(probs)))
    norm_entropy = float(entropy / np.log(max(n_classes, 2)))

    if max_prob >= CONFIDENCE_HIGH_PROB and norm_entropy <= CONFIDENCE_HIGH_NORM_ENTROPY:
        raw_tier = "High"
    elif max_prob >= CONFIDENCE_MEDIUM_PROB and norm_entropy <= CONFIDENCE_MEDIUM_NORM_ENTROPY:
        raw_tier = "Medium"
    else:
        raw_tier = "Low"

    # Downgrade confidence tier one step when input lies outside training support
    if is_ood:
        tier = {"High": "Medium", "Medium": "Low", "Low": "Low"}[raw_tier]
    else:
        tier = raw_tier

    return {
        "entropy": round(entropy, 4),
        "normalized_entropy": round(norm_entropy, 4),
        "raw_confidence_tier": raw_tier,
        "confidence_tier": tier,
    }


def check_ood(
    raw_df: pd.DataFrame,
    metadata: dict[str, Any],
) -> list[dict[str, Any]]:
    """Check each input row against training numeric min/max ranges and known categories."""
    feature_ranges = metadata.get("feature_ranges", {})
    cat_categories = metadata.get("categorical_categories", {})
    results: list[dict[str, Any]] = []

    for _, row in raw_df.iterrows():
        out_of_range: list[dict[str, Any]] = []
        unknown_cats: list[dict[str, str]] = []
        warnings: list[str] = []

        for col, bounds in feature_ranges.items():
            if col not in raw_df.columns or pd.isna(row[col]):
                continue
            val = float(row[col])
            lo = float(bounds["min"])
            hi = float(bounds["max"])
            if val < lo:
                out_of_range.append({
                    "feature": col,
                    "value": round(val, 4),
                    "train_min": lo,
                    "train_max": hi,
                    "direction": "below_min",
                })
                warnings.append(f"{col}={val:.2f} below training min ({lo:.2f})")
            elif val > hi:
                out_of_range.append({
                    "feature": col,
                    "value": round(val, 4),
                    "train_min": lo,
                    "train_max": hi,
                    "direction": "above_max",
                })
                warnings.append(f"{col}={val:.2f} above training max ({hi:.2f})")

        for col, known in cat_categories.items():
            if col not in raw_df.columns or pd.isna(row[col]):
                continue
            cat_val = str(row[col])
            if cat_val not in known:
                unknown_cats.append({"feature": col, "value": cat_val})
                warnings.append(f"Unseen category {col}='{cat_val}' (expected one of {known})")

        results.append({
            "is_ood": bool(out_of_range or unknown_cats),
            "ood_feature_count": len(out_of_range) + len(unknown_cats),
            "out_of_range_features": out_of_range,
            "unknown_categories": unknown_cats,
            "warnings": warnings,
        })

    return results


def _prob_col_name(label: str) -> str:
    return f"prob_{label.lower().replace('/', '_').replace('-', '_').replace(' ', '_')}"


def predict_risk(
    input_df: pd.DataFrame | pd.Series | dict[str, Any],
    model_path: Path = BEST_MODEL_PATH,
    metadata_path: Path = FEATURE_META_PATH,
    use_calibrated: bool = True,
) -> pd.DataFrame:
    """Predict class, calibrated probabilities, entropy, confidence tier, and OOD warnings."""
    tree_model, metadata = load_artifacts(model_path, metadata_path)
    prob_model = (
        load_calibrated_model(model_path=model_path, metadata=metadata)
        if use_calibrated
        else None
    )
    active_model = prob_model if prob_model is not None else tree_model
    is_calibrated = prob_model is not None

    label_map = {int(k): v for k, v in metadata["label_mapping"].items()}
    sorted_labels = sorted(label_map)

    raw_df = _to_dataframe(input_df)
    X = encode_features(raw_df, metadata)

    raw_probas = np.asarray(active_model.predict_proba(X), dtype=float)
    aligned_probas = np.zeros((len(X), len(sorted_labels)), dtype=float)
    model_classes = getattr(active_model, "classes_", sorted_labels)
    lbl_to_col = {lbl: idx for idx, lbl in enumerate(sorted_labels)}
    for src_col, cls in enumerate(model_classes):
        cls_int = int(cls)
        if cls_int in lbl_to_col:
            aligned_probas[:, lbl_to_col[cls_int]] = raw_probas[:, src_col]

    pred_indices = aligned_probas.argmax(axis=1)
    ood_results = check_ood(raw_df, metadata)

    rows: list[dict[str, Any]] = []
    for idx, pred_col_idx in enumerate(pred_indices):
        pred_cls = sorted_labels[int(pred_col_idx)]
        prob_vec = aligned_probas[idx]
        ood = ood_results[idx]
        uncertainty = _compute_uncertainty(prob_vec, is_ood=ood["is_ood"])

        prob_dict = {
            _prob_col_name(label_map[c]): round(float(prob_vec[i]), 4)
            for i, c in enumerate(sorted_labels)
        }
        rows.append({
            "predicted_class": int(pred_cls),
            "predicted_label": label_map[int(pred_cls)],
            "confidence": round(float(prob_vec[pred_col_idx]), 4),
            "confidence_tier": uncertainty["confidence_tier"],
            "entropy": uncertainty["entropy"],
            "normalized_entropy": uncertainty["normalized_entropy"],
            "is_calibrated_prob": is_calibrated,
            "is_ood": ood["is_ood"],
            "ood_feature_count": ood["ood_feature_count"],
            "ood_warnings": " | ".join(ood["warnings"]),
            **prob_dict,
        })

    return pd.DataFrame(rows, index=raw_df.index)


def predict_irrigation_status(
    input_df: pd.DataFrame | pd.Series | dict[str, Any],
    use_calibrated: bool = True,
) -> pd.DataFrame:
    """Convenience wrapper for decoupled 3-class irrigation_status predictions."""
    return predict_risk(
        input_df=input_df,
        model_path=IRR_MODEL_PATH,
        metadata_path=IRR_FEATURE_META_PATH,
        use_calibrated=use_calibrated,
    )


def _format_feature_phrase(feature: str, value: float) -> str:
    """Format a feature and its value cleanly for plain-English explanations."""
    for prefix in ("crop_type_", "cgwb_status_", "soil_texture_"):
        if feature.startswith(prefix):
            return f"{prefix[:-1]}={feature[len(prefix):]}"
    return f"{feature} ({value:.2f})"


def explain_prediction(
    input_row: pd.DataFrame | pd.Series | dict[str, Any],
    top_k: int = 3,
    model_path: Path = BEST_MODEL_PATH,
    metadata_path: Path = FEATURE_META_PATH,
    use_calibrated: bool = True,
) -> dict[str, Any]:
    """Compute SHAP TreeExplainer contributions, uncertainty metrics, and OOD warnings."""
    tree_model, metadata = load_artifacts(model_path, metadata_path)
    row_df = _to_dataframe(input_row).iloc[[0]].reset_index(drop=True)

    pred_df = predict_risk(
        row_df,
        model_path=model_path,
        metadata_path=metadata_path,
        use_calibrated=use_calibrated,
    )
    pred_row = pred_df.iloc[0]
    pred_class = int(pred_row["predicted_class"])
    pred_label = str(pred_row["predicted_label"])
    confidence = float(pred_row["confidence"])
    ood_check = check_ood(row_df, metadata)[0]

    X = encode_features(row_df, metadata)
    explainer = shap.TreeExplainer(tree_model)
    raw_shap = explainer.shap_values(X)

    if isinstance(raw_shap, list):
        class_shap = np.asarray(raw_shap[pred_class])[0]
    else:
        arr = np.asarray(raw_shap)
        class_shap = arr[0, :, pred_class] if arr.ndim == 3 else arr[0]

    contributions = [
        {
            "feature": col,
            "value": round(float(X.iloc[0][col]), 4),
            "shap_value": round(float(sv), 4),
        }
        for col, sv in zip(X.columns, class_shap)
    ]

    top_positive = sorted(
        [c for c in contributions if c["shap_value"] > 0],
        key=lambda c: c["shap_value"],
        reverse=True,
    )[:top_k]
    top_negative = sorted(
        [c for c in contributions if c["shap_value"] < 0],
        key=lambda c: c["shap_value"],
    )[:top_k]

    driver_phrases = [
        _format_feature_phrase(c["feature"], c["value"])
        for c in top_positive
    ]
    drivers_text = (
        ", ".join(driver_phrases[:-1]) + f", and {driver_phrases[-1]}"
        if len(driver_phrases) > 1
        else (driver_phrases[0] if driver_phrases else "balanced soil and weather indicators")
    )

    if pred_label in ("Optimal",):
        explanation = f"Predicted Optimal ({confidence * 100:.1f}%, {pred_row['confidence_tier']} confidence) supported by {drivers_text}."
    else:
        explanation = f"Predicted {pred_label} ({confidence * 100:.1f}%, {pred_row['confidence_tier']} confidence) driven by {drivers_text}."

    if ood_check["is_ood"]:
        explanation += f" OOD warning: {len(ood_check['warnings'])} feature(s) outside training range — treat prediction with caution."

    probs_dict = {
        k: float(v)
        for k, v in pred_row.to_dict().items()
        if k.startswith("prob_")
    }
    uncertainty = _compute_uncertainty(np.array(list(probs_dict.values())), is_ood=ood_check["is_ood"])

    return {
        "predicted_class": pred_class,
        "predicted_label": pred_label,
        "confidence": confidence,
        "confidence_tier": str(pred_row["confidence_tier"]),
        "entropy": float(pred_row["entropy"]),
        "normalized_entropy": float(pred_row["normalized_entropy"]),
        "is_calibrated_prob": bool(pred_row["is_calibrated_prob"]),
        "uncertainty": uncertainty,
        "ood_check": ood_check,
        "ood_warnings": ood_check["warnings"],
        "probabilities": probs_dict,
        "top_positive_features": top_positive,
        "top_negative_features": top_negative,
        "explanation": explanation,
    }


def main() -> None:
    """Smoke-test in-distribution, borderline, OOD, and decoupled predictions."""
    _, metadata = load_artifacts()
    cutoff = pd.Timestamp(metadata["split_cutoff_date"])

    df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
    test_df = df[df["timestamp"] >= cutoff].reset_index(drop=True)
    stress_rows = test_df[test_df["risk_label"] != 1]
    sample_row = (stress_rows if not stress_rows.empty else test_df).iloc[0]

    print("=== RISK PREDICTOR SMOKE TEST (IN-DISTRIBUTION) ===")
    pred_df = predict_risk(sample_row)
    result = explain_prediction(sample_row)
    print(
        f"Sample : {sample_row['district_name']} | {sample_row['timestamp'].date()} | "
        f"texture={sample_row['soil_texture']} | crop={sample_row['crop_type']} | "
        f"actual={sample_row['risk_name']} ({sample_row['risk_label']})"
    )
    print(pred_df.to_string(index=False))
    print(f"Explanation: {result['explanation']}")

    print("\n=== DECOUPLED IRRIGATION STATUS CHECK ===")
    irr_pred = predict_irrigation_status(sample_row)
    print(irr_pred.to_string(index=False))

    print("\n=== OOD DETECTION CHECK (INTENTIONAL EXTREME ROW) ===")
    ood_row = sample_row.copy()
    ood_row["temp_c"] = 51.5
    ood_row["soil_ec_ds_m"] = 6.2
    ood_row["soil_texture"] = "peat"
    ood_result = explain_prediction(ood_row)
    print(
        f"Predicted={ood_result['predicted_label']} | conf={ood_result['confidence']:.4f} | "
        f"tier={ood_result['confidence_tier']} (raw={ood_result['uncertainty']['raw_confidence_tier']}) | "
        f"entropy={ood_result['entropy']:.4f} (norm={ood_result['normalized_entropy']:.4f})"
    )
    print("OOD warnings:")
    for w in ood_result["ood_warnings"]:
        print(f"  ! {w}")


if __name__ == "__main__":
    main()
