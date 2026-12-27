"""Integration tests for FastAPI endpoints using TestClient."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient


def test_health_endpoint(api_client: TestClient) -> None:
    resp = api_client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["dataset_rows"] == 8528
    assert body["districts_count"] == 8
    assert len(body["models"]) == 2
    assert all(m["loaded"] and m["calibrated_loaded"] for m in body["models"])


def test_regions_endpoint_and_cors(api_client: TestClient) -> None:
    resp = api_client.get("/api/regions", headers={"Origin": "http://localhost:5173"})
    assert resp.status_code == 200
    assert resp.headers.get("access-control-allow-origin") == "http://localhost:5173"
    body = resp.json()
    assert body["active_region"] == "western_up"
    region = body["regions"][0]
    assert len(region["districts"]) == 8
    for d in region["districts"]:
        for key in ("id", "name", "lat", "lon", "cgwb_status", "soil_texture", "dominant_crops"):
            assert key in d
    assert len(region["crops"]) == 3


def test_overview_regional_and_district(api_client: TestClient) -> None:
    reg_resp = api_client.get("/api/overview?days=90")
    assert reg_resp.status_code == 200
    reg_body = reg_resp.json()
    assert reg_body["scope"] == "region"
    assert len(reg_body["trend_series"]) == 90
    assert set(reg_body["irrigation_status_distribution"].keys()) == {
        "Under-Irrigated",
        "Optimal",
        "Over-Irrigated",
    }

    dist_resp = api_client.get("/api/overview?district_id=up_meerut&days=180")
    assert dist_resp.status_code == 200
    dist_body = dist_resp.json()
    assert dist_body["scope"] == "district"
    assert dist_body["kpis"]["district_id"] == "up_meerut"
    assert len(dist_body["trend_series"]) == 180
    assert dist_body["kpis"]["latest_urgency"] in {"Low", "Medium", "High"}


def test_eda_endpoint(api_client: TestClient) -> None:
    resp = api_client.get("/api/eda?district_id=up_meerut&decomp_days=120")
    assert resp.status_code == 200
    body = resp.json()
    assert body["district_id"] == "up_meerut"
    assert body["anomalies"]["total_records"] > 0
    assert len(body["correlation_matrix"]["features"]) > 5
    assert len(body["lag_correlations"]) > 0
    assert len(body["seasonal_decomposition"]["points"]) == 120
    assert len(body["clusters"]["summary"]) == 3
    assert len(body["clusters"]["sampled_points"]) > 0


def test_predict_endpoint_normal_ood_and_validation(api_client: TestClient) -> None:
    normal_resp = api_client.post("/api/predict", json={"district_id": "up_meerut"})
    assert normal_resp.status_code == 200
    body = normal_resp.json()
    assert body["irrigation_status"]["predicted_label"] in {"Under-Irrigated", "Optimal", "Over-Irrigated"}
    assert body["legacy_risk"]["predicted_label"] in {
        "Under-Irrigation",
        "Optimal",
        "Over-Irrigation",
        "Salinity/Alkalinity",
    }
    assert sum(body["irrigation_status"]["probabilities"].values()) == pytest.approx(1.0, abs=0.01)
    assert body["decision_support"]["urgency"] in {"Low", "Medium", "High"}
    assert "shap_explanation" in body and len(body["shap_explanation"]["summary"]) > 0
    assert set(body["soil_stress_flags"].keys()) >= {
        "salinity_risk",
        "alkalinity_risk",
        "groundwater_stress",
        "moisture_depletion_stress",
    }

    ood_resp = api_client.post(
        "/api/predict",
        json={
            "district_id": "up_meerut",
            "temp_c": 52.0,
            "soil_ec_ds_m": 6.2,
            "soil_texture": "peat",
        },
    )
    assert ood_resp.status_code == 200
    ood_body = ood_resp.json()
    assert ood_body["legacy_risk"]["ood_check"]["is_ood"] is True
    assert len(ood_body["legacy_risk"]["ood_check"]["warnings"]) >= 3

    invalid_resp = api_client.post(
        "/api/predict",
        json={"district_id": "up_meerut", "soil_moisture_pct": 140.0},
    )
    assert invalid_resp.status_code == 422


def test_simulate_endpoint(api_client: TestClient) -> None:
    resp = api_client.post(
        "/api/simulate",
        json={
            "base_state": {"district_id": "up_meerut"},
            "rainfall_delta": 12.0,
            "temp_delta": -2.0,
            "soil_moisture_delta": 3.0,
            "zero_tillage_enabled": True,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["estimated_water_saved_pct"] <= 100.0
    deltas = {d["feature"]: d for d in body["feature_deltas"]}
    assert deltas["et0_mm"]["simulated"] < deltas["et0_mm"]["baseline"]
    assert "predicted_label" in body["baseline_risk_prediction"]
    assert "predicted_label" in body["simulated_irrigation_status"]


def test_model_lab_endpoint(api_client: TestClient) -> None:
    resp = api_client.get("/api/model-lab")
    assert resp.status_code == 200
    body = resp.json()
    assert "synthetic-label" in body["metric_label"].lower()
    assert "must not be interpreted as real-world" in body["evaluation_disclaimer"].lower()
    for target in ("irrigation_status", "risk_label"):
        suite = body["targets"][target]
        assert "level_1_temporal_benchmark" in suite
        assert "level_2_spatial_lodo" in suite
        assert "level_3_rule_based_baseline" in suite
        best = suite["best_model"]
        assert "calibration" in suite["level_1_temporal_benchmark"]["models"][best]


def test_unknown_district_returns_404(api_client: TestClient) -> None:
    assert api_client.get("/api/overview?district_id=unknown_xyz").status_code == 404
    assert api_client.get("/api/eda?district_id=unknown_xyz").status_code == 404
    assert api_client.post("/api/predict", json={"district_id": "unknown_xyz"}).status_code == 404
