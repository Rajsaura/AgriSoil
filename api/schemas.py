"""Pydantic v2 request and response schemas for the Soil Irrigation FastAPI backend."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


# --- Health ---

class ModelStatusItem(BaseModel):
    target: str
    loaded: bool
    best_model_name: str | None = None
    calibrated_loaded: bool = False
    split_cutoff_date: str | None = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    dataset_rows: int
    dataset_columns: int
    districts_count: int
    date_range: tuple[str, str]
    models: list[ModelStatusItem]
    metric_label: str


# --- Regions ---

class CropMeta(BaseModel):
    id: str
    sowing_months: list[int]
    harvest_months: list[int]
    season_length_days: int | None = None
    critical_stage: str
    critical_days_after_sowing: list[int]
    optimal_moisture_pct: list[float]
    root_zone_depth_mm: float | None = None
    mad_fraction: float | None = None
    critical_mad_fraction: float | None = None
    kc_stages: dict[str, float] = Field(default_factory=dict)
    water_sensitivity_multiplier: float | None = None


class SoilTextureMeta(BaseModel):
    id: str
    description: str = ""
    wilting_point_pct: float
    field_capacity_pct: float
    saturation_pct: float
    drainage_coeff: float
    infiltration_cap_mm: float
    runoff_coeff: float
    ec_leach_efficiency: float
    salt_retention_factor: float
    aeration_margin_pct: float


class DistrictMeta(BaseModel):
    id: str
    name: str
    lat: float
    lon: float
    cgwb_status: str
    extraction_pct: float | None = None
    soil_texture: str
    dominant_crops: list[str]
    assigned_crop: str | None = None


class RegionMeta(BaseModel):
    id: str
    name: str
    agro_zone: str
    default_soil_type: str
    groundwater_stress_weights: dict[str, float]
    soil_textures: list[SoilTextureMeta]
    crops: list[CropMeta]
    districts: list[DistrictMeta]


class RegionsResponse(BaseModel):
    active_region: str
    regions: list[RegionMeta]


# --- Overview ---

class OverviewKPIs(BaseModel):
    scope: Literal["region", "district"]
    latest_date: str
    district_id: str | None = None
    district_name: str | None = None
    crop_type: str | None = None
    soil_texture: str | None = None
    cgwb_status: str | None = None
    extraction_pct: float | None = None
    avg_soil_moisture_pct: float
    latest_soil_moisture_pct: float
    avg_temp_c: float
    avg_et0_mm: float
    total_rainfall_mm: float
    avg_soil_ec_ds_m: float
    avg_soil_ph: float
    latest_irrigation_status: str | None = None
    latest_urgency: str | None = None


class TrendPoint(BaseModel):
    date: str
    soil_moisture_pct: float
    rainfall_mm: float
    et0_mm: float
    temp_c: float
    soil_ec_ds_m: float | None = None
    p_effective_mm: float | None = None
    et_c_mm: float | None = None


class StressCounts(BaseModel):
    salinity_risk: int
    alkalinity_risk: int
    groundwater_stress: int
    moisture_depletion_stress: int


class OverviewResponse(BaseModel):
    scope: Literal["region", "district"]
    district_id: str | None = None
    window_days: int
    total_records: int
    kpis: OverviewKPIs
    trend_series: list[TrendPoint]
    irrigation_status_distribution: dict[str, int]
    stress_counts_window: StressCounts
    stress_counts_total: StressCounts
    active_latest_flags: list[str]
    data_note: str


# --- EDA ---

class AnomalyRecord(BaseModel):
    timestamp: str
    district_id: str
    district_name: str
    soil_moisture_pct: float
    moisture_drying_rate: float
    temp_c: float
    et0_mm: float
    anomaly_reason: str


class AnomalySummary(BaseModel):
    total_records: int
    total_flagged: int
    counts_by_reason: dict[str, int]
    recent_flagged: list[AnomalyRecord]


class CorrelationMatrix(BaseModel):
    features: list[str]
    matrix: list[list[float | None]]


class LagCorrelationItem(BaseModel):
    driver_day_t: str
    target: str
    lag_days: str
    pearson_r: float | None


class DecompositionPoint(BaseModel):
    date: str
    observed: float | None
    trend: float | None
    seasonal: float | None
    residual: float | None


class DecompositionSeries(BaseModel):
    district_id: str
    district_name: str
    period: int
    points: list[DecompositionPoint]


class ClusterSummaryItem(BaseModel):
    regime_cluster: int
    regime_name: str
    count: int
    share_pct: float
    soil_moisture_pct: float
    moisture_drying_rate: float
    et0_mm: float
    temp_c: float
    water_balance_3d: float
    soil_ec_ds_m: float


class PCAPoint(BaseModel):
    pca_1: float
    pca_2: float
    regime_cluster: int
    regime_name: str
    district_id: str
    district_name: str
    timestamp: str
    soil_moisture_pct: float
    et0_mm: float
    soil_ec_ds_m: float


class ClusterPayload(BaseModel):
    summary: list[ClusterSummaryItem]
    sampled_points: list[PCAPoint]
    total_points: int


class EdaResponse(BaseModel):
    district_id: str
    district_name: str
    scope: Literal["region", "district"]
    anomalies: AnomalySummary
    correlation_matrix: CorrelationMatrix
    lag_correlations: list[LagCorrelationItem]
    seasonal_decomposition: DecompositionSeries
    clusters: ClusterPayload


# --- Predict & Simulate ---

class FieldStateInput(BaseModel):
    """Flexible field/district state payload with physical sanity validation.

    Wide bounds intentionally permit out-of-distribution (OOD) values such as
    ``temp_c=51.5``, ``soil_ec_ds_m=6.2``, or unseen ``soil_texture='peat'`` so
    they are processed and flagged by the OOD detector instead of rejected.
    """

    model_config = ConfigDict(extra="forbid")

    district_id: str | None = Field(default=None, description="Configured district ID (e.g. 'up_meerut')")
    date: str | None = Field(default=None, description="Optional YYYY-MM-DD date slice for district lookup")

    crop_type: str | None = None
    soil_texture: str | None = None
    cgwb_status: str | None = None
    extraction_pct: float | None = Field(default=None, ge=0.0, le=500.0)
    gw_stress_weight: float | None = Field(default=None, ge=0.1, le=5.0)
    days_after_sowing: int | None = Field(default=None, ge=0, le=500)
    is_critical_stage: int | None = Field(default=None, ge=0, le=1)

    temp_c: float | None = Field(default=None, ge=-50.0, le=70.0)
    rainfall_mm: float | None = Field(default=None, ge=0.0, le=1000.0)
    et0_mm: float | None = Field(default=None, ge=0.0, le=50.0)
    wind_speed_kmh: float | None = Field(default=None, ge=0.0, le=250.0)

    soil_moisture_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    moisture_drying_rate: float | None = Field(default=None, ge=-100.0, le=100.0)
    rolling_3d_rain_mm: float | None = Field(default=None, ge=0.0, le=3000.0)
    rolling_3d_et0_mm: float | None = Field(default=None, ge=0.0, le=150.0)
    water_balance_3d: float | None = Field(default=None, ge=-500.0, le=3000.0)

    soil_ph: float | None = Field(default=None, ge=0.0, le=14.0)
    soil_ec_ds_m: float | None = Field(default=None, ge=0.0, le=50.0)
    soil_n: float | None = Field(default=None, ge=0.0, le=2000.0)
    soil_p: float | None = Field(default=None, ge=0.0, le=500.0)
    soil_k: float | None = Field(default=None, ge=0.0, le=2000.0)

    overrides: dict[str, Any] | None = Field(
        default=None,
        description="Optional extra key-value overrides merged into the resolved state row",
    )


class FeatureContribution(BaseModel):
    feature: str
    value: float
    shap_value: float


class OODFeatureDetail(BaseModel):
    feature: str
    value: float
    train_min: float
    train_max: float
    direction: Literal["below_min", "above_max"]


class UnknownCategoryDetail(BaseModel):
    feature: str
    value: str


class OODCheckResult(BaseModel):
    is_ood: bool
    ood_feature_count: int
    out_of_range_features: list[OODFeatureDetail]
    unknown_categories: list[UnknownCategoryDetail]
    warnings: list[str]


class UncertaintyResult(BaseModel):
    entropy: float
    normalized_entropy: float
    raw_confidence_tier: Literal["High", "Medium", "Low"]
    confidence_tier: Literal["High", "Medium", "Low"]


class ModelPredictionBlock(BaseModel):
    predicted_class: int
    predicted_label: str
    confidence: float
    confidence_tier: Literal["High", "Medium", "Low"]
    entropy: float
    normalized_entropy: float
    is_calibrated_prob: bool
    probabilities: dict[str, float]
    ood_check: OODCheckResult
    uncertainty: UncertaintyResult


class SoilStressFlags(BaseModel):
    salinity_risk: bool
    alkalinity_risk: bool
    groundwater_stress: bool
    moisture_depletion_stress: bool
    active_flags: list[str]


class DecisionAssessment(BaseModel):
    irrigation_required: bool
    crop_water_demand_mm: float
    effective_rainfall_mm: float
    water_deficit_mm: float
    gross_irrigation_mm: float
    urgency: Literal["Low", "Medium", "High"]
    recommendation: str
    delay_impact: str
    irrigation_status: str
    soil_texture: str
    crop_type: str
    is_critical_stage: bool
    soil_moisture_pct: float
    trigger_moisture_pct: float
    field_capacity_pct: float
    wilting_point_pct: float
    depletion_fraction: float
    projected_moisture_2d_pct: float
    projected_moisture_3d_pct: float
    days_to_stress_estimate: float
    active_stress_flags: list[str]


class ShapExplanationBlock(BaseModel):
    summary: str
    top_positive_features: list[FeatureContribution]
    top_negative_features: list[FeatureContribution]


class PredictResponse(BaseModel):
    resolved_state: dict[str, Any]
    irrigation_status: ModelPredictionBlock
    legacy_risk: ModelPredictionBlock
    soil_stress_flags: SoilStressFlags
    decision_support: DecisionAssessment
    shap_explanation: ShapExplanationBlock
    disclaimer: str


class SimulateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_state: FieldStateInput = Field(default_factory=FieldStateInput)
    rainfall_delta: float = Field(default=0.0, ge=-100.0, le=500.0)
    temp_delta: float = Field(default=0.0, ge=-25.0, le=25.0)
    soil_moisture_delta: float = Field(default=0.0, ge=-50.0, le=50.0)
    zero_tillage_enabled: bool = False


class SimulateDeltaItem(BaseModel):
    feature: str
    baseline: float
    simulated: float
    change: float


class SimulateResponse(BaseModel):
    baseline_risk_prediction: dict[str, Any]
    simulated_risk_prediction: dict[str, Any]
    baseline_irrigation_status: dict[str, Any]
    simulated_irrigation_status: dict[str, Any]
    feature_deltas: list[SimulateDeltaItem]
    estimated_water_saved_pct: float
    baseline_row: dict[str, Any]
    simulated_row: dict[str, Any]


# --- Model Lab ---

class ModelLabResponse(BaseModel):
    metric_label: str
    evaluation_disclaimer: str
    split: dict[str, Any]
    best_model: str
    models: dict[str, Any]
    targets: dict[str, Any]
