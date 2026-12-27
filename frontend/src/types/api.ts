export type PageKey =
  | 'overview'
  | 'explorer'
  | 'analytics'
  | 'predict'
  | 'simulator'
  | 'model-lab';

export interface ModelStatusItem {
  target: string;
  loaded: boolean;
  best_model_name: string | null;
  calibrated_loaded: boolean;
  split_cutoff_date: string | null;
}

export interface HealthResponse {
  status: 'ok' | 'degraded';
  dataset_rows: number;
  dataset_columns: number;
  districts_count: number;
  date_range: [string, string];
  models: ModelStatusItem[];
  metric_label: string;
}

export interface CropMeta {
  id: string;
  sowing_months: number[];
  harvest_months: number[];
  season_length_days: number | null;
  critical_stage: string;
  critical_days_after_sowing: number[];
  optimal_moisture_pct: number[];
  root_zone_depth_mm: number | null;
  mad_fraction: number | null;
  critical_mad_fraction: number | null;
  kc_stages: Record<string, number>;
  water_sensitivity_multiplier: number | null;
}

export interface SoilTextureMeta {
  id: string;
  description: string;
  wilting_point_pct: number;
  field_capacity_pct: number;
  saturation_pct: number;
  drainage_coeff: number;
  infiltration_cap_mm: number;
  runoff_coeff: number;
  ec_leach_efficiency: number;
  salt_retention_factor: number;
  aeration_margin_pct: number;
}

export interface DistrictMeta {
  id: string;
  name: string;
  lat: number;
  lon: number;
  cgwb_status: string;
  extraction_pct: number | null;
  soil_texture: string;
  dominant_crops: string[];
  assigned_crop: string | null;
}

export interface RegionMeta {
  id: string;
  name: string;
  agro_zone: string;
  default_soil_type: string;
  groundwater_stress_weights: Record<string, number>;
  soil_textures: SoilTextureMeta[];
  crops: CropMeta[];
  districts: DistrictMeta[];
}

export interface RegionsResponse {
  active_region: string;
  regions: RegionMeta[];
}

export interface OverviewKPIs {
  scope: 'region' | 'district';
  latest_date: string;
  district_id: string | null;
  district_name: string | null;
  crop_type: string | null;
  soil_texture: string | null;
  cgwb_status: string | null;
  extraction_pct: number | null;
  avg_soil_moisture_pct: number;
  latest_soil_moisture_pct: number;
  avg_temp_c: number;
  avg_et0_mm: number;
  total_rainfall_mm: number;
  avg_soil_ec_ds_m: number;
  avg_soil_ph: number;
  latest_irrigation_status: string | null;
  latest_urgency: string | null;
}

export interface TrendPoint {
  date: string;
  soil_moisture_pct: number;
  rainfall_mm: number;
  et0_mm: number;
  temp_c: number;
  soil_ec_ds_m: number | null;
  p_effective_mm: number | null;
  et_c_mm: number | null;
}

export interface StressCounts {
  salinity_risk: number;
  alkalinity_risk: number;
  groundwater_stress: number;
  moisture_depletion_stress: number;
}

export interface OverviewResponse {
  scope: 'region' | 'district';
  district_id: string | null;
  window_days: number;
  total_records: number;
  kpis: OverviewKPIs;
  trend_series: TrendPoint[];
  irrigation_status_distribution: Record<string, number>;
  stress_counts_window: StressCounts;
  stress_counts_total: StressCounts;
  active_latest_flags: string[];
  data_note: string;
}

export interface AnomalyRecord {
  timestamp: string;
  district_id: string;
  district_name: string;
  soil_moisture_pct: number;
  moisture_drying_rate: number;
  temp_c: number;
  et0_mm: number;
  anomaly_reason: string;
}

export interface EdaResponse {
  district_id: string;
  district_name: string;
  scope: 'region' | 'district';
  anomalies: {
    total_records: number;
    total_flagged: number;
    counts_by_reason: Record<string, number>;
    recent_flagged: AnomalyRecord[];
  };
  correlation_matrix: {
    features: string[];
    matrix: (number | null)[][];
  };
  lag_correlations: {
    driver_day_t: string;
    target: string;
    lag_days: string;
    pearson_r: number | null;
  }[];
  seasonal_decomposition: {
    district_id: string;
    district_name: string;
    period: number;
    points: {
      date: string;
      observed: number | null;
      trend: number | null;
      seasonal: number | null;
      residual: number | null;
    }[];
  };
  clusters: {
    summary: {
      regime_cluster: number;
      regime_name: string;
      count: number;
      share_pct: number;
      soil_moisture_pct: number;
      moisture_drying_rate: number;
      et0_mm: number;
      temp_c: number;
      water_balance_3d: number;
      soil_ec_ds_m: number;
    }[];
    sampled_points: {
      pca_1: number;
      pca_2: number;
      regime_cluster: number;
      regime_name: string;
      district_id: string;
      district_name: string;
      timestamp: string;
      soil_moisture_pct: number;
      et0_mm: number;
      soil_ec_ds_m: number;
    }[];
    total_points: number;
  };
}

export interface FieldStateInput {
  district_id?: string | null;
  date?: string | null;
  crop_type?: string | null;
  soil_texture?: string | null;
  cgwb_status?: string | null;
  extraction_pct?: number | null;
  gw_stress_weight?: number | null;
  days_after_sowing?: number | null;
  is_critical_stage?: number | null;
  temp_c?: number | null;
  rainfall_mm?: number | null;
  et0_mm?: number | null;
  wind_speed_kmh?: number | null;
  soil_moisture_pct?: number | null;
  moisture_drying_rate?: number | null;
  rolling_3d_rain_mm?: number | null;
  rolling_3d_et0_mm?: number | null;
  water_balance_3d?: number | null;
  soil_ph?: number | null;
  soil_ec_ds_m?: number | null;
  soil_n?: number | null;
  soil_p?: number | null;
  soil_k?: number | null;
}

export interface FeatureContribution {
  feature: string;
  value: number;
  shap_value: number;
}

export interface OODCheckResult {
  is_ood: boolean;
  ood_feature_count: number;
  out_of_range_features: {
    feature: string;
    value: number;
    train_min: number;
    train_max: number;
    direction: 'below_min' | 'above_max';
  }[];
  unknown_categories: { feature: string; value: string }[];
  warnings: string[];
}

export interface ModelPredictionBlock {
  predicted_class: number;
  predicted_label: string;
  confidence: number;
  confidence_tier: 'High' | 'Medium' | 'Low';
  entropy: number;
  normalized_entropy: number;
  is_calibrated_prob: boolean;
  probabilities: Record<string, number>;
  ood_check: OODCheckResult;
  uncertainty: {
    entropy: number;
    normalized_entropy: number;
    raw_confidence_tier: 'High' | 'Medium' | 'Low';
    confidence_tier: 'High' | 'Medium' | 'Low';
  };
}

export interface DecisionAssessment {
  irrigation_required: boolean;
  crop_water_demand_mm: number;
  effective_rainfall_mm: number;
  water_deficit_mm: number;
  gross_irrigation_mm: number;
  urgency: 'Low' | 'Medium' | 'High';
  recommendation: string;
  delay_impact: string;
  irrigation_status: string;
  soil_texture: string;
  crop_type: string;
  is_critical_stage: boolean;
  soil_moisture_pct: number;
  trigger_moisture_pct: number;
  field_capacity_pct: number;
  wilting_point_pct: number;
  depletion_fraction: number;
  projected_moisture_2d_pct: number;
  projected_moisture_3d_pct: number;
  days_to_stress_estimate: number;
  active_stress_flags: string[];
}

export interface PredictResponse {
  resolved_state: Record<string, unknown>;
  irrigation_status: ModelPredictionBlock;
  legacy_risk: ModelPredictionBlock;
  soil_stress_flags: {
    salinity_risk: boolean;
    alkalinity_risk: boolean;
    groundwater_stress: boolean;
    moisture_depletion_stress: boolean;
    active_flags: string[];
  };
  decision_support: DecisionAssessment;
  shap_explanation: {
    summary: string;
    top_positive_features: FeatureContribution[];
    top_negative_features: FeatureContribution[];
  };
  disclaimer: string;
}

export interface SimulateRequest {
  base_state: FieldStateInput;
  rainfall_delta: number;
  temp_delta: number;
  soil_moisture_delta: number;
  zero_tillage_enabled: boolean;
}

export interface SimulateResponse {
  baseline_risk_prediction: Record<string, unknown>;
  simulated_risk_prediction: Record<string, unknown>;
  baseline_irrigation_status: Record<string, unknown>;
  simulated_irrigation_status: Record<string, unknown>;
  feature_deltas: {
    feature: string;
    baseline: number;
    simulated: number;
    change: number;
  }[];
  estimated_water_saved_pct: number;
  baseline_row: Record<string, unknown>;
  simulated_row: Record<string, unknown>;
}

export interface CalibrationMetrics {
  brier_score_multiclass: number;
  brier_score_mean_per_class: number;
  brier_per_class: Record<string, number>;
  log_loss: number;
  ece_10bin: number;
  reliability_bins: {
    bin: string;
    count: number;
    mean_confidence: number;
    empirical_accuracy: number;
    gap: number;
  }[];
}

export interface EvaluatedModelMetrics {
  accuracy: number;
  macro_f1: number;
  per_class_recall: Record<string, number>;
  confusion_matrix: {
    labels: string[];
    matrix: number[][];
  };
  calibration?: CalibrationMetrics;
  calibration_strategy?: string;
  mean_fold_macro_f1_present?: number;
  std_fold_macro_f1_present?: number;
  per_district_folds?: {
    fold: number;
    held_out_district: string;
    soil_texture: string;
    crop_type: string;
    cgwb_status: string;
    n_rows: number;
    present_classes: string[];
    classes_missing_in_train: string[];
    accuracy: number;
    macro_f1_present_classes: number;
  }[];
}

export interface TargetValidationSuite {
  target_column: string;
  metric_label: string;
  best_model: string;
  level_1_temporal_benchmark: {
    split_strategy: string;
    cutoff_date: string;
    models: Record<string, EvaluatedModelMetrics>;
    best_model_calibrated: EvaluatedModelMetrics;
  };
  level_2_spatial_lodo: {
    strategy: string;
    n_districts: number;
    best_spatial_model: string;
    models: Record<string, EvaluatedModelMetrics>;
  };
  level_3_rule_based_baseline: {
    description: string;
    temporal_test_set: EvaluatedModelMetrics;
    full_dataset: EvaluatedModelMetrics;
    ml_minus_rule_macro_f1_test: number;
  };
}

export interface ModelLabResponse {
  metric_label: string;
  evaluation_disclaimer: string;
  split: {
    strategy: string;
    cutoff_date: string;
    train_rows: number;
    test_rows: number;
    train_range: [string, string];
    test_range: [string, string];
  };
  best_model: string;
  models: Record<string, EvaluatedModelMetrics>;
  targets: Record<string, TargetValidationSuite>;
}
