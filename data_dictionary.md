# Data Dictionary — `data/processed/soil_weather_features.csv`

This document describes every column in `soil_weather_features.csv` (8,528 rows × 47 columns; 8 Western Uttar Pradesh districts × 1,066 daily records from `2024-01-01` to `2026-12-01`).

> **Scientific Transparency Note:** Meteorological drivers (`temp_c`, `rainfall_mm`, `et0_mm`, `wind_speed_kmh`) and district groundwater exploitation metadata (`cgwb_status`, `extraction_pct`) are **Real** (sourced from Open-Meteo Archive API and CGWB reports). **All soil moisture, water-balance flux, soil chemistry (pH, EC), NPK, and target labels are Simulated / rule-derived** for prototyping and agronomic decision-support research — not ground-truth IoT sensor measurements or field-observed yield/stress outcomes.

---

## Water-Balance & Solute Equations

For each district and crop with effective root-zone depth $Z_r$ (`root_zone_depth_mm`), volumetric soil moisture $\theta_t$ (`soil_moisture_pct`, % v/v) maps to root-zone water storage $SW_t = (\theta_t / 100) \cdot Z_r$ (mm). Daily storage evolves strictly with zero mass-balance residual:

$$SW_t = SW_{t-1} + P_t + I_t - ET_{c,t} - D_t - R_t$$

Equivalently, grouping net infiltrated rainfall after surface runoff as $P_{\text{effective},t}$:

- **Infiltration & runoff ($R_t$, $P_{\text{effective},t}$):** Intensity-excess runoff above texture- and wetness-adjusted infiltration capacity, plus saturation-excess spill above `saturation_pct` ($\theta_{\text{sat}}$).
  - $P_{\text{effective},t} = \max(0,\, P_{\text{infil},t} - \min(R_{\text{sat},t},\, P_{\text{infil},t}))$, preventing double-counting of runoff.
- **Crop evapotranspiration ($ET_{c,t}$):**
  - $ET_{c,t} = K_c \cdot ET_0 \cdot K_s \cdot \bigl(1 + 0.012 \cdot \max(T_t - 30,\, 0)\bigr)$, throttled when root-zone storage approaches the hygroscopic floor so mass conservation holds.
  - $K_s = 1$ while root-zone depletion $D_{r} \le \text{RAW} = p \cdot \text{TAW}$, declining linearly toward $0.15$ as $D_r \to \text{TAW}$ (FAO-56).
- **Deep drainage ($D_t$):**
  - $D_t = k_{\text{drain}}(\text{texture}) \cdot \max(0,\, SW_{\text{after\_sat}} - SW_{FC})$, with `sandy` (0.45) > `loamy` (0.25) > `clayey` (0.12).
- **Gradual salinity ($EC_t$):** Conservative mixing of irrigation water salinity with pore water, evaporative concentration proportional to $ET_{c,t}/Z_r$, leaching dilution from drainage and effective rain, and mild cation-exchange buffering toward the district baseline (no abrupt random spikes).

> **Note on `soil_ec_ds_m` threshold:** The alert threshold `2.2 dS/m` is a conservative monitoring flag for mixed cropping systems. In FAO-56 literature, saturated-paste thresholds ($EC_e$) vary by crop (e.g., ~1.7 dS/m for potato and sugarcane, ~6.0 dS/m for wheat).

---

## Soil Texture Hydraulic Profiles (`configs/regions.yaml`)

| Texture | Districts | PWP (%) | FC (%) | SAT (%) | `drainage_coeff` | `infiltration_cap_mm` | `runoff_coeff` | `ec_leach_efficiency` | `salt_retention_factor` | `aeration_margin_pct` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sandy` | `up_agra`, `up_gbn` | 9.0 | 23.0 | 41.0 | 0.45 | 55.0 | 0.15 | 0.65 | 0.85 | 2.0 |
| `loamy` | `up_meerut`, `up_ghaziabad`, `up_baghpat`, `up_bulandshahr` | 15.0 | 33.0 | 46.0 | 0.25 | 32.0 | 0.35 | 0.45 | 1.00 | 2.0 |
| `clayey` | `up_shamli`, `up_saharanpur` | 20.0 | 40.0 | 50.0 | 0.12 | 18.0 | 0.55 | 0.28 | 1.20 | 1.5 |

---

## Column Reference

### 1. Identification, Region & Static Metadata

| Feature | Type | Unit | Source | Formula / Derivation | Real or Simulated |
| --- | --- | --- | --- | --- | --- |
| `timestamp` | date | YYYY-MM-DD | Open-Meteo Archive API | Daily local date (`Asia/Kolkata`) | **Real** |
| `region_id` | string | — | `configs/regions.yaml` | Active region key (`western_up`) | **Real** (Config) |
| `district_id` | string | — | `configs/regions.yaml` | Unique district identifier (`up_*`) | **Real** (Config) |
| `district_name` | string | — | `configs/regions.yaml` | Administrative district name | **Real** (Config) |
| `cgwb_status` | string | category | CGWB via `configs/regions.yaml` | Groundwater extraction category (`Safe`, `Semi-Critical`, `Critical`, `Over-Exploited`) | **Real** |
| `extraction_pct` | float | % | CGWB via `configs/regions.yaml` | Annual groundwater extraction as % of extractable recharge | **Real** |
| `gw_stress_weight` | float | multiplier | `configs/regions.yaml` | Lookup weight mapped from `cgwb_status` (`Critical=1.25`, `Over-Exploited=1.40`) | **Simulated** (Heuristic mapping from Real CGWB) |
| `crop_type` | string | category | `configs/regions.yaml` | Balanced assignment from each district's `dominant_crops` (`wheat`, `sugarcane`, `potato`) | **Simulated** (Rule-assigned from Real district crops) |
| `soil_texture` | string | category | `configs/regions.yaml` | Regional texture class (`sandy`, `loamy`, `clayey`) | **Simulated** (Representative alluvial mapping) |
| `root_zone_depth_mm` | float | mm | `configs/regions.yaml` | Effective crop root depth $Z_r$ (`wheat=600`, `sugarcane=800`, `potato=450`) | **Simulated** (Literature constant) |
| `wilting_point_pct` | float | % v/v | `configs/regions.yaml` | Texture permanent wilting point ($\theta_{PWP}$) | **Simulated** (FAO-56 texture table) |
| `field_capacity_pct` | float | % v/v | `configs/regions.yaml` | Texture field capacity ($\theta_{FC}$) | **Simulated** (FAO-56 texture table) |
| `saturation_pct` | float | % v/v | `configs/regions.yaml` | Texture volumetric saturation ($\theta_{sat}$) | **Simulated** (FAO-56 texture table) |
| `days_after_sowing` | int | days | Derived from `timestamp` & `sowing_months` | `(timestamp - primary_sow_date).days` on annual cycle | **Simulated** (Calendar proxy) |
| `is_critical_stage` | int | binary (0/1) | `configs/regions.yaml` | `1` if `critical_days_after_sowing[0] <= days_after_sowing <= [1]`, else `0` | **Simulated** (Rule-derived) |
| `crop_kc` | float | dimensionless | FAO-56 stage table + small noise | Stage-interpolated $K_c$ (initial/dev/mid/late/fallow; `mid` at critical stage) × $\mathcal{N}(1, 0.025)$ | **Simulated** |

### 2. Meteorological Drivers

| Feature | Type | Unit | Source | Formula / Derivation | Real or Simulated |
| --- | --- | --- | --- | --- | --- |
| `temp_c` | float | °C | Open-Meteo Archive API | `temperature_2m_mean` daily average air temperature | **Real** |
| `rainfall_mm` | float | mm/day | Open-Meteo Archive API | `precipitation_sum` daily total precipitation ($P_t$) | **Real** |
| `et0_mm` | float | mm/day | Open-Meteo Archive API | `et0_fao_evapotranspiration` FAO-56 Penman-Monteith reference ET₀ | **Real** |
| `wind_speed_kmh` | float | km/h | Open-Meteo Archive API | `wind_speed_10m_max` maximum daily wind speed at 10 m | **Real** |

### 3. Daily Soil-Water Balance & Moisture State

| Feature | Type | Unit | Source | Formula / Derivation | Real or Simulated |
| --- | --- | --- | --- | --- | --- |
| `p_effective_mm` | float | mm/day | `src/preprocessing.py` | $\max(0,\, P_{\text{infil},t} - \min(R_{\text{sat},t},\, P_{\text{infil},t}))$ — rain retained after runoff | **Simulated** (Derived from Real `rainfall_mm`) |
| `et_c_mm` | float | mm/day | `src/preprocessing.py` | $K_c \cdot ET_0 \cdot K_s \cdot (1 + 0.012 \max(T_t - 30, 0))$, floor-throttled for mass conservation | **Simulated** (Derived from Real `et0_mm`, `temp_c`) |
| `deep_drainage_mm` | float | mm/day | `src/preprocessing.py` | `drainage_coeff` $\times \max(0,\, SW_{\text{after\_sat}} - SW_{FC})$ | **Simulated** |
| `surface_runoff_mm` | float | mm/day | `src/preprocessing.py` | Intensity-excess runoff + wet-surface runoff + saturation-excess runoff ($R_t$) | **Simulated** |
| `irrigation_mm` | float | mm/day | `src/preprocessing.py` | Stochastic flood/furrow irrigation pulses simulating Western UP canal/tubewell schedules ($I_t$) | **Simulated** |
| `water_balance_residual_mm` | float | mm/day | `src/preprocessing.py` | $(SW_t - SW_{t-1}) - (P_t + I_t - ET_{c,t} - D_t - R_t)$ (audit check; = `0.000000`) | **Simulated** (Diagnostic check) |
| `soil_moisture_pct` | float | % v/v | `src/preprocessing.py` | $100 \cdot SW_t / Z_r$ | **Simulated** |
| `available_water_pct` | float | fraction (0–1.5) | `src/preprocessing.py` | `clip((soil_moisture_pct - wilting_point_pct) / (field_capacity_pct - wilting_point_pct), 0, 1.5)` | **Simulated** |
| `depletion_fraction` | float | fraction (0–1.5) | `src/preprocessing.py` | `clip((field_capacity_pct - soil_moisture_pct) / (field_capacity_pct - wilting_point_pct), 0, 1.5)` ($D_r / \text{TAW}$) | **Simulated** |

### 4. Engineered Rolling & Lag Features

| Feature | Type | Unit | Source | Formula / Derivation | Real or Simulated |
| --- | --- | --- | --- | --- | --- |
| `moisture_drying_rate` | float | %/day | `src/preprocessing.py` | `diff(1)` of `soil_moisture_pct` per district (`0.0` on day 0) | **Simulated** |
| `rolling_3d_rain_mm` | float | mm/3d | `src/preprocessing.py` | Per-district 3-day trailing sum of `rainfall_mm` (`min_periods=1`) | **Real** (Derived from Real `rainfall_mm`) |
| `rolling_3d_et0_mm` | float | mm/3d | `src/preprocessing.py` | Per-district 3-day trailing sum of `et0_mm` (`min_periods=1`) | **Real** (Derived from Real `et0_mm`) |
| `water_balance_3d` | float | mm/3d | `src/preprocessing.py` | `rolling_3d_rain_mm - rolling_3d_et0_mm` | **Real** (Derived from Real weather) |

### 5. Soil Chemistry & Nutrients

| Feature | Type | Unit | Source | Formula / Derivation | Real or Simulated |
| --- | --- | --- | --- | --- | --- |
| `soil_ph` | float | pH | `src/preprocessing.py` | Gradual alkalinization from sodic groundwater & evaporation vs. leaching & buffering (clipped `[6.2, 9.3]`) | **Simulated** |
| `soil_ec_ds_m` | float | dS/m | `src/preprocessing.py` | Conservative solute mixing from irrigation EC + evaporative concentration − drainage/rain leaching + buffering (clipped `[0.35, 4.2]`) | **Simulated** |
| `ec_daily_change` | float | dS/m/day | `src/preprocessing.py` | `diff(1)` of `soil_ec_ds_m` per district (`0.0` on day 0; audit for gradualness) | **Simulated** |
| `soil_n` | float | kg/ha | `src/preprocessing.py` | District baseline N minus wet-surge/drainage leaching + Gaussian noise (clipped `[110, 390]`) | **Simulated** |
| `soil_p` | float | kg/ha | `src/preprocessing.py` | District baseline P minus mild wet-surge loss + Gaussian noise (clipped `[8, 48]`) | **Simulated** |
| `soil_k` | float | kg/ha | `src/preprocessing.py` | District baseline K minus wet-surge/drainage leaching + Gaussian noise (clipped `[100, 340]`) | **Simulated** |

### 6. Target Labels & Multi-Flag Stress Indicators

> **Leakage Warning:** Do **not** feed `depletion_fraction`, `available_water_pct`, `wilting_point_pct`, `field_capacity_pct`, `saturation_pct`, or any target/flag column into ML training when evaluating generalization on `irrigation_status` or `risk_label`.

| Feature | Type | Values / Unit | Source | Formula / Derivation | Real or Simulated |
| --- | --- | --- | --- | --- | --- |
| `irrigation_status` | int | `0`, `1`, `2` | `src/preprocessing.py` | Decoupled moisture status: `0` if $\theta < \theta_{PWP} + (1 - p_{\text{eff}})(\theta_{FC}-\theta_{PWP})$; `2` if $\theta > \theta_{FC} + \text{aeration\_margin}$; else `1` | **Simulated** (Rule label) |
| `irrigation_status_name` | string | label | `src/preprocessing.py` | `0`: `Under-Irrigated`, `1`: `Optimal`, `2`: `Over-Irrigated` | **Simulated** (Rule label) |
| `salinity_risk` | int | binary (0/1) | `src/preprocessing.py` | `1` if `soil_ec_ds_m >= 2.2`, else `0` | **Simulated** (Rule label) |
| `alkalinity_risk` | int | binary (0/1) | `src/preprocessing.py` | `1` if `soil_ph >= 8.4`, else `0` | **Simulated** (Rule label) |
| `groundwater_stress` | int | binary (0/1) | `src/preprocessing.py` | `1` if `extraction_pct >= 100.0` or `cgwb_status == "Over-Exploited"`, else `0` | **Real** (Threshold on Real CGWB status) |
| `moisture_depletion_stress` | int | binary (0/1) | `src/preprocessing.py` | `1` if `depletion_fraction >= 0.65` (severe physiological depletion), else `0` | **Simulated** (Rule label) |
| `risk_label` | int | `0`–`3` | `src/preprocessing.py` | Legacy composite label with priority: `(salinity_risk \| alkalinity_risk) → 3`, `irrigation_status==0 → 0`, `irrigation_status==2 → 2`, else `1` | **Simulated** (Rule label) |
| `risk_name` | string | label | `src/preprocessing.py` | `0`: `Under-Irrigation`, `1`: `Optimal`, `2`: `Over-Irrigation`, `3`: `Salinity/Alkalinity` | **Simulated** (Rule label) |
