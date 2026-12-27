# AgriSoil Research — Adaptive Irrigation Risk & Decision Support System

> **An Intelligent Exploratory Data Analytics-Based Soil Behaviour Monitoring and Adaptive Irrigation Risk Prediction System**

A full-stack agronomic research prototype combining **real historical weather & FAO-56 ET₀ data** (Open-Meteo Archive API) and **real district groundwater exploitation metadata** (CGWB) with a **mass-conserving daily soil-water balance model**, decoupled ML classifiers, probability calibration, out-of-distribution (OOD) safety checks, SHAP explainability, an agronomic decision-support engine, a FastAPI backend, and a React + TypeScript dashboard.

---

## 1. Problem Statement & Scientific Framing

Agricultural regions such as **Western Uttar Pradesh (Upper Gangetic Plains)** face simultaneous pressures from over-exploited groundwater aquifers (93%–124% annual extraction across the 8 modeled districts), soil salinity/alkalinity buildup from brackish tubewell irrigation, and inefficient fixed-schedule flood irrigation.

### Honest Data Provenance & Limitations

| Layer | Provenance | Details |
| --- | --- | --- |
| Weather & FAO-56 ET₀ (`temp_c`, `rainfall_mm`, `et0_mm`, `wind_speed_kmh`) | **Real** | Daily records (`2024-01-01` → `2026-12-01`) from Open-Meteo Archive API (`Asia/Kolkata`) |
| Groundwater status (`cgwb_status`, `extraction_pct`) | **Real** | Central Ground Water Board (CGWB) district assessments in `configs/regions.yaml` |
| Soil water balance, moisture, pH, EC, NPK | **Simulated** | Physics-inspired daily root-zone balance differentiated by texture (`sandy`, `loamy`, `clayey`) and gradual solute mixing |
| Targets (`irrigation_status`, stress flags, `risk_label`) | **Simulated** | Deterministic FAO-56 / USDA agronomic rule labels derived from the simulated soil state |

> **Important:** All ML metrics reported in this repository represent **synthetic-label benchmark performance** (recovery of rule-based labels and cross-district robustness on simulated soil data) — **NOT real-world field accuracy**. Deploying for operational irrigation requires calibration and validation against in-situ IoT soil sensors and observed crop-yield / water-potential measurements.

See **[`data_dictionary.md`](data_dictionary.md)** for the full column-by-column specification (units, sources, formulas, leakage warnings, and **Real** vs. **Simulated** labels for all 47 columns in `data/processed/soil_weather_features.csv`).

---

## 2. System Architecture

```text
┌────────────────────────────────────────────────────────────────────────────┐
│                   Frontend — React 19 + TypeScript + Vite                  │
│             Tailwind CSS v4 · Recharts · Leaflet · Lucide Icons            │
│  Overview | Regional Explorer | Soil Analytics | Risk & Advisory |         │
│  Irrigation Simulator | Model Lab      (strictly consumes /api/* REST)     │
└──────────────────────────────────┬─────────────────────────────────────────┘
                                   │ HTTP / JSON (CORS: localhost:5173)
                                   ▼
┌────────────────────────────────────────────────────────────────────────────┐
│                      Backend — FastAPI + Pydantic v2                       │
│   api/main.py · api/schemas.py · api/services.py (mtime-aware caching)     │
│   /api/health · /api/regions · /api/overview · /api/eda                    │
│   /api/predict · /api/simulate · /api/model-lab                            │
└──────┬────────────────┬─────────────────┬─────────────────┬────────────────┘
       │                │                 │                 │
       ▼                ▼                 ▼                 ▼
┌─────────────┐  ┌─────────────┐  ┌──────────────┐  ┌───────────────────────┐
│  EDA Engine │  │ ML Predictor│  │   Decision   │  │   What-If Simulator   │
│  eda_engine │  │  + XAI/OOD  │  │    Engine    │  │     simulator.py      │
│             │  │ risk_pred.  │  │ decision_eng │  │                       │
│ IF Outliers │  │ Calibrated  │  │ FAO-56 ETc,  │  │ Rain / Temp / SM      │
│ Lag Corrs   │  │ Entropy/OOD │  │ Deficit mm,  │  │ Zero-Tillage (-22%    │
│ Seasonal    │  │ SHAP Trees  │  │ 2–3d Delay   │  │ ET0), Water Saved (%) │
│ PCA+KMeans  │  │             │  │ Impact       │  │                       │
└─────────────┘  └──────▲──────┘  └──────────────┘  └───────────────────────┘
                        │
        ┌───────────────┴────────────────┐
        │   Offline Pipeline (src/)      │
        │   fetch_weather.py  (Real API) │
        │   preprocessing.py  (SW bal.)  │
        │   model_train.py    (L1/L2/L3) │
        └────────────────────────────────┘
```

### Physical Soil-Water Balance (`src/preprocessing.py`)

Root-zone water storage $SW_t = (\theta_t / 100) \cdot Z_r$ (mm) evolves daily with **exact zero mass-balance residual** (`max |residual| = 0.000000 mm` across all 8,528 rows):

$$SW_t = SW_{t-1} + P_t + I_t - ET_{c,t} - D_t - R_t$$

- **`sandy`** (`up_agra`, `up_gbn`): low field capacity (23%), rapid drainage (`0.45`), high infiltration (55 mm), fast salt leaching.
- **`loamy`** (`up_meerut`, `up_ghaziabad`, `up_baghpat`, `up_bulandshahr`): balanced field capacity (33%), moderate drainage (`0.25`).
- **`clayey`** (`up_shamli`, `up_saharanpur`): high field capacity (40%), slow drainage (`0.12`), higher runoff & salt retention.
- **Gradual salinity (`soil_ec_ds_m`)**: conservative mixing + evaporative concentration + leaching dilution (median `|ΔEC| = 0.009 dS/m/day`, 99th percentile `0.0587 dS/m/day`).
- **Decoupled targets**:
  - `irrigation_status`: `0` Under-Irrigated (15.95%), `1` Optimal (60.44%), `2` Over-Irrigated (23.62%)
  - Multi-flag indicators: `salinity_risk` (10.12%), `alkalinity_risk` (6.82%), `groundwater_stress` (50.00%), `moisture_depletion_stress` (7.07%)
  - Backward-compatible composite `risk_label` (0–3) retained for legacy consumers.

---

## 3. Key Validation Insights (Synthetic-Label Benchmark)

Evaluated via `src/model_train.py` and logged in `models/model_metrics.json`:

| Target | L1 Temporal 80/20 (Best Raw) | Sigmoid Calibration (`Brier` / `LogLoss` / `ECE`) | L2 Spatial LODO (8-fold `GroupKFold`) | L3 Rule Baseline (Static 22% / 36%) | ML − Rule Macro F1 |
| --- | --- | --- | --- | --- | ---: |
| `irrigation_status` (3-class) | **LightGBM**: Acc `0.9947`, Macro F1 `0.9937` | `0.01056→0.00809` / `0.03089→0.01575` / `0.00534→0.00409` | **XGBoost**: Pooled F1 `0.8756` (Mean fold `0.8381 ± 0.1785`) | Acc `0.7161`, Macro F1 `0.6895` | **`+0.3042`** |
| `risk_label` (4-class, legacy) | **RandomForest**: Acc `0.9959`, Macro F1 `0.9952` | `0.03981→0.01196` / `0.12571→0.02756` / `0.10698→0.00971` | **LightGBM**: Pooled F1 `0.8716` (Mean fold `0.8392 ± 0.0849`) | Acc `0.7880`, Macro F1 `0.7880` | **`+0.2072`** |

**Notable Scientific Findings:**
1. **Probability Calibration Matters:** Raw `RandomForest` achieved the highest legacy L1 Macro F1 (`0.9952`), yet was poorly calibrated (`ECE = 0.10698`). Chronological sigmoid calibration (`CalibratedClassifierCV(FrozenEstimator(...))`) reduced Brier score by **70%**, log loss by **78%**, and **ECE by 91%** (`0.10698 → 0.00971`).
2. **Spatial Generalization & `up_meerut` Confounding:** Leaving one district out drops Macro F1 by ~`0.12` relative to the temporal split. On `irrigation_status`, `up_meerut` dropped to **`0.4691` F1** because it is the **only `loamy + sugarcane` district** in the dataset — holding it out forces the model to extrapolate across an unseen `soil_texture × crop_type` interaction.
3. **OOD Safety:** `src/risk_predictor.py` monitors training feature `min`/`max` ranges and unseen categories, downgrading `confidence_tier` automatically when inputs fall outside training support.

---

## 4. Repository Structure

```text
soil-irrigation-system/
├── api/                     # FastAPI backend (main.py, schemas.py, services.py)
├── configs/regions.yaml     # Western UP districts, CGWB stats, textures, FAO-56 crops
├── data/
│   ├── raw/                 # western_up_weather.csv (Open-Meteo Archive API)
│   └── processed/           # soil_weather_features.csv (8,528 × 47)
├── frontend/                # Vite + React 19 + TypeScript + Tailwind v4 dashboard
│   ├── Dockerfile           # Multi-stage node:20-alpine → nginx:alpine build
│   ├── nginx.conf           # SPA fallback configuration
│   └── src/                 # 6 pages consuming /api/* exclusively (Leaflet uses OSM tiles, no API key needed)
├── models/                  # Tree + calibrated joblib models, OOD metadata, metrics JSON
├── src/
│   ├── fetch_weather.py     # Open-Meteo historical weather & ET0 ingestion
│   ├── preprocessing.py     # Soil-water balance, gradual EC/pH, decoupled labels
│   ├── eda_engine.py        # Anomalies, correlations, lags, decomposition, PCA+KMeans
│   ├── model_train.py       # L1 temporal, L2 spatial LODO, L3 rule baseline, calibration
│   ├── decision_engine.py   # FAO-56 irrigation requirement, urgency, 2–3d delay impact
│   ├── risk_predictor.py    # Calibrated probabilities, entropy, OOD checks, SHAP
│   └── simulator.py         # What-if scenario shocks & water savings estimator
├── tests/                   # 19 pytest unit & FastAPI TestClient integration tests
├── .github/workflows/ci.yml # GitHub Actions CI (backend tests + frontend build)
├── Dockerfile.backend       # Python 3.11-slim FastAPI image
├── docker-compose.yml       # Full-stack local orchestration (backend:8000, frontend:5173)
├── data_dictionary.md       # Complete feature provenance & formula documentation
├── app.py                   # Original Streamlit dashboard (retained, backward compatible)
└── requirements.txt
```

---

## 5. Quickstart & Commands

### A. Install Dependencies & Run Offline ML Pipeline

```powershell
cd soil-irrigation-system
pip install -r requirements.txt

# 1. Fetch real historical weather & FAO-56 ET0 from Open-Meteo (optional if CSV exists)
python src/fetch_weather.py

# 2. Run soil-water balance simulation, feature engineering & decoupled labeling
python src/preprocessing.py

# 3. Train & validate models across L1 Temporal, L2 Spatial LODO & L3 Rule Baseline
python src/model_train.py
```

### B. Run FastAPI Backend

```powershell
cd soil-irrigation-system
python -m uvicorn api.main:app --reload --port 8000
```

Interactive OpenAPI docs: `http://localhost:8000/docs`

### C. Run React + TypeScript Frontend

```powershell
cd soil-irrigation-system/frontend
copy .env.example .env   # On macOS/Linux: cp .env.example .env
npm install
npm run dev
```

Dashboard URL: `http://localhost:5173` (CORS pre-configured for `localhost:5173` and `127.0.0.1:5173`).

### D. Run Automated Tests (Pytest)

```powershell
cd soil-irrigation-system
python -m pytest -v
```

Covers water-balance mass conservation, zero-NaN integrity, decoupled labels/stress flags, decision engine deficit/urgency math, calibrated probabilities, OOD detection, and all 7 FastAPI endpoints (including `404` & `422` handling).

### E. Run with Docker Compose

```powershell
cd soil-irrigation-system
docker compose up --build
```

- Frontend (Nginx SPA): `http://localhost:5173`
- Backend (FastAPI): `http://localhost:8000` (`http://localhost:8000/api/health`)

*(To run the legacy Streamlit dashboard instead: `streamlit run app.py`.)*

---

## 6. Continuous Integration

GitHub Actions (`.github/workflows/ci.yml`) runs on every `push` and `pull_request` to `main`:
- **`backend-tests`**: Python 3.11 → `pip install -r requirements.txt` → `python -m pytest -v`
- **`frontend-build`**: Node 20 → `npm ci && npm run build` inside `frontend/`
