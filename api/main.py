"""FastAPI entrypoint for the Adaptive Irrigation Risk & Decision Support API."""

from __future__ import annotations

from fastapi import FastAPI, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .schemas import (
    EdaResponse,
    FieldStateInput,
    HealthResponse,
    ModelLabResponse,
    OverviewResponse,
    PredictResponse,
    RegionsResponse,
    SimulateRequest,
    SimulateResponse,
)
from .services import (
    DistrictNotFoundError,
    RecordNotFoundError,
    get_eda_payload,
    get_health_payload,
    get_model_lab_payload,
    get_overview_payload,
    get_predict_payload,
    get_regions_payload,
    get_simulate_payload,
)

app = FastAPI(
    title="Soil Behaviour Intelligence & Adaptive Irrigation API",
    version="2.0.0",
    description=(
        "REST backend exposing cached regional analytics, intelligent EDA, decoupled "
        "ML risk predictions with uncertainty/OOD checks, agronomic decision support, "
        "what-if simulation, and 3-level synthetic-label benchmark metrics."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "https://agrisoil.pages.dev",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(DistrictNotFoundError)
async def _handle_district_not_found(_: Request, exc: DistrictNotFoundError) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": str(exc)})


@app.exception_handler(RecordNotFoundError)
async def _handle_record_not_found(_: Request, exc: RecordNotFoundError) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": str(exc)})


@app.exception_handler(ValueError)
async def _handle_value_error(_: Request, exc: ValueError) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": str(exc)})


@app.exception_handler(FileNotFoundError)
async def _handle_missing_artifact(_: Request, exc: FileNotFoundError) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.get("/api/health", response_model=HealthResponse, tags=["System"])
def health() -> dict:
    """Service health, processed dataset size, and loaded model checks."""
    return get_health_payload()


@app.get("/api/regions", response_model=RegionsResponse, tags=["Metadata"])
def regions() -> dict:
    """Configured regions, districts, soil textures, and crop parameters."""
    return get_regions_payload()


@app.get("/api/overview", response_model=OverviewResponse, tags=["Dashboard"])
def overview(
    district_id: str | None = Query(default=None, description="Optional district ID filter"),
    days: int = Query(default=180, ge=7, le=1066, description="Trailing trend window length in days"),
) -> dict:
    """Regional or district KPIs, moisture vs rainfall/ET0 trend, and stress counts."""
    return get_overview_payload(district_id=district_id, window_days=days)


@app.get("/api/eda", response_model=EdaResponse, tags=["EDA"])
def eda(
    district_id: str | None = Query(default=None, description="Optional district ID for decomposition and scoped EDA"),
    decomp_days: int = Query(default=365, ge=60, le=1066, description="Trailing days of seasonal decomposition"),
) -> dict:
    """Anomalies, correlation matrix, weather lag effects, seasonal decomposition, and PCA clusters."""
    return get_eda_payload(district_id=district_id, decomp_days=decomp_days)


@app.post("/api/predict", response_model=PredictResponse, tags=["Inference"])
def predict(payload: FieldStateInput) -> dict:
    """Run decoupled irrigation status, risk prediction, OOD/uncertainty, SHAP, and decision support."""
    return get_predict_payload(payload)


@app.post("/api/simulate", response_model=SimulateResponse, tags=["Simulation"])
def simulate(payload: SimulateRequest) -> dict:
    """Run what-if climate/management shock simulation reusing src/simulator.py."""
    return get_simulate_payload(
        base_state=payload.base_state,
        rainfall_delta=payload.rainfall_delta,
        temp_delta=payload.temp_delta,
        soil_moisture_delta=payload.soil_moisture_delta,
        zero_tillage_enabled=payload.zero_tillage_enabled,
    )


@app.get("/api/model-lab", response_model=ModelLabResponse, tags=["Validation"])
def model_lab() -> dict:
    """Return 3-level synthetic-label benchmark metrics, calibration, and disclaimers."""
    return get_model_lab_payload()
