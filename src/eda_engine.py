"""Intelligent EDA Engine for soil moisture, weather response, and regime discovery.

Provides modular, typed functions that return structured DataFrames and
interactive Plotly figures ready for direct rendering in Streamlit (``app.py``):
1. ``detect_anomalies`` — Isolation Forest + deterministic sensor/drop checks.
2. ``compute_correlations`` — Feature correlation matrix + t+1..t+3 lag effects.
3. ``decompose_moisture_series`` — Additive seasonal decomposition via statsmodels.
4. ``cluster_soil_regimes`` — PCA (2D) + K-Means soil behaviour regime clustering.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.seasonal import seasonal_decompose

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "soil_weather_features.csv"

CORR_FEATURES = [
    "soil_moisture_pct",
    "moisture_drying_rate",
    "temp_c",
    "rainfall_mm",
    "et0_mm",
    "wind_speed_kmh",
    "rolling_3d_rain_mm",
    "rolling_3d_et0_mm",
    "water_balance_3d",
    "soil_ph",
    "soil_ec_ds_m",
    "soil_n",
    "soil_p",
    "soil_k",
    "gw_stress_weight",
]

CLUSTER_FEATURES = [
    "soil_moisture_pct",
    "moisture_drying_rate",
    "et0_mm",
    "temp_c",
    "water_balance_3d",
    "soil_ec_ds_m",
]

ANOMALY_COLORS = {
    "Normal": "rgba(120, 144, 156, 0.25)",
    "Statistical Outlier (IF)": "#e67e22",
    "Sudden Moisture Drop": "#d62728",
    "Stuck Reading": "#8e44ad",
}


def load_processed_data(path: Path | str = PROCESSED_PATH) -> pd.DataFrame:
    """Load the processed feature dataset sorted by district and timestamp."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {file_path}. Run `python src/preprocessing.py` first."
        )
    df = pd.read_csv(file_path, parse_dates=["timestamp"])
    return df.sort_values(["district_id", "timestamp"]).reset_index(drop=True)


def detect_anomalies(
    df: pd.DataFrame,
    contamination: float = 0.03,
    random_state: int = 42,
) -> tuple[pd.DataFrame, go.Figure]:
    """Detect soil anomalies using Isolation Forest plus deterministic rule checks.

    Deterministic checks take precedence over statistical outliers:
    - ``Stuck Reading``: 3-day rolling std of ``soil_moisture_pct`` < 0.05.
    - ``Sudden Moisture Drop``: ``moisture_drying_rate`` < -6.0.
    - ``Statistical Outlier (IF)``: Isolation Forest anomaly prediction.
    """
    out = df.sort_values(["district_id", "timestamp"]).copy().reset_index(drop=True)
    grp = out.groupby("district_id", sort=False)

    # Rule 1: Stuck sensor (near-zero 3-day moisture variance)
    roll_std_3d = grp["soil_moisture_pct"].transform(
        lambda s: s.rolling(3, min_periods=3).std()
    )
    stuck_mask = roll_std_3d < 0.05

    # Rule 2: Implausible single-day moisture collapse
    sudden_drop_mask = out["moisture_drying_rate"] < -6.0

    # Rule 3: Multivariate Isolation Forest outlier detection
    if_features = ["soil_moisture_pct", "moisture_drying_rate", "temp_c", "et0_mm"]
    scaler = StandardScaler()
    scaled_x = scaler.fit_transform(out[if_features].fillna(out[if_features].median()))
    iso = IsolationForest(contamination=contamination, random_state=random_state)
    if_outlier_mask = iso.fit_predict(scaled_x) == -1

    out["anomaly_reason"] = np.select(
        [stuck_mask, sudden_drop_mask, if_outlier_mask],
        ["Stuck Reading", "Sudden Moisture Drop", "Statistical Outlier (IF)"],
        default="Normal",
    )
    out["is_anomaly"] = out["anomaly_reason"] != "Normal"

    # Build interactive scatter figure highlighting anomalies over time
    fig = go.Figure()
    for reason in ["Normal", "Statistical Outlier (IF)", "Sudden Moisture Drop", "Stuck Reading"]:
        sub = out[out["anomaly_reason"] == reason]
        if sub.empty:
            continue
        is_norm = reason == "Normal"
        fig.add_trace(
            go.Scatter(
                x=sub["timestamp"],
                y=sub["soil_moisture_pct"],
                mode="markers",
                name=f"{reason} ({len(sub)})",
                marker={
                    "color": ANOMALY_COLORS[reason],
                    "size": 3.5 if is_norm else 7.5,
                    "symbol": "circle" if is_norm else "diamond",
                },
                customdata=np.stack(
                    [sub["district_name"], sub["moisture_drying_rate"], sub["temp_c"], sub["et0_mm"]],
                    axis=-1,
                ),
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "Date: %{x|%Y-%m-%d}<br>"
                    "Moisture: %{y:.2f}%<br>"
                    "24h Δ: %{customdata[1]:+.2f}%<br>"
                    "Temp: %{customdata[2]:.1f} °C | ET₀: %{customdata[3]:.2f} mm"
                    "<extra>" + reason + "</extra>"
                ),
            )
        )

    fig.update_layout(
        title="Soil Moisture Anomaly Detection (Isolation Forest + Domain Rules)",
        xaxis_title="Date",
        yaxis_title="Soil Moisture (%)",
        height=440,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
        margin={"l": 40, "r": 20, "t": 65, "b": 40},
    )
    return out, fig


def compute_correlations(
    df: pd.DataFrame,
    max_lag: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame, go.Figure]:
    """Compute feature correlation matrix and day t -> t+k weather lag correlations."""
    ordered = df.sort_values(["district_id", "timestamp"]).copy()
    cols = [c for c in CORR_FEATURES if c in ordered.columns]
    corr_matrix = ordered[cols].corr(numeric_only=True).round(3)

    # Lag correlations: driver at day t vs response at day t+lag within each district
    grp = ordered.groupby("district_id", sort=False)
    drivers = ["rainfall_mm", "et0_mm"]
    targets = ["soil_moisture_pct", "moisture_drying_rate"]

    lag_rows: list[dict[str, object]] = []
    for driver in drivers:
        for target in targets:
            for lag in range(1, max_lag + 1):
                future_target = grp[target].shift(-lag)
                corr_val = ordered[driver].corr(future_target)
                lag_rows.append(
                    {
                        "driver_day_t": driver,
                        "target": target,
                        "lag_days": f"t+{lag}",
                        "pearson_r": round(float(corr_val), 4) if pd.notna(corr_val) else np.nan,
                    }
                )
    lag_corr_df = pd.DataFrame(lag_rows)

    heatmap_fig = px.imshow(
        corr_matrix,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto",
        title="Soil, Weather & Engineered Feature Correlations",
    )
    heatmap_fig.update_layout(height=540, margin={"l": 40, "r": 20, "t": 55, "b": 40})
    return corr_matrix, lag_corr_df, heatmap_fig


def decompose_moisture_series(
    df: pd.DataFrame,
    district_id: str,
    period: int = 30,
) -> go.Figure:
    """Run additive seasonal decomposition on a district's daily soil moisture."""
    sub = df[df["district_id"] == district_id].sort_values("timestamp").copy()
    if sub.empty:
        raise ValueError(f"No records found for district_id='{district_id}'.")

    district_name = str(sub["district_name"].iloc[0]) if "district_name" in sub.columns else district_id
    series = (
        sub.drop_duplicates(subset=["timestamp"])
        .set_index("timestamp")["soil_moisture_pct"]
        .asfreq("D")
        .interpolate(method="linear")
    )
    if len(series) < 2 * period:
        raise ValueError(
            f"Series for '{district_id}' has {len(series)} days; need at least {2 * period} for period={period}."
        )

    decomp = seasonal_decompose(series, model="additive", period=period)
    components = [
        ("Observed", decomp.observed, "#1f4e79"),
        ("Trend", decomp.trend, "#2ca02c"),
        ("Seasonal", decomp.seasonal, "#e67e22"),
        ("Residual", decomp.resid, "#d62728"),
    ]

    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.055,
        subplot_titles=[name for name, _, _ in components],
    )
    for row_idx, (name, comp_series, color) in enumerate(components, start=1):
        fig.add_trace(
            go.Scatter(
                x=comp_series.index,
                y=comp_series.values,
                mode="lines",
                name=name,
                line={"color": color, "width": 1.6},
            ),
            row=row_idx,
            col=1,
        )

    fig.update_layout(
        title=f"Additive Soil Moisture Decomposition — {district_name} (period={period} days)",
        height=640,
        showlegend=False,
        hovermode="x unified",
        margin={"l": 45, "r": 20, "t": 65, "b": 40},
    )
    fig.update_xaxes(title_text="Date", row=4, col=1)
    return fig


def _label_clusters(summary: pd.DataFrame) -> dict[int, str]:
    """Map numeric K-Means cluster IDs to agronomic regime names by centroid means."""
    # Higher score = wetter / lower evaporative demand
    scored = summary.assign(
        _wetness_index=summary["soil_moisture_pct"] - 1.5 * summary["et0_mm"]
    ).sort_values("_wetness_index")
    ordered_ids = list(scored["regime_cluster"])

    if len(ordered_ids) == 3:
        names = [
            "Fast-Draining / High Evaporation",
            "Balanced Regime",
            "High-Moisture / Low Drainage",
        ]
    elif len(ordered_ids) == 2:
        names = ["Fast-Draining / High Evaporation", "High-Moisture / Low Drainage"]
    else:
        names = [f"Regime {i + 1}" for i in range(len(ordered_ids))]
        names[0] = "Fast-Draining / High Evaporation"
        names[-1] = "High-Moisture / Low Drainage"

    return dict(zip(ordered_ids, names))


def cluster_soil_regimes(
    df: pd.DataFrame,
    n_clusters: int = 3,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, go.Figure]:
    """Cluster soil/weather behaviour regimes via StandardScaler, PCA(2), and K-Means."""
    out = df.copy().reset_index(drop=True)
    feat_cols = [c for c in CLUSTER_FEATURES if c in out.columns]
    x_raw = out[feat_cols].fillna(out[feat_cols].median())

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_raw)

    pca = PCA(n_components=2, random_state=random_state)
    coords = pca.fit_transform(x_scaled)

    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = kmeans.fit_predict(x_scaled)

    out["pca_1"] = np.round(coords[:, 0], 4)
    out["pca_2"] = np.round(coords[:, 1], 4)
    out["regime_cluster"] = labels.astype(int)

    raw_summary = (
        out.groupby("regime_cluster", as_index=False)[feat_cols]
        .mean()
        .round(3)
    )
    name_map = _label_clusters(raw_summary)
    out["regime_name"] = out["regime_cluster"].map(name_map)

    cluster_summary = (
        out.groupby(["regime_cluster", "regime_name"], as_index=False)
        .agg(
            count=("regime_cluster", "size"),
            **{col: (col, "mean") for col in feat_cols},
        )
    )
    cluster_summary["share_pct"] = (100.0 * cluster_summary["count"] / len(out)).round(2)
    ordered_summary_cols = ["regime_cluster", "regime_name", "count", "share_pct", *feat_cols]
    cluster_summary = (
        cluster_summary[ordered_summary_cols]
        .sort_values("soil_moisture_pct")
        .round(3)
        .reset_index(drop=True)
    )

    var_pct = pca.explained_variance_ratio_ * 100.0
    pca_fig = px.scatter(
        out,
        x="pca_1",
        y="pca_2",
        color="regime_name",
        opacity=0.55,
        hover_data=["district_name", "timestamp", "soil_moisture_pct", "et0_mm", "soil_ec_ds_m"],
        color_discrete_map={
            "Fast-Draining / High Evaporation": "#e67e22",
            "Balanced Regime": "#2ca02c",
            "High-Moisture / Low Drainage": "#1f77b4",
        },
        labels={
            "pca_1": f"PC1 ({var_pct[0]:.1f}% var)",
            "pca_2": f"PC2 ({var_pct[1]:.1f}% var)",
            "regime_name": "Soil Regime",
        },
        title="Soil Behaviour Regimes (PCA 2D + K-Means Clustering)",
    )
    pca_fig.update_traces(marker={"size": 4.5})
    pca_fig.update_layout(height=470, margin={"l": 40, "r": 20, "t": 55, "b": 40})
    return out, cluster_summary, pca_fig


def main() -> None:
    """Smoke-test all Phase 3 EDA functions on the processed Western UP dataset."""
    df = load_processed_data(PROCESSED_PATH)
    print(f"Loaded {len(df)} rows across {df['district_id'].nunique()} districts.")

    anom_df, anom_fig = detect_anomalies(df)
    print("\n=== 1. ANOMALY COUNTS ===")
    print(anom_df["anomaly_reason"].value_counts().to_string())
    print(f"Total flagged anomalies: {int(anom_df['is_anomaly'].sum())} | Plotly traces: {len(anom_fig.data)}")

    corr_df, lag_df, heatmap_fig = compute_correlations(df)
    print("\n=== 2. LAG CORRELATIONS (day t -> t+k) ===")
    print(lag_df.to_string(index=False))
    print(f"Correlation matrix shape: {corr_df.shape} | Heatmap traces: {len(heatmap_fig.data)}")

    decomp_fig = decompose_moisture_series(df, district_id="up_meerut", period=30)
    print(f"\n=== 3. SEASONAL DECOMPOSITION (up_meerut) ===")
    print(f"Decomposition traces (Observed/Trend/Seasonal/Residual): {len(decomp_fig.data)}")

    _, cluster_summary, pca_fig = cluster_soil_regimes(df, n_clusters=3)
    print("\n=== 4. SOIL REGIME CLUSTER SUMMARY ===")
    print(cluster_summary.to_string(index=False))
    print(f"PCA scatter traces: {len(pca_fig.data)}")


if __name__ == "__main__":
    main()
