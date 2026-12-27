"""Streamlit dashboard for Soil Behaviour Intelligence & Adaptive Irrigation Risk."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import yaml

from src.eda_engine import (
    cluster_soil_regimes,
    compute_correlations,
    decompose_moisture_series,
    detect_anomalies,
)
from src.risk_predictor import explain_prediction, load_artifacts, predict_risk
from src.simulator import replay_stream, run_what_if

PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "regions.yaml"
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "soil_weather_features.csv"
METRICS_PATH = PROJECT_ROOT / "models" / "model_metrics.json"

RISK_COLORS = {
    "Under-Irrigation": "#d62728",
    "Optimal": "#2ca02c",
    "Over-Irrigation": "#1f77b4",
    "Salinity/Alkalinity": "#9467bd",
}

CGWB_BADGES = {
    "Safe": ("#2ca02c", "Low extraction stress"),
    "Semi-Critical": ("#f1c40f", "Moderate extraction stress"),
    "Critical": ("#e67e22", "High extraction stress — monitor tubewell pumping"),
    "Over-Exploited": ("#d62728", "Severe extraction stress — prioritize water saving"),
}

st.set_page_config(
    page_title="Soil Behaviour Intelligence & Adaptive Irrigation",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def load_region_yaml(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@st.cache_data
def load_processed_dataset(path: str, mtime: float) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["timestamp"])
    return df.sort_values(["district_id", "timestamp"]).reset_index(drop=True)


@st.cache_data
def load_metrics_json(path: str, mtime: float) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_resource
def get_model_bundle() -> tuple[Any, dict[str, Any]]:
    return load_artifacts()


@st.cache_data
def get_eda_outputs(df: pd.DataFrame, district_id: str) -> dict[str, Any]:
    anom_df, anom_fig = detect_anomalies(df)
    corr_df, lag_df, heatmap_fig = compute_correlations(df)
    decomp_fig = decompose_moisture_series(df, district_id=district_id, period=30)
    _, cluster_summary, pca_fig = cluster_soil_regimes(df, n_clusters=3)
    return {
        "anom_df": anom_df,
        "anom_fig": anom_fig,
        "corr_df": corr_df,
        "lag_df": lag_df,
        "heatmap_fig": heatmap_fig,
        "decomp_fig": decomp_fig,
        "cluster_summary": cluster_summary,
        "pca_fig": pca_fig,
    }


def _extract_probs(pred_dict: dict[str, Any]) -> dict[str, float]:
    return {
        "Under-Irrigation": float(pred_dict.get("prob_under_irrigation", 0.0)),
        "Optimal": float(pred_dict.get("prob_optimal", 0.0)),
        "Over-Irrigation": float(pred_dict.get("prob_over_irrigation", 0.0)),
        "Salinity/Alkalinity": float(pred_dict.get("prob_salinity_alkalinity", 0.0)),
    }


def _render_risk_alert(label: str, confidence: float, is_glitch: bool) -> None:
    if is_glitch:
        st.error(
            "**Sensor Anomaly Detected:** Sudden single-day moisture drop injected "
            "(`Δ < -6.0%/day`). Verify field sensor before triggering automated irrigation."
        )
    if label == "Optimal":
        st.success(f"**Active Status: Optimal** ({confidence * 100:.1f}% confidence) — Hold irrigation.")
    elif label == "Under-Irrigation":
        st.error(f"**Active Alert: Under-Irrigation Risk** ({confidence * 100:.1f}% confidence) — Plan irrigation promptly.")
    elif label == "Over-Irrigation":
        st.warning(f"**Active Alert: Over-Irrigation / Leaching Risk** ({confidence * 100:.1f}% confidence) — Pause irrigation to prevent nutrient loss.")
    else:
        st.warning(f"**Active Alert: Salinity / Alkalinity Risk** ({confidence * 100:.1f}% confidence) — Assess water EC and consider leaching / gypsum advisory.")


# --- Prerequisite Guard ---
for req_path, hint in [
    (CONFIG_PATH, "configs/regions.yaml"),
    (DATA_PATH, "python src/preprocessing.py"),
    (METRICS_PATH, "python src/model_train.py"),
]:
    if not req_path.exists():
        st.error(f"Required file missing: `{req_path}`. Run `{hint}` first.")
        st.stop()

cfg = load_region_yaml(str(CONFIG_PATH))
full_df = load_processed_dataset(str(DATA_PATH), DATA_PATH.stat().st_mtime)
metrics_data = load_metrics_json(str(METRICS_PATH), METRICS_PATH.stat().st_mtime)
_, feature_meta = get_model_bundle()

# --- Sidebar Controls ---
with st.sidebar:
    st.title("Controls")
    region_keys = list(cfg["regions"].keys())
    default_region_idx = region_keys.index(cfg["active_region"]) if cfg["active_region"] in region_keys else 0
    selected_region = st.selectbox(
        "Region",
        region_keys,
        index=default_region_idx,
        format_func=lambda k: cfg["regions"][k]["name"],
    )
    region_cfg = cfg["regions"][selected_region]
    districts = region_cfg["districts"]
    district_by_id = {d["id"]: d for d in districts}

    crop_options = ["All Crops"] + sorted(full_df["crop_type"].unique().tolist())
    selected_crop = st.selectbox("Crop Filter", crop_options)

    filtered_districts = districts
    if selected_crop != "All Crops":
        valid_ids = set(full_df.loc[full_df["crop_type"] == selected_crop, "district_id"].unique())
        filtered_districts = [d for d in districts if d["id"] in valid_ids] or districts

    selected_district_id = st.selectbox(
        "District",
        [d["id"] for d in filtered_districts],
        format_func=lambda did: district_by_id[did]["name"],
    )
    dist_meta = district_by_id[selected_district_id]

    st.divider()
    st.subheader("CGWB Groundwater Stress")
    badge_color, badge_note = CGWB_BADGES.get(dist_meta["cgwb_status"], ("#7f8c8d", ""))
    st.markdown(
        f"<div style='padding:10px 12px;border-radius:8px;border-left:5px solid {badge_color};"
        f"background:rgba(128,128,128,0.10);'>"
        f"<b>{dist_meta['name']}</b><br>"
        f"Status: <span style='color:{badge_color};font-weight:700;'>{dist_meta['cgwb_status']}</span><br>"
        f"Extraction: <b>{dist_meta.get('extraction_pct', 'N/A')}%</b><br>"
        f"<small>{badge_note}</small></div>",
        unsafe_allow_html=True,
    )
    st.caption(f"Dominant crops: {', '.join(c.title() for c in dist_meta.get('dominant_crops', []))}")

# --- Prepare District Subset ---
region_df = full_df[full_df["region_id"] == selected_region].copy() if "region_id" in full_df.columns else full_df.copy()
if selected_crop != "All Crops":
    eda_df = region_df[region_df["crop_type"] == selected_crop].copy()
else:
    eda_df = region_df.copy()

district_df = region_df[region_df["district_id"] == selected_district_id].sort_values("timestamp").reset_index(drop=True)
if district_df.empty:
    st.warning("No records found for the selected district/region.")
    st.stop()

st.title("Soil Behaviour Intelligence & Adaptive Irrigation")
st.caption(
    f"{region_cfg['name']} ({region_cfg['agro_zone']}) · Active District: **{dist_meta['name']}** · "
    f"Best ML Model: **{metrics_data['best_model']}** (Macro F1: "
    f"`{metrics_data['models'][metrics_data['best_model']]['macro_f1']:.4f}`)"
)

tab_overview, tab_eda, tab_xai, tab_sim = st.tabs([
    "Overview & Live Replay",
    "Intelligent EDA",
    "Risk Prediction & XAI",
    "What-If Simulator",
])

# --- Tab 1: Overview & Live Replay ---
with tab_overview:
    ctrl1, ctrl2 = st.columns([3, 1])
    replay_step = ctrl1.slider(
        "Live Replay Day Index",
        min_value=1,
        max_value=len(district_df),
        value=len(district_df),
        help="Slide backward/forward to replay daily field conditions chronologically.",
    )
    inject_anom = ctrl2.toggle("Inject Synthetic Anomaly", value=False)

    history_df, current_row = replay_stream(
        district_df,
        index=replay_step - 1,
        inject_anomaly=inject_anom,
    )
    live_pred = predict_risk(current_row).iloc[0].to_dict()
    is_glitch = float(current_row["moisture_drying_rate"]) < -6.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Soil Moisture",
        f"{current_row['soil_moisture_pct']:.2f}%",
        delta=f"{current_row['moisture_drying_rate']:+.2f}% / 24h",
    )
    k2.metric("Temperature", f"{current_row['temp_c']:.1f} °C")
    k3.metric("Reference ET₀", f"{current_row['et0_mm']:.2f} mm/day")
    k4.metric(
        "Active Risk Label",
        live_pred["predicted_label"],
        delta=f"{live_pred['confidence'] * 100:.1f}% confidence",
        delta_color="off",
    )

    _render_risk_alert(live_pred["predicted_label"], float(live_pred["confidence"]), is_glitch)

    # Display recent window (up to 120 days) so trends stay crisp and readable
    plot_df = history_df.tail(120)
    dual_fig = make_subplots(specs=[[{"secondary_y": True}]])
    dual_fig.add_trace(
        go.Bar(
            x=plot_df["timestamp"],
            y=plot_df["rainfall_mm"],
            name="Rainfall (mm)",
            marker_color="rgba(52, 152, 219, 0.45)",
        ),
        secondary_y=True,
    )
    dual_fig.add_trace(
        go.Scatter(
            x=plot_df["timestamp"],
            y=plot_df["et0_mm"],
            name="ET₀ (mm/day)",
            line={"color": "#e67e22", "dash": "dash", "width": 1.8},
        ),
        secondary_y=True,
    )
    dual_fig.add_trace(
        go.Scatter(
            x=plot_df["timestamp"],
            y=plot_df["soil_moisture_pct"],
            name="Soil Moisture (%)",
            line={"color": "#1f4e79", "width": 2.5},
        ),
        secondary_y=False,
    )
    if is_glitch:
        dual_fig.add_trace(
            go.Scatter(
                x=[current_row["timestamp"]],
                y=[current_row["soil_moisture_pct"]],
                mode="markers",
                name="Injected Anomaly",
                marker={"color": "#d62728", "size": 12, "symbol": "x"},
            ),
            secondary_y=False,
        )

    dual_fig.update_yaxes(title_text="Soil Moisture (%)", secondary_y=False)
    dual_fig.update_yaxes(title_text="Rainfall / ET₀ (mm)", secondary_y=True, showgrid=False)
    dual_fig.update_layout(
        title=(
            f"{dist_meta['name']} — Soil Moisture vs Rainfall / ET₀ "
            f"(up to {current_row['timestamp'].strftime('%Y-%m-%d')}, Crop: {current_row['crop_type'].title()})"
        ),
        height=430,
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
    )
    st.plotly_chart(dual_fig, width="stretch")

# --- Tab 2: Intelligent EDA ---
with tab_eda:
    if eda_df.empty or selected_district_id not in set(eda_df["district_id"]):
        eda_source = region_df
    else:
        eda_source = eda_df

    eda = get_eda_outputs(eda_source, selected_district_id)
    anom_df = eda["anom_df"]
    flagged = anom_df[anom_df["is_anomaly"]].sort_values("timestamp", ascending=False)

    st.subheader("1. Anomaly Detection (Isolation Forest + Domain Rules)")
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Total Flagged", int(anom_df["is_anomaly"].sum()))
    a2.metric("Stuck Readings", int((anom_df["anomaly_reason"] == "Stuck Reading").sum()))
    a3.metric("Sudden Drops", int((anom_df["anomaly_reason"] == "Sudden Moisture Drop").sum()))
    a4.metric("IF Outliers", int((anom_df["anomaly_reason"] == "Statistical Outlier (IF)").sum()))
    st.plotly_chart(eda["anom_fig"], width="stretch")
    with st.expander(f"View Flagged Anomaly Records ({len(flagged)} rows)"):
        st.dataframe(
            flagged[[
                "timestamp", "district_name", "soil_moisture_pct",
                "moisture_drying_rate", "temp_c", "et0_mm", "anomaly_reason",
            ]].head(200),
            width="stretch",
            hide_index=True,
        )

    st.divider()
    st.subheader("2. Correlation Matrix & Weather Lag Effects")
    c_left, c_right = st.columns([3, 2])
    with c_left:
        st.plotly_chart(eda["heatmap_fig"], width="stretch")
    with c_right:
        st.markdown("**Lag Correlations (day `t` → `t+1..t+3`)**")
        st.dataframe(eda["lag_df"], width="stretch", hide_index=True)

    st.divider()
    st.subheader(f"3. Seasonal Moisture Decomposition — {dist_meta['name']}")
    st.plotly_chart(eda["decomp_fig"], width="stretch")

    st.divider()
    st.subheader("4. PCA + K-Means Soil Behaviour Regimes")
    st.plotly_chart(eda["pca_fig"], width="stretch")
    st.dataframe(eda["cluster_summary"], width="stretch", hide_index=True)

# --- Tab 3: Risk Prediction & XAI ---
with tab_xai:
    explanation_bundle = explain_prediction(current_row, top_k=4)
    st.subheader(f"Current Row Explanation — {dist_meta['name']} ({current_row['timestamp'].strftime('%Y-%m-%d')})")
    st.info(f"**Plain-English XAI:** {explanation_bundle['explanation']}")

    p_col, s_col = st.columns(2)
    with p_col:
        probs = _extract_probs(live_pred)
        prob_fig = go.Figure(
            go.Bar(
                x=list(probs.keys()),
                y=[v * 100.0 for v in probs.values()],
                marker_color=[RISK_COLORS[k] for k in probs],
                text=[f"{v * 100:.1f}%" for v in probs.values()],
                textposition="outside",
            )
        )
        prob_fig.update_layout(
            title="Multi-Class Risk Probabilities",
            yaxis_title="Probability (%)",
            yaxis_range=[0, 112],
            height=380,
        )
        st.plotly_chart(prob_fig, width="stretch")

    with s_col:
        shap_items = explanation_bundle["top_positive_features"] + explanation_bundle["top_negative_features"]
        shap_items = sorted(shap_items, key=lambda item: item["shap_value"])
        if shap_items:
            shap_fig = go.Figure(
                go.Bar(
                    x=[i["shap_value"] for i in shap_items],
                    y=[f"{i['feature']} ({i['value']:.2f})" for i in shap_items],
                    orientation="h",
                    marker_color=["#d62728" if i["shap_value"] > 0 else "#1f77b4" for i in shap_items],
                )
            )
            shap_fig.update_layout(
                title=f"SHAP Feature Impact — {explanation_bundle['predicted_label']}",
                xaxis_title="SHAP Value (log-odds impact)",
                height=380,
            )
            st.plotly_chart(shap_fig, width="stretch")
        else:
            st.write("No non-zero SHAP contributions found for this row.")

    st.divider()
    st.subheader("Model Benchmark Comparison (Time-Ordered 80/20 Split)")
    bench_rows = [
        {
            "Model": name,
            "Accuracy": info["accuracy"],
            "Macro F1": info["macro_f1"],
            "Selected": "Best" if name == metrics_data["best_model"] else "",
        }
        for name, info in metrics_data["models"].items()
    ]
    st.dataframe(pd.DataFrame(bench_rows), width="stretch", hide_index=True)

# --- Tab 4: What-If Simulator ---
with tab_sim:
    st.subheader(f"Scenario Sandbox — {dist_meta['name']} ({current_row['timestamp'].strftime('%Y-%m-%d')})")
    s1, s2, s3, s4 = st.columns(4)
    rain_delta = s1.slider("Rainfall Shock (mm)", -15.0, 50.0, 0.0, step=1.0)
    temp_delta = s2.slider("Temperature Spike (°C)", -6.0, 10.0, 0.0, step=0.5)
    moist_delta = s3.slider("Soil Moisture Delta (%)", -15.0, 15.0, 0.0, step=0.5)
    zero_till = s4.toggle("Zero-Tillage Wheat (-22% ET₀)", value=False)

    sim_result = run_what_if(
        base_row=current_row,
        rainfall_delta=rain_delta,
        temp_delta=temp_delta,
        soil_moisture_delta=moist_delta,
        zero_tillage_enabled=zero_till,
    )
    b_pred = sim_result["baseline_pred"]
    s_pred = sim_result["simulated_pred"]
    b_row = sim_result["baseline_row"]
    s_row = sim_result["simulated_row"]

    m1, m2, m3 = st.columns(3)
    m1.metric(
        "Baseline Prediction",
        b_pred["predicted_label"],
        delta=f"{b_pred['confidence'] * 100:.1f}% confidence",
        delta_color="off",
    )
    m2.metric(
        "Simulated Prediction",
        s_pred["predicted_label"],
        delta=f"{s_pred['confidence'] * 100:.1f}% confidence",
        delta_color="off",
    )
    m3.metric(
        "Estimated Water Saved",
        f"{sim_result['estimated_water_saved_pct']:.1f}%",
        delta="this cycle vs. fixed schedule",
        delta_color="normal",
    )

    b_probs = _extract_probs(b_pred)
    s_probs = _extract_probs(s_pred)
    comp_fig = go.Figure(
        data=[
            go.Bar(
                name="Baseline",
                x=list(b_probs.keys()),
                y=[v * 100.0 for v in b_probs.values()],
                marker_color="#7f8c8d",
            ),
            go.Bar(
                name="Simulated",
                x=list(s_probs.keys()),
                y=[v * 100.0 for v in s_probs.values()],
                marker_color="#2ca02c",
            ),
        ]
    )
    comp_fig.update_layout(
        barmode="group",
        title="Baseline vs. Simulated Risk Probability Shift",
        yaxis_title="Probability (%)",
        yaxis_range=[0, 110],
        height=390,
    )
    st.plotly_chart(comp_fig, width="stretch")

    delta_cols = ["rainfall_mm", "temp_c", "et0_mm", "soil_moisture_pct", "water_balance_3d"]
    delta_table = pd.DataFrame(
        [
            {
                "Feature": col,
                "Baseline": round(float(b_row[col]), 2),
                "Simulated": round(float(s_row[col]), 2),
                "Change": round(float(s_row[col]) - float(b_row[col]), 2),
            }
            for col in delta_cols
        ]
    )
    st.dataframe(delta_table, width="stretch", hide_index=True)
