import streamlit as st

st.set_page_config(
    page_title="Tyre Sales Forecasting",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

import pickle, json
from pathlib import Path
import pandas as pd
from utils.data_loader import load_raw_data, build_region_monthly, build_sku_monthly

MODELS_DIR = Path(__file__).parent / "models"


@st.cache_resource(show_spinner=False)
def load_models():
    with open(MODELS_DIR / "region_model.pkl", "rb") as f:
        region_model = pickle.load(f)
    with open(MODELS_DIR / "region_scaler.pkl", "rb") as f:
        region_scaler = pickle.load(f)
    with open(MODELS_DIR / "sku_model.pkl", "rb") as f:
        sku_model = pickle.load(f)
    with open(MODELS_DIR / "sku_scaler.pkl", "rb") as f:
        sku_scaler = pickle.load(f)
    with open(MODELS_DIR / "metadata.json", "r") as f:
        metadata = json.load(f)
    return region_model, region_scaler, sku_model, sku_scaler, metadata


# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🚗 Tyre Sales Forecasting")
    st.markdown("---")

    # Dataset upload
    st.subheader("Dataset")
    uploaded = st.file_uploader("Upload CSV (optional)", type="csv", help="Leave empty to use the default dataset")
    if uploaded:
        st.success("Using uploaded dataset")
    else:
        st.info("Using default dataset")

    st.markdown("---")
    st.subheader("Global Filters")

# Load data
with st.spinner("Loading data …"):
    df_raw = load_raw_data(uploaded)
    region_monthly = build_region_monthly(df_raw)
    sku_monthly    = build_sku_monthly(df_raw)

# Global filters in sidebar (continued)
with st.sidebar:
    all_regions = sorted(df_raw["region"].unique())
    selected_regions = st.multiselect("Region", all_regions, default=all_regions)

    all_materials = sorted(df_raw["material_group"].unique())
    selected_materials = st.multiselect("Material group", all_materials, default=all_materials)

    all_channels = sorted(df_raw["channel"].unique())
    selected_channels = st.multiselect("Channel", all_channels, default=all_channels)

    date_min = df_raw["date"].min().date()
    date_max = df_raw["date"].max().date()
    date_range = st.date_input("Date range", value=(date_min, date_max), min_value=date_min, max_value=date_max)

    st.markdown("---")
    st.caption(f"Data: {df_raw['date'].min().strftime('%b %Y')} – {df_raw['date'].max().strftime('%b %Y')}")
    st.caption(f"Records: {len(df_raw):,}")

# Apply filters
if len(date_range) == 2:
    start_date, end_date = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
else:
    start_date, end_date = pd.Timestamp(date_min), pd.Timestamp(date_max)

df_filtered = df_raw[
    df_raw["region"].isin(selected_regions) &
    df_raw["material_group"].isin(selected_materials) &
    df_raw["channel"].isin(selected_channels) &
    (df_raw["date"] >= start_date) &
    (df_raw["date"] <= end_date)
].copy()

region_monthly_filtered = build_region_monthly(df_filtered) if len(df_filtered) > 0 else region_monthly
sku_monthly_filtered    = build_sku_monthly(df_filtered) if len(df_filtered) > 0 else sku_monthly

# Load models
region_model, region_scaler, sku_model, sku_scaler, metadata = load_models()

# Store in session state so pages can access
st.session_state["df_raw"]              = df_raw
st.session_state["df_filtered"]         = df_filtered
st.session_state["region_monthly"]      = region_monthly
st.session_state["sku_monthly"]         = sku_monthly
st.session_state["region_monthly_f"]    = region_monthly_filtered
st.session_state["sku_monthly_f"]       = sku_monthly_filtered
st.session_state["region_model"]        = region_model
st.session_state["region_scaler"]       = region_scaler
st.session_state["sku_model"]           = sku_model
st.session_state["sku_scaler"]          = sku_scaler
st.session_state["metadata"]            = metadata
st.session_state["selected_regions"]    = selected_regions
st.session_state["selected_materials"]  = selected_materials

# ── Landing page ─────────────────────────────────────────────────────────────
st.title("🚗 Tyre Sales Forecasting System")
st.markdown(
    "Use the **sidebar** to navigate between pages and apply global filters. "
    "All pages reflect your selected region, material group, channel, and date range."
)

col1, col2, col3, col4 = st.columns(4)
total_sales   = int(df_filtered["sales_quantity"].sum())
total_target  = int(df_filtered["target_quantity"].sum())
attainment    = total_sales / total_target * 100 if total_target else 0
reg_mape      = metadata["region"]["best_metrics"]["Test MAPE"]
sku_mape      = metadata["sku"]["best_metrics"]["Test MAPE"]

col1.metric("Total Sales (filtered)", f"{total_sales:,}")
col2.metric("Target Attainment", f"{attainment:.1f}%")
col3.metric("Region Model MAPE", f"{reg_mape:.2f}%")
col4.metric("Best Region Model", metadata["region"]["best_name"])

st.markdown("---")
st.markdown("""
**Pages available:**
- 📊 **EDA** — Exploratory data analysis  
- 🤖 **Model Comparison** — All 9 models benchmarked  
- 📈 **Forecast** — 3-month regional and SKU forecasts  
- 🎯 **Target Optimisation** — ML-driven targets with adjustable buffer  
- ⚠️ **Early Warning** — Three-signal drop detection with configurable thresholds  
""")
