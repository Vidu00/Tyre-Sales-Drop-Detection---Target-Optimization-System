import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="Forecast — Tyre", layout="wide")
st.title("📈 Sales Forecast — Next 3 Months")

if "region_model" not in st.session_state:
    st.warning("Please start from the main page (app.py).")
    st.stop()

from utils.feature_engineering import create_features, encode_region, encode_sku, REGION_FEATURES, SKU_FEATURES
from utils.forecasting import forecast_next_months
from utils.data_loader import get_top_skus

region_monthly = st.session_state["region_monthly"]
sku_monthly    = st.session_state["sku_monthly"]
region_model   = st.session_state["region_model"]
region_scaler  = st.session_state["region_scaler"]
sku_model      = st.session_state["sku_model"]
sku_scaler     = st.session_state["sku_scaler"]
metadata       = st.session_state["metadata"]
df_raw         = st.session_state["df_raw"]

reg_use_scaled = metadata["region"]["use_scaled"]
sku_use_scaled = metadata["sku"]["use_scaled"]

COLORS = ["#2196F3","#4CAF50","#FF5722","#9C27B0","#FF9800"]


@st.cache_data(show_spinner=False)
def get_region_forecasts(_model, _scaler, use_scaled):
    rm, le = encode_region(region_monthly)
    feat_df = create_features(rm, group_cols=["region"])
    return forecast_next_months(
        _model, feat_df, ["region"], REGION_FEATURES,
        n_months=3, use_scaled=use_scaled,
        scaler=_scaler if use_scaled else None,
    )


@st.cache_data(show_spinner=False)
def get_sku_forecasts(_model, _scaler, use_scaled, top_skus):
    sm, *_ = encode_sku(sku_monthly)
    feat_df = create_features(sm, group_cols=["sku_id", "region"])
    feat_top = feat_df[feat_df["sku_id"].isin(top_skus)]
    return forecast_next_months(
        _model, feat_top, ["sku_id", "region"], SKU_FEATURES,
        n_months=3, use_scaled=use_scaled,
        scaler=_scaler if use_scaled else None,
    )


@st.cache_data(show_spinner=False)
def get_all_sku_forecasts(_model, _scaler, use_scaled):
    sm, *_ = encode_sku(sku_monthly)
    feat_df = create_features(sm, group_cols=["sku_id", "region"])
    return forecast_next_months(
        _model, feat_df, ["sku_id", "region"], SKU_FEATURES,
        n_months=3, use_scaled=use_scaled,
        scaler=_scaler if use_scaled else None,
    )


with st.spinner("Generating forecasts …"):
    region_forecasts = get_region_forecasts(region_model, region_scaler, reg_use_scaled)
    top_skus = get_top_skus(df_raw, 20)
    sku_forecasts = get_sku_forecasts(sku_model, sku_scaler, sku_use_scaled, tuple(top_skus))

mat_map = df_raw.groupby("sku_id")["material_group"].first().reset_index()
sku_forecasts = sku_forecasts.merge(mat_map, on="sku_id", how="left")

# ── Month selector ────────────────────────────────────────────────────────────
months_available = sorted(region_forecasts["forecast_month"].unique())
selected_month = st.radio(
    "Select forecast month",
    months_available,
    format_func=lambda x: f"Month +{x}  ({region_forecasts[region_forecasts['forecast_month']==x]['forecast_date'].iloc[0].strftime('%B %Y')})",
    horizontal=True,
)

st.markdown("---")

# ── Region forecasts ──────────────────────────────────────────────────────────
st.subheader("Region-level forecasts")

reg_month = region_forecasts[region_forecasts["forecast_month"] == selected_month].copy()
last_targets = region_monthly.groupby("region")["target_quantity"].last().reset_index()
last_targets.columns = ["region", "last_manual_target"]
reg_month = reg_month.merge(last_targets, on="region", how="left")

cols = st.columns(len(reg_month))
for col, (_, row) in zip(cols, reg_month.iterrows()):
    delta = int(row["predicted_sales"] - row["last_month_actual"])
    col.metric(row["region"], f"{int(row['predicted_sales']):,}", delta=f"{delta:+,} vs last month")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

x = np.arange(len(reg_month))
w = 0.28
axes[0].bar(x - w, reg_month["last_month_actual"],  w, label="Last actual",    color="steelblue", alpha=0.85)
axes[0].bar(x,     reg_month["predicted_sales"],    w, label="Predicted",      color="tomato",    alpha=0.85)
axes[0].bar(x + w, reg_month["last_manual_target"], w, label="Manual target",  color="orange",    alpha=0.85)
axes[0].set_xticks(x)
axes[0].set_xticklabels(reg_month["region"])
axes[0].set_title(f"Region forecast — {reg_month['forecast_date'].iloc[0].strftime('%B %Y')}", fontweight="bold")
axes[0].set_ylabel("Sales quantity")
axes[0].legend()
axes[0].grid(True, alpha=0.3, axis="y")

for i, region in enumerate(sorted(region_monthly["region"].unique())):
    hist   = region_monthly[region_monthly["region"] == region].sort_values("date")
    future = region_forecasts[region_forecasts["region"] == region].sort_values("forecast_month")
    axes[1].plot(hist["date"].values[-12:], hist["sales_quantity"].values[-12:],
                 color=COLORS[i % len(COLORS)], linewidth=1.5, label=region)
    axes[1].plot(
        [hist["date"].values[-1]] + list(future["forecast_date"]),
        [hist["sales_quantity"].values[-1]] + list(future["predicted_sales"]),
        color=COLORS[i % len(COLORS)], linewidth=1.5, linestyle="--", marker="o", markersize=4,
    )

axes[1].axvline(x=region_monthly["date"].max(), color="gray", linestyle=":", linewidth=1.5, label="Forecast start")
axes[1].set_title("Historical (solid) + 3-month forecast (dashed)", fontweight="bold")
axes[1].set_ylabel("Sales quantity")
axes[1].legend(fontsize=8)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
st.pyplot(fig)
plt.close()

display_reg = reg_month[["region","forecast_date","predicted_sales","last_month_actual","rolling_mean_3m","same_month_last_year","last_manual_target"]].copy()
display_reg.columns = ["Region","Forecast date","Predicted sales","Last actual","3M rolling avg","Same month LY","Manual target"]
display_reg["Forecast date"] = display_reg["Forecast date"].dt.strftime("%b %Y")
st.dataframe(display_reg.style.format({
    "Predicted sales": "{:,.0f}", "Last actual": "{:,.0f}",
    "3M rolling avg": "{:,.0f}", "Same month LY": "{:,.0f}", "Manual target": "{:,.0f}",
}), use_container_width=True)

st.markdown("---")

# ── SKU forecasts ─────────────────────────────────────────────────────────────
# Filter to the selected month first, then apply material/region filters
sku_month_all = sku_forecasts[sku_forecasts["forecast_month"] == selected_month].copy()

st.subheader(f"SKU-level forecasts — top 20 SKUs by predicted sales (month +{selected_month})")
st.caption(
    "Showing the top 20 SKU-region combinations ranked by predicted sales for the selected month. "
    "Use the filters below to narrow by material group or region."
)

col_f1, col_f2 = st.columns(2)
mat_options = ["All"] + sorted(sku_month_all["material_group"].dropna().unique())
reg_options = ["All"] + sorted(sku_month_all["region"].unique())
sel_mat = col_f1.selectbox("Filter by material group", mat_options)
sel_reg = col_f2.selectbox("Filter by region", reg_options)

sku_month_filtered = sku_month_all.copy()
if sel_mat != "All":
    sku_month_filtered = sku_month_filtered[sku_month_filtered["material_group"] == sel_mat]
if sel_reg != "All":
    sku_month_filtered = sku_month_filtered[sku_month_filtered["region"] == sel_reg]

# Sort by predicted sales descending, then take top 20 rows
sku_month_filtered = (
    sku_month_filtered
    .sort_values("predicted_sales", ascending=False)
    .head(20)
    .reset_index(drop=True)
)

display_sku = sku_month_filtered[[
    "sku_id", "material_group", "region",
    "forecast_date", "predicted_sales", "last_month_actual", "rolling_mean_3m"
]].copy()
display_sku.columns = ["SKU ID", "Material group", "Region", "Forecast date", "Predicted sales", "Last actual", "3M rolling avg"]
display_sku["Forecast date"] = display_sku["Forecast date"].dt.strftime("%b %Y")

st.dataframe(display_sku.style.format({
    "Predicted sales": "{:,.0f}", "Last actual": "{:,.0f}", "3M rolling avg": "{:,.0f}",
}), use_container_width=True)

st.caption(f"Showing {len(display_sku)} of {len(sku_month_all)} total SKU-region combinations for this month.")

# Top 10 bar chart
fig2, ax = plt.subplots(figsize=(12, 5))
# Aggregate across regions to get true top 10 SKUs by total predicted sales
agg = (
    sku_forecasts[sku_forecasts["forecast_month"] == selected_month]
    .groupby("sku_id")["predicted_sales"]
    .sum()
    .nlargest(10)
)
ax.barh(agg.index, agg.values, color=COLORS[:10], alpha=0.85)
ax.set_title(f"Top 10 SKUs by total predicted sales across all regions — month +{selected_month}", fontweight="bold")
ax.set_xlabel("Predicted sales quantity (all regions combined)")
ax.grid(True, alpha=0.3, axis="x")
for i, v in enumerate(agg.values):
    ax.text(v + agg.max() * 0.01, i, f"{v:,.0f}", va="center", fontsize=9)
plt.tight_layout()
st.pyplot(fig2)
plt.close()

st.markdown("---")

# ── Download section ──────────────────────────────────────────────────────────
st.subheader("Download forecasts")

col_d1, col_d2 = st.columns(2)

reg_csv = region_forecasts.copy()
reg_csv["forecast_date"] = reg_csv["forecast_date"].dt.strftime("%Y-%m")
col_d1.download_button(
    "⬇️ Download region forecasts (CSV)",
    data=reg_csv.to_csv(index=False),
    file_name="tyre_region_forecasts.csv",
    mime="text/csv",
)

if col_d2.button("⬇️ Download ALL SKU forecasts (CSV)"):
    with st.spinner("Generating full SKU forecasts …"):
        all_sku = get_all_sku_forecasts(sku_model, sku_scaler, sku_use_scaled)
        all_sku = all_sku.merge(mat_map, on="sku_id", how="left")
        all_sku["forecast_date"] = all_sku["forecast_date"].dt.strftime("%Y-%m")
        st.download_button(
            "Click to download",
            data=all_sku.to_csv(index=False),
            file_name="tyre_all_sku_forecasts.csv",
            mime="text/csv",
        )