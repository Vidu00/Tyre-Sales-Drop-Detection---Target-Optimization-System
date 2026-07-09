import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="Target Optimisation — Tyre", layout="wide")
st.title("🎯 Target Optimisation")

if "region_model" not in st.session_state:
    st.warning("Please start from the main page (app.py).")
    st.stop()

from utils.feature_engineering import create_features, encode_region, encode_sku, REGION_FEATURES, SKU_FEATURES
from utils.forecasting import forecast_next_months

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
def get_forecasts(_reg_model, _reg_scaler, reg_scaled, _sku_model, _sku_scaler, sku_scaled):
    rm, le = encode_region(region_monthly)
    reg_feat = create_features(rm, group_cols=["region"])
    reg_fc = forecast_next_months(_reg_model, reg_feat, ["region"], REGION_FEATURES,
                                   n_months=3, use_scaled=reg_scaled,
                                   scaler=_reg_scaler if reg_scaled else None)

    sm, *_ = encode_sku(sku_monthly)
    sku_feat = create_features(sm, group_cols=["sku_id", "region"])
    sku_fc = forecast_next_months(_sku_model, sku_feat, ["sku_id", "region"], SKU_FEATURES,
                                   n_months=3, use_scaled=sku_scaled,
                                   scaler=_sku_scaler if sku_scaled else None)
    return reg_fc, sku_fc


def recommend(pct):
    if pct < -15:   return "🔴 Significantly reduce target"
    elif pct < -5:  return "🟠 Reduce target"
    elif pct < 5:   return "🟢 Target is well-calibrated"
    elif pct < 15:  return "🔵 Consider increasing target"
    else:           return "⚡ Significantly increase target"


with st.spinner("Loading forecasts …"):
    reg_fc, sku_fc = get_forecasts(
        region_model, region_scaler, reg_use_scaled,
        sku_model, sku_scaler, sku_use_scaled,
    )

# ── Buffer slider ─────────────────────────────────────────────────────────────
st.subheader("Buffer configuration")
buffer_pct = st.slider(
    "Target buffer above predicted sales (%)",
    min_value=0, max_value=20, value=5, step=1,
    help="Optimised target = predicted sales × (1 + buffer%). A 5% buffer gives an achievable yet stretch target."
)
buffer = buffer_pct / 100

# Month selector
month_labels = {1: "Month +1", 2: "Month +2", 3: "Month +3"}
selected_month = st.radio(
    "Forecast month",
    [1, 2, 3],
    format_func=lambda x: f"{month_labels[x]}  ({reg_fc[reg_fc['forecast_month']==x]['forecast_date'].iloc[0].strftime('%B %Y')})",
    horizontal=True,
)

st.markdown("---")

# ── Region targets ────────────────────────────────────────────────────────────
st.subheader("Region-level target optimisation")

last_targets = region_monthly.groupby("region")["target_quantity"].last().reset_index()
last_targets.columns = ["region", "last_manual_target"]

reg_month = reg_fc[reg_fc["forecast_month"] == selected_month].merge(last_targets, on="region", how="left")
reg_month["optimised_target"]  = (reg_month["predicted_sales"] * (1 + buffer)).round().astype(int)
reg_month["target_difference"] = reg_month["optimised_target"] - reg_month["last_manual_target"]
reg_month["target_change_pct"] = (reg_month["target_difference"] / reg_month["last_manual_target"].replace(0, np.nan) * 100).round(2)
reg_month["recommendation"]    = reg_month["target_change_pct"].apply(recommend)

# KPI metrics
cols = st.columns(len(reg_month))
for col, (_, row) in zip(cols, reg_month.iterrows()):
    col.metric(
        row["region"],
        f"{int(row['optimised_target']):,}",
        delta=f"{row['target_change_pct']:+.1f}% vs manual",
        delta_color="normal",
    )

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Manual vs optimised bar
x = np.arange(len(reg_month))
w = 0.35
axes[0].bar(x - w/2, reg_month["last_manual_target"], w, label="Manual target", color="#FF5722", alpha=0.85)
axes[0].bar(x + w/2, reg_month["optimised_target"],   w, label=f"ML optimised (+{buffer_pct}%)", color="#4CAF50", alpha=0.85)
axes[0].set_xticks(x)
axes[0].set_xticklabels(reg_month["region"])
axes[0].set_title("Manual vs ML optimised targets", fontweight="bold")
axes[0].set_ylabel("Target quantity")
axes[0].legend()
axes[0].grid(True, alpha=0.3, axis="y")
for bar in axes[0].patches:
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + reg_month["last_manual_target"].max() * 0.01,
                 f"{bar.get_height():,.0f}", ha="center", va="bottom", fontsize=8)

# Change % bars
diff_colors = ["#4CAF50" if v >= 0 else "#FF5722" for v in reg_month["target_change_pct"]]
bars2 = axes[1].bar(reg_month["region"], reg_month["target_change_pct"], color=diff_colors, alpha=0.85)
axes[1].axhline(y=0, color="black", linewidth=1.5)
axes[1].axhline(y=5,  color="blue", linestyle="--", alpha=0.5, label="+5% line")
axes[1].axhline(y=-5, color="red",  linestyle="--", alpha=0.5, label="-5% line")
axes[1].set_title("Target adjustment required (%)\n(positive = ML target > manual target)", fontweight="bold")
axes[1].set_ylabel("Target change %")
axes[1].legend()
axes[1].grid(True, alpha=0.3, axis="y")
for bar, val in zip(bars2, reg_month["target_change_pct"]):
    ypos = bar.get_height() + 0.3 if val >= 0 else bar.get_height() - 1.2
    axes[1].text(bar.get_x() + bar.get_width()/2, ypos, f"{val:+.1f}%", ha="center", fontsize=9, fontweight="bold")

plt.tight_layout()
st.pyplot(fig)
plt.close()

# Recommendations table
st.subheader("Region recommendations")
show_cols = ["region","forecast_date","predicted_sales","optimised_target","last_manual_target","target_difference","target_change_pct","recommendation"]
display_reg = reg_month[show_cols].copy()
display_reg["forecast_date"] = display_reg["forecast_date"].dt.strftime("%b %Y")
display_reg.columns = ["Region","Forecast date","Predicted","Optimised target","Manual target","Difference","Change %","Recommendation"]
st.dataframe(display_reg.style.format({
    "Predicted": "{:,.0f}",
    "Optimised target": "{:,.0f}",
    "Manual target": "{:,.0f}",
    "Difference": "{:+,.0f}",
    "Change %": "{:+.2f}%",
}), use_container_width=True)

st.markdown("---")

# ── SKU targets ───────────────────────────────────────────────────────────────
st.subheader("SKU-level target optimisation")

last_sku_targets = sku_monthly.groupby(["sku_id","region"])["target_quantity"].last().reset_index()
last_sku_targets.columns = ["sku_id","region","last_manual_target"]

mat_map = df_raw.groupby("sku_id")["material_group"].first().reset_index()
sku_month = sku_fc[sku_fc["forecast_month"] == selected_month].merge(last_sku_targets, on=["sku_id","region"], how="left")
sku_month = sku_month.merge(mat_map, on="sku_id", how="left")

sku_month["optimised_target"]  = (sku_month["predicted_sales"] * (1 + buffer)).round().astype(int)
sku_month["target_difference"] = sku_month["optimised_target"] - sku_month["last_manual_target"]
sku_month["target_change_pct"] = (sku_month["target_difference"] / sku_month["last_manual_target"].replace(0, np.nan) * 100).round(2)
sku_month["recommendation"]    = sku_month["target_change_pct"].apply(recommend)

# Filters
col_f1, col_f2 = st.columns(2)
mat_opts = ["All"] + sorted(sku_month["material_group"].dropna().unique())
reg_opts = ["All"] + sorted(sku_month["region"].unique())
sel_mat  = col_f1.selectbox("Filter by material group", mat_opts, key="tgt_mat")
sel_reg  = col_f2.selectbox("Filter by region",         reg_opts, key="tgt_reg")

sku_display = sku_month.copy()
if sel_mat != "All":
    sku_display = sku_display[sku_display["material_group"] == sel_mat]
if sel_reg != "All":
    sku_display = sku_display[sku_display["region"] == sel_reg]

show_sku = sku_display[["sku_id","material_group","region","predicted_sales","optimised_target","last_manual_target","target_change_pct","recommendation"]].copy()
show_sku.columns = ["SKU ID","Material group","Region","Predicted","Optimised target","Manual target","Change %","Recommendation"]
show_sku = show_sku.sort_values("Change %", ascending=False).reset_index(drop=True)

st.dataframe(show_sku.style.format({
    "Predicted": "{:,.0f}",
    "Optimised target": "{:,.0f}",
    "Manual target": "{:,.0f}",
    "Change %": "{:+.2f}%",
}), use_container_width=True)

# Distribution histogram
fig2, axes2 = plt.subplots(1, 2, figsize=(14, 4))

changes = sku_month["target_change_pct"].dropna()
axes2[0].hist(changes, bins=30, color="steelblue", alpha=0.85, edgecolor="white")
axes2[0].axvline(x=0, color="red", linewidth=2, label="No change")
axes2[0].axvline(x=changes.mean(), color="green", linewidth=2, linestyle="--",
                  label=f"Mean = {changes.mean():.1f}%")
axes2[0].set_title("Distribution of target adjustments (all SKUs)", fontweight="bold")
axes2[0].set_xlabel("Target change %")
axes2[0].set_ylabel("Frequency")
axes2[0].legend()
axes2[0].grid(True, alpha=0.3)

mat_agg = sku_month.groupby("material_group").agg(
    optimised=("optimised_target","sum"),
    manual=("last_manual_target","sum")
).reset_index()
xm = np.arange(len(mat_agg))
axes2[1].bar(xm - 0.2, mat_agg["manual"],    0.4, label="Manual",    color="#FF5722", alpha=0.85)
axes2[1].bar(xm + 0.2, mat_agg["optimised"], 0.4, label="Optimised", color="#4CAF50", alpha=0.85)
axes2[1].set_xticks(xm)
axes2[1].set_xticklabels(mat_agg["material_group"])
axes2[1].set_title("Manual vs optimised total target by material group", fontweight="bold")
axes2[1].set_ylabel("Total target quantity")
axes2[1].legend()
axes2[1].grid(True, alpha=0.3, axis="y")

plt.tight_layout()
st.pyplot(fig2)
plt.close()

st.markdown("---")

# Download
export = sku_month[["sku_id","material_group","region","forecast_date","predicted_sales",
                      "optimised_target","last_manual_target","target_difference","target_change_pct","recommendation"]].copy()
export["forecast_date"] = export["forecast_date"].dt.strftime("%Y-%m")
export["buffer_pct"] = buffer_pct

st.download_button(
    "⬇️ Download optimised targets (CSV)",
    data=export.to_csv(index=False),
    file_name=f"tyre_optimised_targets_buffer{buffer_pct}pct.csv",
    mime="text/csv",
)
