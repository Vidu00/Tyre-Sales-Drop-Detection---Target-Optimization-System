import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="Early Warning — Tyre", layout="wide")
st.title("⚠️ Early Warning System")
st.markdown("Three-signal drop detection across 3 forecast months.")

if "region_model" not in st.session_state:
    st.warning("Please start from the main page (app.py).")
    st.stop()

from utils.feature_engineering import create_features, encode_region, encode_sku, REGION_FEATURES, SKU_FEATURES
from utils.forecasting import forecast_next_months
from utils.warnings import apply_warnings_to_df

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

RISK_COLORS = {"NONE": "#4CAF50", "LOW": "#FF9800", "MEDIUM": "#FF5722", "HIGH": "#B71C1C"}
RISK_ORDER  = ["NONE", "LOW", "MEDIUM", "HIGH"]


@st.cache_data(show_spinner=False)
def get_forecasts(_reg_model, _reg_scaler, reg_scaled, _sku_model, _sku_scaler, sku_scaled):
    rm, _ = encode_region(region_monthly)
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


with st.spinner("Loading forecasts ..."):
    reg_fc, sku_fc = get_forecasts(
        region_model, region_scaler, reg_use_scaled,
        sku_model, sku_scaler, sku_use_scaled,
    )

mat_map = df_raw.groupby("sku_id")["material_group"].first().reset_index()
sku_fc  = sku_fc.merge(mat_map, on="sku_id", how="left")

# ── Threshold configuration ───────────────────────────────────────────────────
st.subheader("Threshold configuration")

with st.expander("Configure thresholds", expanded=True):
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**Signal 1 — Month-over-Month (MoM)**")
        mom_low    = st.slider("MoM LOW (%)",    1, 20, 5,  key="mom_low")
        mom_medium = st.slider("MoM MEDIUM (%)", 1, 40, 10, key="mom_med")
        mom_high   = st.slider("MoM HIGH (%)",   1, 60, 20, key="mom_hi")
    with col2:
        st.markdown("**Signal 2 — 3-Month Moving Average**")
        ma3_low    = st.slider("3M MA LOW (%)",    1, 20, 4,  key="ma3_low")
        ma3_medium = st.slider("3M MA MEDIUM (%)", 1, 40, 8,  key="ma3_med")
        ma3_high   = st.slider("3M MA HIGH (%)",   1, 60, 15, key="ma3_hi")
    with col3:
        st.markdown("**Signal 3 — Year-over-Year (YoY)**")
        yoy_low    = st.slider("YoY LOW (%)",    1, 20, 5,  key="yoy_low")
        yoy_medium = st.slider("YoY MEDIUM (%)", 1, 40, 10, key="yoy_med")
        yoy_high   = st.slider("YoY HIGH (%)",   1, 60, 20, key="yoy_hi")

thresholds = {
    "HIGH":   {"mom": mom_high/100,   "ma3": ma3_high/100,   "yoy": yoy_high/100},
    "MEDIUM": {"mom": mom_medium/100, "ma3": ma3_medium/100, "yoy": yoy_medium/100},
    "LOW":    {"mom": mom_low/100,    "ma3": ma3_low/100,    "yoy": yoy_low/100},
}

selected_month = st.radio(
    "Forecast month", [1, 2, 3],
    format_func=lambda x: f"Month +{x}  ({reg_fc[reg_fc['forecast_month']==x]['forecast_date'].iloc[0].strftime('%B %Y')})",
    horizontal=True,
)

st.markdown("---")

# Apply warnings
reg_month  = reg_fc[reg_fc["forecast_month"] == selected_month].copy()
sku_month  = sku_fc[sku_fc["forecast_month"] == selected_month].copy()
reg_warned = apply_warnings_to_df(reg_month, thresholds)
sku_warned = apply_warnings_to_df(sku_month, thresholds)


# ── Helper: per-signal summary panels ────────────────────────────────────────
def signal_summary_cards(warned_df):
    dot = {"HIGH": "#ef4444", "MEDIUM": "#f97316", "LOW": "#eab308", "NONE": "#22c55e"}
    fg  = {"HIGH": "#fca5a5", "MEDIUM": "#fdba74", "LOW": "#fde68a", "NONE": "#86efac"}
    label_text = {"HIGH": "HIGH", "MEDIUM": "MEDIUM", "LOW": "LOW", "NONE": "No risk"}

    signal_defs = [
        ("signal_1_risk", "Signal 1", "Month-over-Month",
         "Compares predicted sales to last month actual"),
        ("signal_2_risk", "Signal 2", "3-Month Moving Average",
         "Compares predicted sales to 3-month rolling average"),
        ("signal_3_risk", "Signal 3", "Year-over-Year",
         "Compares predicted sales to same month last year"),
    ]

    total = len(warned_df)

    # Build one single full-width HTML block with a 3-column flex layout
    # (avoids st.columns + unsafe_allow_html rendering issues)
    cards_html = '<div style="display:flex; gap:14px; margin-bottom:16px;">'

    for risk_col, sig_num, sig_name, sig_desc in signal_defs:
        counts = warned_df[risk_col].value_counts().reindex(RISK_ORDER, fill_value=0)

        dominant = "NONE"
        for level in ["HIGH", "MEDIUM", "LOW"]:
            if counts[level] > 0:
                dominant = level
                break

        rows = ""
        for risk in ["HIGH", "MEDIUM", "LOW", "NONE"]:
            count = int(counts[risk])
            pct   = (count / total * 100) if total > 0 else 0
            bar_w = max(pct, 3) if count > 0 else 0
            rows += (
                '<div style="display:flex;align-items:center;gap:8px;margin:6px 0;">'
                f'<div style="width:10px;height:10px;border-radius:50%;background:{dot[risk]};flex-shrink:0;"></div>'
                f'<div style="width:68px;font-size:12px;font-weight:600;color:{fg[risk]};">{label_text[risk]}</div>'
                '<div style="flex:1;background:#374151;border-radius:4px;height:7px;overflow:hidden;">'
                f'<div style="width:{bar_w:.0f}%;background:{dot[risk]};height:100%;border-radius:4px;"></div>'
                '</div>'
                f'<div style="width:24px;text-align:right;font-size:13px;font-weight:700;color:{fg[risk]};">{count}</div>'
                '</div>'
            )

        cards_html += (
            '<div style="flex:1;background:#1f2937;border:1px solid #374151;'
            f'border-top:3px solid {dot[dominant]};border-radius:10px;padding:16px 18px;">'
            f'<div style="font-size:11px;font-weight:600;color:#9ca3af;letter-spacing:.05em;margin-bottom:2px;">{sig_num}</div>'
            f'<div style="font-size:15px;font-weight:700;color:#f9fafb;margin-bottom:2px;">{sig_name}</div>'
            f'<div style="font-size:11px;color:#6b7280;margin-bottom:12px;">{sig_desc}</div>'
            f'{rows}'
            '</div>'
        )

    cards_html += '</div>'
    st.markdown(cards_html, unsafe_allow_html=True)


# ── Helper: per-signal bar charts for regions ─────────────────────────────────
def signal_bar_charts_region(warned_df):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    signal_defs = [
        ("signal_1_mom_drop_pct", "signal_1_risk", "Signal 1 — MoM drop %"),
        ("signal_2_ma3_drop_pct", "signal_2_risk", "Signal 2 — 3M MA drop %"),
        ("signal_3_yoy_drop_pct", "signal_3_risk", "Signal 3 — YoY drop %"),
    ]
    for ax, (drop_col, risk_col, title) in zip(axes, signal_defs):
        bar_colors = [RISK_COLORS.get(r, "#4CAF50") for r in warned_df[risk_col]]
        bars = ax.bar(warned_df["region"], warned_df[drop_col], color=bar_colors, alpha=0.9)
        ax.set_title(title, fontweight="bold", fontsize=10)
        ax.set_ylabel("Drop %")
        ax.set_xlabel("Region")
        ax.tick_params(axis="x", rotation=20)
        ax.grid(True, alpha=0.3, axis="y")
        for bar, val, risk in zip(bars, warned_df[drop_col], warned_df[risk_col]):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2,
                    f"{val:.1f}%\n{risk}", ha="center", fontsize=8, fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()


# ── Helper: per-signal stacked bars for SKUs ─────────────────────────────────
def signal_stacked_bars_sku(warned_df, group_col):
    groups = sorted(warned_df[group_col].dropna().unique())
    signal_defs = [
        ("signal_1_risk", "Signal 1 — MoM"),
        ("signal_2_risk", "Signal 2 — 3M MA"),
        ("signal_3_risk", "Signal 3 — YoY"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(18, 4))
    for ax, (risk_col, sig_name) in zip(axes, signal_defs):
        risk_counts = (
            warned_df.groupby([group_col, risk_col])
            .size()
            .reset_index(name="count")
        )
        bottom = np.zeros(len(groups))
        for risk in RISK_ORDER:
            vals = [
                risk_counts[
                    (risk_counts[group_col] == g) & (risk_counts[risk_col] == risk)
                ]["count"].sum()
                for g in groups
            ]
            ax.bar(groups, vals, bottom=bottom, label=risk, color=RISK_COLORS[risk], alpha=0.85)
            bottom += np.array(vals, dtype=float)
        ax.set_title(sig_name, fontweight="bold", fontsize=10)
        ax.set_xlabel(group_col.replace("_", " ").title())
        ax.set_ylabel("Number of SKUs")
        ax.legend(title="Risk", fontsize=7, loc="upper right")
        ax.grid(True, alpha=0.3, axis="y")
        ax.tick_params(axis="x", rotation=25)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# REGION LEVEL
# ══════════════════════════════════════════════════════════════════════════════
st.subheader("📍 Region-level risk — per signal")
signal_summary_cards(reg_warned)

st.markdown("")
st.markdown("**Drop % by region — per signal**")
signal_bar_charts_region(reg_warned)

# Heatmap
st.markdown("**Signal heatmap**")
sig_heat = reg_warned.set_index("region")[
    ["signal_1_mom_drop_pct", "signal_2_ma3_drop_pct", "signal_3_yoy_drop_pct"]
].T
sig_heat.index = ["Signal 1 (MoM %)", "Signal 2 (3M MA %)", "Signal 3 (YoY %)"]

fig, ax = plt.subplots(figsize=(10, 3))
im = ax.imshow(sig_heat.values, aspect="auto", cmap="RdYlGn_r", vmin=0, vmax=25)
ax.set_xticks(range(len(sig_heat.columns)))
ax.set_xticklabels(sig_heat.columns, fontsize=11)
ax.set_yticks(range(3))
ax.set_yticklabels(sig_heat.index, fontsize=9)
ax.set_title("Signal heatmap by region  (darker red = higher drop %)", fontweight="bold")
plt.colorbar(im, ax=ax, label="Drop %", fraction=0.02)
for i in range(3):
    for j in range(len(sig_heat.columns)):
        val = sig_heat.values[i, j]
        ax.text(j, i, f"{val:.1f}%", ha="center", va="center",
                fontsize=11, fontweight="bold",
                color="white" if val > 12 else "black")
plt.tight_layout()
st.pyplot(fig)
plt.close()

with st.expander("Region alert detail table"):
    reg_display = reg_warned[[
        "region", "alert_emoji",
        "signal_1_mom_drop_pct", "signal_1_risk",
        "signal_2_ma3_drop_pct", "signal_2_risk",
        "signal_3_yoy_drop_pct", "signal_3_risk",
        "alert_message",
    ]].copy()
    reg_display.columns = [
        "Region", "",
        "MoM drop %", "Signal 1 risk",
        "3M MA drop %", "Signal 2 risk",
        "YoY drop %", "Signal 3 risk",
        "Alert message",
    ]
    st.dataframe(reg_display.reset_index(drop=True), use_container_width=True)

st.markdown("---")

# ══════════════════════════════════════════════════════════════════════════════
# SKU LEVEL
# ══════════════════════════════════════════════════════════════════════════════
st.subheader("📦 SKU-level risk — per signal")
signal_summary_cards(sku_warned)

st.markdown("")
st.markdown("**Risk distribution by region — per signal**")
signal_stacked_bars_sku(sku_warned, "region")

st.markdown("**Risk distribution by material group — per signal**")
signal_stacked_bars_sku(sku_warned, "material_group")

st.markdown("---")

# ── SKU alert table ───────────────────────────────────────────────────────────
st.subheader("SKU alert table")

col_f1, col_f2, col_f3, col_f4 = st.columns(4)

signal_filter_options = {
    "Any signal flagged":      None,
    "Signal 1 (MoM) only":    "signal_1_risk",
    "Signal 2 (3M MA) only":  "signal_2_risk",
    "Signal 3 (YoY) only":    "signal_3_risk",
}
signal_filter_label = col_f1.selectbox("Filter by signal", list(signal_filter_options.keys()))
risk_levels = col_f2.multiselect("Risk level", ["HIGH", "MEDIUM", "LOW"], default=["HIGH", "MEDIUM"])
mat_filter  = col_f3.selectbox("Material group", ["All"] + sorted(sku_warned["material_group"].dropna().unique()), key="ew_mat")
reg_filter  = col_f4.selectbox("Region", ["All"] + sorted(sku_warned["region"].unique()), key="ew_reg")

selected_risk_col = signal_filter_options[signal_filter_label]
alert_df = sku_warned.copy()

if selected_risk_col:
    alert_df = alert_df[alert_df[selected_risk_col].isin(risk_levels)]
else:
    alert_df = alert_df[
        alert_df["signal_1_risk"].isin(risk_levels) |
        alert_df["signal_2_risk"].isin(risk_levels) |
        alert_df["signal_3_risk"].isin(risk_levels)
    ]

if mat_filter != "All":
    alert_df = alert_df[alert_df["material_group"] == mat_filter]
if reg_filter != "All":
    alert_df = alert_df[alert_df["region"] == reg_filter]

display_alerts = alert_df[[
    "alert_emoji", "sku_id", "material_group", "region", "predicted_sales",
    "signal_1_mom_drop_pct", "signal_1_risk",
    "signal_2_ma3_drop_pct", "signal_2_risk",
    "signal_3_yoy_drop_pct", "signal_3_risk",
    "alert_message",
]].copy()
display_alerts.columns = [
    "", "SKU ID", "Material", "Region", "Predicted sales",
    "MoM drop %", "Signal 1",
    "3M MA drop %", "Signal 2",
    "YoY drop %", "Signal 3",
    "Alert",
]
display_alerts = display_alerts.sort_values(
    ["Signal 1", "Signal 2", "Signal 3"], ascending=False
).reset_index(drop=True)

st.dataframe(display_alerts.style.format({
    "Predicted sales": "{:,.0f}",
    "MoM drop %": "{:.1f}%",
    "3M MA drop %": "{:.1f}%",
    "YoY drop %": "{:.1f}%",
}), use_container_width=True)

st.markdown("---")

# ── Downloads ─────────────────────────────────────────────────────────────────
st.subheader("Download alerts")
col_d1, col_d2 = st.columns(2)

reg_export = reg_warned[[
    "region", "forecast_date", "predicted_sales",
    "signal_1_mom_drop_pct", "signal_1_risk",
    "signal_2_ma3_drop_pct", "signal_2_risk",
    "signal_3_yoy_drop_pct", "signal_3_risk",
    "alert_message",
]].copy()
reg_export["forecast_date"] = reg_export["forecast_date"].dt.strftime("%Y-%m")

col_d1.download_button(
    "⬇️ Download region alerts (CSV)",
    data=reg_export.to_csv(index=False),
    file_name="tyre_region_early_warnings.csv",
    mime="text/csv",
)

sku_export = sku_warned[[
    "sku_id", "material_group", "region", "forecast_date", "predicted_sales",
    "signal_1_mom_drop_pct", "signal_1_risk",
    "signal_2_ma3_drop_pct", "signal_2_risk",
    "signal_3_yoy_drop_pct", "signal_3_risk",
    "alert_message",
]].copy()
sku_export["forecast_date"] = sku_export["forecast_date"].dt.strftime("%Y-%m")

col_d2.download_button(
    "⬇️ Download SKU alerts (CSV)",
    data=sku_export.to_csv(index=False),
    file_name="tyre_sku_early_warnings.csv",
    mime="text/csv",
)
