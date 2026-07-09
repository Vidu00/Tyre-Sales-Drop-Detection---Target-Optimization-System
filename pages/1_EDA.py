import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

st.set_page_config(page_title="EDA — Tyre", layout="wide")
st.title("📊 Exploratory Data Analysis")

if "df_filtered" not in st.session_state:
    st.warning("Please start from the main page (app.py).")
    st.stop()

df            = st.session_state["df_filtered"]
region_monthly = st.session_state["region_monthly_f"]
sku_monthly    = st.session_state["sku_monthly_f"]

COLORS = ["#2196F3","#4CAF50","#FF5722","#9C27B0","#FF9800",
          "#00BCD4","#E91E63","#607D8B","#795548","#FFC107"]

sns.set_style("whitegrid")
plt.rcParams["font.size"] = 10

# ── 2.1 Dataset overview ──────────────────────────────────────────────────────
st.subheader("Dataset overview")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Records", f"{len(df):,}")
c2.metric("Unique SKUs", df["sku_id"].nunique())
c3.metric("Regions", df["region"].nunique())
c4.metric("Date range", f"{df['date'].min().strftime('%b %Y')} – {df['date'].max().strftime('%b %Y')}")
c5.metric("Missing values", int(df.isnull().sum().sum()))

with st.expander("Descriptive statistics"):
    num_cols = ["sales_quantity","sales_amount","tonnage","competitor_market_share","target_quantity"]
    st.dataframe(df[num_cols].describe().round(2))

st.markdown("---")

# ── 2.3 Regional sales trends ─────────────────────────────────────────────────
st.subheader("Regional sales trends")

fig, axes = plt.subplots(2, 1, figsize=(14, 8))

regions = sorted(region_monthly["region"].unique())
for i, region in enumerate(regions):
    data = region_monthly[region_monthly["region"] == region]
    axes[0].plot(data["date"], data["sales_quantity"],
                 marker="o", linewidth=1.5, markersize=3,
                 label=region, color=COLORS[i % len(COLORS)])

axes[0].set_title("Monthly sales quantity by region", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Month")
axes[0].set_ylabel("Sales quantity")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

overall = region_monthly.groupby("date").agg(
    sales_quantity=("sales_quantity","sum"),
    target_quantity=("target_quantity","sum")
).reset_index()

axes[1].fill_between(overall["date"], overall["sales_quantity"],
                      overall["target_quantity"], alpha=0.2, color="red",
                      label="Target-actual gap")
axes[1].plot(overall["date"], overall["sales_quantity"],
             color="blue", linewidth=2, label="Actual sales", marker="o", markersize=3)
axes[1].plot(overall["date"], overall["target_quantity"],
             color="red", linewidth=2, linestyle="--", label="Manual target", marker="s", markersize=3)
axes[1].set_title("Total sales vs manual targets — gap analysis", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Month")
axes[1].set_ylabel("Total quantity")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
st.pyplot(fig)
plt.close()

st.markdown("---")

# ── 2.4 Gap analysis ─────────────────────────────────────────────────────────
st.subheader("Target vs actual gap analysis")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

region_monthly_copy = region_monthly.copy()
region_monthly_copy["target_gap_pct"] = (
    (region_monthly_copy["target_quantity"] - region_monthly_copy["sales_quantity"])
    / region_monthly_copy["target_quantity"].replace(0, np.nan) * 100
)

region_monthly_copy.boxplot(column="target_gap_pct", by="region", ax=axes[0])
axes[0].set_title("Gap % distribution by region", fontweight="bold")
axes[0].set_xlabel("Region")
axes[0].set_ylabel("Gap % (positive = below target)")
axes[0].axhline(y=0, color="red", linestyle="--", linewidth=1.5)
plt.sca(axes[0])
plt.title("Gap % by region")

monthly_avg = region_monthly.groupby("month")["sales_quantity"].mean()
axes[1].bar(monthly_avg.index, monthly_avg.values, color=COLORS[:12], alpha=0.8)
axes[1].set_title("Average sales by month (seasonality)", fontweight="bold")
axes[1].set_xlabel("Month")
axes[1].set_ylabel("Average sales quantity")
axes[1].set_xticks(range(1, 13))
axes[1].set_xticklabels(["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"])
axes[1].grid(True, alpha=0.3, axis="y")

plt.tight_layout()
st.pyplot(fig)
plt.close()

gap_stats = region_monthly_copy.groupby("region")["target_gap_pct"].agg(
    Mean=("mean"), Median=("median"), Std=("std"), Max=("max"), Min=("min")
).round(2)
with st.expander("Gap statistics table"):
    st.dataframe(gap_stats)

st.markdown("---")

# ── 2.5 Material group & channel ─────────────────────────────────────────────
st.subheader("Sales by material group and channel")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

mat_sales = df.groupby("material_group")["sales_quantity"].sum().sort_values(ascending=False)
axes[0].bar(mat_sales.index, mat_sales.values, color=COLORS[:len(mat_sales)], alpha=0.85)
axes[0].set_title("Total sales by material group", fontweight="bold")
axes[0].set_xlabel("Material group")
axes[0].set_ylabel("Total sales quantity")
for i, v in enumerate(mat_sales.values):
    axes[0].text(i, v + mat_sales.max() * 0.01, f"{v:,.0f}", ha="center", fontsize=8, fontweight="bold")
axes[0].grid(True, alpha=0.3, axis="y")

chan_sales = df.groupby("channel")["sales_quantity"].sum().sort_values(ascending=False)
axes[1].pie(chan_sales.values, labels=chan_sales.index,
            autopct="%1.1f%%", colors=COLORS[:len(chan_sales)], startangle=90)
axes[1].set_title("Sales distribution by channel", fontweight="bold")

plt.tight_layout()
st.pyplot(fig)
plt.close()

st.markdown("---")

# ── 2.6 Correlation ──────────────────────────────────────────────────────────
st.subheader("Correlation analysis")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

corr_cols = ["sales_quantity","target_quantity","competitor_market_share","return_check_flag","month","quarter","year"]
rm_corr = region_monthly[corr_cols].copy()
corr_matrix = rm_corr.corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt=".2f",
            cmap="RdYlGn", center=0, ax=axes[0],
            linewidths=0.5, cbar_kws={"shrink": 0.8})
axes[0].set_title("Feature correlation matrix (region level)", fontweight="bold")

axes[1].scatter(region_monthly["competitor_market_share"],
                region_monthly["sales_quantity"], alpha=0.5, color="steelblue", s=40)
z = np.polyfit(region_monthly["competitor_market_share"], region_monthly["sales_quantity"], 1)
p = np.poly1d(z)
x_line = np.linspace(region_monthly["competitor_market_share"].min(),
                      region_monthly["competitor_market_share"].max(), 100)
axes[1].plot(x_line, p(x_line), "r--", linewidth=2, label="Trend")
corr_val = region_monthly["competitor_market_share"].corr(region_monthly["sales_quantity"])
axes[1].set_title("Sales vs competitor market share", fontweight="bold")
axes[1].set_xlabel("Competitor market share (%)")
axes[1].set_ylabel("Sales quantity")
axes[1].legend()
axes[1].grid(True, alpha=0.3)
axes[1].text(0.05, 0.95, f"Pearson r = {corr_val:.3f}",
             transform=axes[1].transAxes, fontsize=10,
             bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

plt.tight_layout()
st.pyplot(fig)
plt.close()
