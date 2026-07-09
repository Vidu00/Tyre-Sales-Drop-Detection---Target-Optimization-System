import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="Model Comparison — Tyre", layout="wide")
st.title("🤖 Model Comparison")

if "metadata" not in st.session_state:
    st.warning("Please start from the main page (app.py).")
    st.stop()

metadata = st.session_state["metadata"]
COLORS = ["#2196F3","#4CAF50","#FF5722","#9C27B0","#FF9800",
          "#00BCD4","#E91E63","#607D8B","#795548","#FFC107"]

reg_results = pd.DataFrame(metadata["region"]["all_results"])
sku_results = pd.DataFrame(metadata["sku"]["all_results"])
best_reg = metadata["region"]["best_name"]
best_sku = metadata["sku"]["best_name"]

# ── Best model banner ─────────────────────────────────────────────────────────
st.subheader("Best model summary")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Region best model", best_reg)
c2.metric("Region test MAPE", f"{metadata['region']['best_metrics']['Test MAPE']:.2f}%")
c3.metric("Region test R²", f"{metadata['region']['best_metrics']['Test R2']:.4f}")
c4.metric("Region test MAE", f"{metadata['region']['best_metrics']['Test MAE']:.0f} units")

c5, c6, c7, c8 = st.columns(4)
c5.metric("SKU best model", best_sku)
c6.metric("SKU test MAPE", f"{metadata['sku']['best_metrics']['Test MAPE']:.2f}%")
c7.metric("SKU test R²", f"{metadata['sku']['best_metrics']['Test R2']:.4f}")
c8.metric("SKU test MAE", f"{metadata['sku']['best_metrics']['Test MAE']:.0f} units")

st.markdown("---")

# ── Region level plots ────────────────────────────────────────────────────────
st.subheader("Region level — model comparison")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# MAPE
reg_sorted = reg_results.sort_values("Test MAPE")
bar_colors = ["gold" if m == best_reg else "#2196F3" for m in reg_sorted["Model"]]
bars = axes[0].bar(range(len(reg_sorted)), reg_sorted["Test MAPE"], color=bar_colors, alpha=0.85)
axes[0].set_xticks(range(len(reg_sorted)))
axes[0].set_xticklabels(reg_sorted["Model"], rotation=35, ha="right", fontsize=8)
axes[0].set_title("Test MAPE % (lower = better)\nGold = best", fontweight="bold")
axes[0].set_ylabel("Test MAPE %")
axes[0].grid(True, alpha=0.3, axis="y")
for bar, val in zip(bars, reg_sorted["Test MAPE"]):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                 f"{val:.2f}%", ha="center", fontsize=7, fontweight="bold")

# R²
reg_r2 = reg_results.sort_values("Test R2", ascending=False)
bar_r2 = ["gold" if m == best_reg else "#4CAF50" for m in reg_r2["Model"]]
axes[1].bar(range(len(reg_r2)), reg_r2["Test R2"], color=bar_r2, alpha=0.85)
axes[1].set_xticks(range(len(reg_r2)))
axes[1].set_xticklabels(reg_r2["Model"], rotation=35, ha="right", fontsize=8)
axes[1].set_title("Test R² (higher = better)\nGold = best", fontweight="bold")
axes[1].set_ylabel("Test R²")
axes[1].axhline(y=0.8, color="red", linestyle="--", alpha=0.7, label="R²=0.80 threshold")
axes[1].legend(fontsize=8)
axes[1].grid(True, alpha=0.3, axis="y")

# Train vs Test R²
x_pos = np.arange(len(reg_results))
w = 0.35
axes[2].bar(x_pos - w/2, reg_results["Train R2"], w, label="Train R²", color="#2196F3", alpha=0.85)
axes[2].bar(x_pos + w/2, reg_results["Test R2"],  w, label="Test R²",  color="#FF5722", alpha=0.85)
axes[2].set_xticks(x_pos)
axes[2].set_xticklabels(reg_results["Model"], rotation=35, ha="right", fontsize=8)
axes[2].set_title("Train vs test R² (overfitting check)", fontweight="bold")
axes[2].set_ylabel("R²")
axes[2].legend(fontsize=8)
axes[2].grid(True, alpha=0.3, axis="y")

plt.tight_layout()
st.pyplot(fig)
plt.close()

with st.expander("Region level — full results table"):
    show_cols = ["Model","Test MAE","Test RMSE","Test MAPE","Test R2","Overfitting"]
    st.dataframe(
        reg_results[show_cols].sort_values("Test MAPE").round(4).reset_index(drop=True),
        use_container_width=True,
    )

st.markdown("---")

# ── SKU level plots ───────────────────────────────────────────────────────────
st.subheader("SKU level — model comparison")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

sku_sorted = sku_results.sort_values("Test MAPE")
sku_colors = ["gold" if m == best_sku else "#FF5722" for m in sku_sorted["Model"]]
bars2 = axes[0].bar(range(len(sku_sorted)), sku_sorted["Test MAPE"], color=sku_colors, alpha=0.85)
axes[0].set_xticks(range(len(sku_sorted)))
axes[0].set_xticklabels(sku_sorted["Model"], rotation=35, ha="right", fontsize=8)
axes[0].set_title("Test MAPE % — SKU level\nGold = best", fontweight="bold")
axes[0].set_ylabel("Test MAPE %")
axes[0].grid(True, alpha=0.3, axis="y")
for bar, val in zip(bars2, sku_sorted["Test MAPE"]):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f"{val:.1f}%", ha="center", fontsize=7, fontweight="bold")

sku_r2 = sku_results.sort_values("Test R2", ascending=False)
sku_r2_colors = ["gold" if m == best_sku else "#9C27B0" for m in sku_r2["Model"]]
axes[1].bar(range(len(sku_r2)), sku_r2["Test R2"], color=sku_r2_colors, alpha=0.85)
axes[1].set_xticks(range(len(sku_r2)))
axes[1].set_xticklabels(sku_r2["Model"], rotation=35, ha="right", fontsize=8)
axes[1].set_title("Test R² — SKU level\nGold = best", fontweight="bold")
axes[1].set_ylabel("Test R²")
axes[1].grid(True, alpha=0.3, axis="y")

x_pos2 = np.arange(len(sku_results))
axes[2].bar(x_pos2 - w/2, sku_results["Train R2"], w, label="Train R²", color="#2196F3", alpha=0.85)
axes[2].bar(x_pos2 + w/2, sku_results["Test R2"],  w, label="Test R²",  color="#FF5722", alpha=0.85)
axes[2].set_xticks(x_pos2)
axes[2].set_xticklabels(sku_results["Model"], rotation=35, ha="right", fontsize=8)
axes[2].set_title("Train vs test R² — SKU level", fontweight="bold")
axes[2].set_ylabel("R²")
axes[2].legend(fontsize=8)
axes[2].grid(True, alpha=0.3, axis="y")

plt.tight_layout()
st.pyplot(fig)
plt.close()

with st.expander("SKU level — full results table"):
    st.dataframe(
        sku_results[show_cols].sort_values("Test MAPE").round(4).reset_index(drop=True),
        use_container_width=True,
    )

st.markdown("---")
st.info(
    "**Note on SKU-level MAPE:** Individual SKU-region combinations have high variance in sales "
    "patterns, which naturally produces higher MAPE values. The R² score is a more reliable indicator "
    "of model fit at this granularity."
)
