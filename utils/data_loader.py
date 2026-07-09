import pandas as pd
import numpy as np
import streamlit as st
from pathlib import Path

DEFAULT_CSV = Path(__file__).parent.parent / "data" / "tyre_dataset_updated_new.csv"


@st.cache_data(show_spinner=False)
def load_raw_data(uploaded_file=None) -> pd.DataFrame:
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_csv(DEFAULT_CSV)
    df["date"] = pd.to_datetime(df["date"])
    df["year_month"] = df["date"].dt.to_period("M")
    return df


@st.cache_data(show_spinner=False)
def build_region_monthly(df: pd.DataFrame) -> pd.DataFrame:
    region_monthly = (
        df.groupby(["region", "year_month"])
        .agg(
            sales_quantity=("sales_quantity", "sum"),
            target_quantity=("target_quantity", "sum"),
            competitor_market_share=("competitor_market_share", "mean"),
            return_check_flag=("return_check_flag", "sum"),
            sales_amount=("sales_amount", "sum"),
            tonnage=("tonnage", "sum"),
        )
        .reset_index()
    )
    region_monthly["date"] = region_monthly["year_month"].dt.to_timestamp()
    region_monthly["month"] = region_monthly["date"].dt.month
    region_monthly["quarter"] = region_monthly["date"].dt.quarter
    region_monthly["year"] = region_monthly["date"].dt.year
    region_monthly = region_monthly.sort_values(["region", "date"]).reset_index(drop=True)
    region_monthly["target_gap_pct"] = (
        (region_monthly["target_quantity"] - region_monthly["sales_quantity"])
        / region_monthly["target_quantity"].replace(0, np.nan)
        * 100
    )
    return region_monthly


@st.cache_data(show_spinner=False)
def build_sku_monthly(df: pd.DataFrame) -> pd.DataFrame:
    sku_monthly = (
        df.groupby(["sku_id", "material_group", "region", "year_month"])
        .agg(
            sales_quantity=("sales_quantity", "sum"),
            target_quantity=("target_quantity", "sum"),
            competitor_market_share=("competitor_market_share", "mean"),
            return_check_flag=("return_check_flag", "sum"),
        )
        .reset_index()
    )
    sku_monthly["date"] = sku_monthly["year_month"].dt.to_timestamp()
    sku_monthly["month"] = sku_monthly["date"].dt.month
    sku_monthly["quarter"] = sku_monthly["date"].dt.quarter
    sku_monthly["year"] = sku_monthly["date"].dt.year
    sku_monthly = sku_monthly.sort_values(["sku_id", "region", "date"]).reset_index(drop=True)
    return sku_monthly


def get_top_skus(df: pd.DataFrame, n: int = 20) -> list:
    return (
        df.groupby("sku_id")["sales_quantity"]
        .sum()
        .nlargest(n)
        .index.tolist()
    )
