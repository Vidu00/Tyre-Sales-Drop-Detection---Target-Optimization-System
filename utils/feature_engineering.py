import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder


REGION_FEATURES = [
    "region_enc",
    "month", "quarter", "year", "year_trend",
    "month_sin", "month_cos", "quarter_sin", "quarter_cos",
    "lag_1", "lag_2", "lag_3", "lag_6", "lag_12",
    "rolling_mean_3", "rolling_mean_6",
    "rolling_std_3", "rolling_std_6",
    "rolling_max_3", "rolling_min_3",
    "mom_growth", "yoy_growth", "trend_signal",
    "competitor_market_share", "return_check_flag",
]

SKU_FEATURES = [
    "sku_enc", "region_enc", "material_enc",
    "month", "quarter", "year", "year_trend",
    "month_sin", "month_cos", "quarter_sin", "quarter_cos",
    "lag_1", "lag_2", "lag_3", "lag_6", "lag_12",
    "rolling_mean_3", "rolling_mean_6",
    "rolling_std_3", "rolling_std_6",
    "rolling_max_3", "rolling_min_3",
    "mom_growth", "yoy_growth", "trend_signal",
    "competitor_market_share", "return_check_flag",
]


def create_features(data: pd.DataFrame, group_cols: list, target_col: str = "sales_quantity") -> pd.DataFrame:
    df_feat = data.copy()
    df_feat = df_feat.sort_values(group_cols + ["date"])

    df_feat["month"] = df_feat["date"].dt.month
    df_feat["quarter"] = df_feat["date"].dt.quarter
    df_feat["year"] = df_feat["date"].dt.year
    df_feat["month_sin"] = np.sin(2 * np.pi * df_feat["month"] / 12)
    df_feat["month_cos"] = np.cos(2 * np.pi * df_feat["month"] / 12)
    df_feat["quarter_sin"] = np.sin(2 * np.pi * df_feat["quarter"] / 4)
    df_feat["quarter_cos"] = np.cos(2 * np.pi * df_feat["quarter"] / 4)
    df_feat["year_trend"] = df_feat["year"] - df_feat["year"].min()

    for lag in [1, 2, 3, 6, 12]:
        df_feat[f"lag_{lag}"] = df_feat.groupby(group_cols)[target_col].shift(lag)

    for window in [3, 6]:
        df_feat[f"rolling_mean_{window}"] = (
            df_feat.groupby(group_cols)[target_col]
            .transform(lambda x: x.shift(1).rolling(window=window, min_periods=1).mean())
        )
        df_feat[f"rolling_std_{window}"] = (
            df_feat.groupby(group_cols)[target_col]
            .transform(lambda x: x.shift(1).rolling(window=window, min_periods=1).std())
        )

    df_feat["rolling_max_3"] = (
        df_feat.groupby(group_cols)[target_col]
        .transform(lambda x: x.shift(1).rolling(window=3, min_periods=1).max())
    )
    df_feat["rolling_min_3"] = (
        df_feat.groupby(group_cols)[target_col]
        .transform(lambda x: x.shift(1).rolling(window=3, min_periods=1).min())
    )
    df_feat["mom_growth"] = (
        df_feat.groupby(group_cols)[target_col]
        .transform(lambda x: x.shift(1).pct_change(1))
    )
    df_feat["yoy_growth"] = (
        df_feat.groupby(group_cols)[target_col]
        .transform(lambda x: x.shift(1).pct_change(12))
    )
    df_feat["trend_signal"] = df_feat["rolling_mean_3"] - df_feat["rolling_mean_6"]

    lag_cols = [c for c in df_feat.columns if c.startswith(("lag_", "rolling_", "mom_", "yoy_", "trend_"))]
    df_feat[lag_cols] = df_feat[lag_cols].fillna(0)
    return df_feat


def encode_region(region_monthly: pd.DataFrame):
    le = LabelEncoder()
    region_monthly = region_monthly.copy()
    region_monthly["region_enc"] = le.fit_transform(region_monthly["region"])
    return region_monthly, le


def encode_sku(sku_monthly: pd.DataFrame):
    le_sku = LabelEncoder()
    le_region = LabelEncoder()
    le_mat = LabelEncoder()
    sku_monthly = sku_monthly.copy()
    sku_monthly["sku_enc"] = le_sku.fit_transform(sku_monthly["sku_id"])
    sku_monthly["region_enc"] = le_region.fit_transform(sku_monthly["region"])
    sku_monthly["material_enc"] = le_mat.fit_transform(sku_monthly["material_group"])
    return sku_monthly, le_sku, le_region, le_mat
