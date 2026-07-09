import pandas as pd
import numpy as np


def forecast_next_months(
    model,
    feat_df: pd.DataFrame,
    group_cols: list,
    feature_cols: list,
    n_months: int = 3,
    use_scaled: bool = False,
    scaler=None,
    target_col: str = "sales_quantity",
) -> pd.DataFrame:
    """
    Iteratively forecast n_months ahead for each group.
    Each predicted month is appended to history before forecasting the next.
    """
    all_forecasts = []
    groups = feat_df.groupby(group_cols)

    for group_key, group_data in groups:
        group_data = group_data.sort_values("date").copy()
        hist_values = list(group_data[target_col].values)
        last_row = group_data.iloc[-1].copy()
        last_date = last_row["date"]

        for step in range(1, n_months + 1):
            next_date = last_date + pd.DateOffset(months=step)
            next_month = next_date.month
            next_quarter = (next_month - 1) // 3 + 1
            next_year = next_date.year

            feat_row = {col: last_row.get(col, 0) for col in feature_cols}
            feat_row["month"] = next_month
            feat_row["quarter"] = next_quarter
            feat_row["year"] = next_year
            feat_row["year_trend"] = next_year - feat_df["year"].min()
            feat_row["month_sin"] = np.sin(2 * np.pi * next_month / 12)
            feat_row["month_cos"] = np.cos(2 * np.pi * next_month / 12)
            feat_row["quarter_sin"] = np.sin(2 * np.pi * next_quarter / 4)
            feat_row["quarter_cos"] = np.cos(2 * np.pi * next_quarter / 4)

            hist = np.array(hist_values)
            feat_row["lag_1"] = hist[-1] if len(hist) >= 1 else 0
            feat_row["lag_2"] = hist[-2] if len(hist) >= 2 else 0
            feat_row["lag_3"] = hist[-3] if len(hist) >= 3 else 0
            feat_row["lag_6"] = hist[-6] if len(hist) >= 6 else 0
            feat_row["lag_12"] = hist[-12] if len(hist) >= 12 else 0
            feat_row["rolling_mean_3"] = np.mean(hist[-3:]) if len(hist) >= 3 else np.mean(hist)
            feat_row["rolling_mean_6"] = np.mean(hist[-6:]) if len(hist) >= 6 else np.mean(hist)
            feat_row["rolling_std_3"] = np.std(hist[-3:]) if len(hist) >= 3 else 0
            feat_row["rolling_std_6"] = np.std(hist[-6:]) if len(hist) >= 6 else 0
            feat_row["rolling_max_3"] = np.max(hist[-3:]) if len(hist) >= 3 else hist[-1]
            feat_row["rolling_min_3"] = np.min(hist[-3:]) if len(hist) >= 3 else hist[-1]
            feat_row["mom_growth"] = (hist[-1] - hist[-2]) / hist[-2] if len(hist) >= 2 and hist[-2] != 0 else 0
            feat_row["yoy_growth"] = (hist[-1] - hist[-12]) / hist[-12] if len(hist) >= 12 and hist[-12] != 0 else 0
            feat_row["trend_signal"] = feat_row["rolling_mean_3"] - feat_row["rolling_mean_6"]

            X_pred = pd.DataFrame([feat_row])[feature_cols]
            if use_scaled and scaler is not None:
                pred = model.predict(scaler.transform(X_pred))[0]
            else:
                pred = model.predict(X_pred)[0]
            pred = max(0, pred)

            hist_values.append(pred)

            result = {
                "forecast_date": next_date,
                "forecast_month": step,
                "predicted_sales": round(pred),
                "last_month_actual": last_row[target_col],
                "rolling_mean_3m": feat_row["rolling_mean_3"],
                "same_month_last_year": feat_row["lag_12"],
            }
            if isinstance(group_key, tuple):
                for k, v in zip(group_cols, group_key):
                    result[k] = v
            else:
                result[group_cols[0]] = group_key

            all_forecasts.append(result)

    return pd.DataFrame(all_forecasts)
