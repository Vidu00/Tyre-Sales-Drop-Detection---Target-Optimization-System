import pandas as pd
import numpy as np


DEFAULT_THRESHOLDS = {
    "HIGH":   {"mom": 0.20, "ma3": 0.15, "yoy": 0.20},
    "MEDIUM": {"mom": 0.10, "ma3": 0.08, "yoy": 0.10},
    "LOW":    {"mom": 0.05, "ma3": 0.04, "yoy": 0.05},
}


def three_signal_early_warning(
    predicted_sales: float,
    last_month_actual: float,
    rolling_mean_3m: float,
    same_month_last_year: float,
    thresholds: dict = None,
) -> dict:
    if thresholds is None:
        thresholds = DEFAULT_THRESHOLDS

    def safe_drop(baseline, predicted):
        if baseline is None or baseline == 0:
            return 0.0
        return max((baseline - predicted) / baseline, 0.0)

    def classify(drop, key):
        if drop >= thresholds["HIGH"][key]:
            return "HIGH", drop
        elif drop >= thresholds["MEDIUM"][key]:
            return "MEDIUM", drop
        elif drop >= thresholds["LOW"][key]:
            return "LOW", drop
        return "NONE", drop

    mom_drop = safe_drop(last_month_actual, predicted_sales)
    ma3_drop = safe_drop(rolling_mean_3m, predicted_sales)
    yoy_drop = safe_drop(same_month_last_year, predicted_sales)

    mom_risk, _ = classify(mom_drop, "mom")
    ma3_risk, _ = classify(ma3_drop, "ma3")
    yoy_risk, _ = classify(yoy_drop, "yoy")

    score_map = {"NONE": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3}
    weighted = (
        score_map[mom_risk] * 0.30
        + score_map[ma3_risk] * 0.40
        + score_map[yoy_risk] * 0.30
    )

    if weighted >= 2.0:
        overall, emoji = "HIGH", "🔴"
    elif weighted >= 1.0:
        overall, emoji = "MEDIUM", "🟡"
    elif weighted >= 0.3:
        overall, emoji = "LOW", "🟠"
    else:
        overall, emoji = "NONE", "🟢"

    signals = []
    if mom_risk != "NONE":
        signals.append(f"MoM drop {mom_drop*100:.1f}%")
    if ma3_risk != "NONE":
        signals.append(f"3M MA drop {ma3_drop*100:.1f}%")
    if yoy_risk != "NONE":
        signals.append(f"YoY drop {yoy_drop*100:.1f}%")

    return {
        "signal_1_mom_drop_pct": round(mom_drop * 100, 2),
        "signal_1_risk": mom_risk,
        "signal_2_ma3_drop_pct": round(ma3_drop * 100, 2),
        "signal_2_risk": ma3_risk,
        "signal_3_yoy_drop_pct": round(yoy_drop * 100, 2),
        "signal_3_risk": yoy_risk,
        "weighted_score": round(weighted, 3),
        "overall_risk": overall,
        "alert_emoji": emoji,
        "alert_message": " | ".join(signals) if signals else "No significant drop detected",
    }


def apply_warnings_to_df(forecasts: pd.DataFrame, thresholds: dict = None) -> pd.DataFrame:
    """Apply three_signal_early_warning row-wise to a forecasts DataFrame."""
    records = []
    for _, row in forecasts.iterrows():
        w = three_signal_early_warning(
            predicted_sales=row["predicted_sales"],
            last_month_actual=row["last_month_actual"],
            rolling_mean_3m=row["rolling_mean_3m"],
            same_month_last_year=row["same_month_last_year"],
            thresholds=thresholds,
        )
        records.append(w)
    warnings_df = pd.DataFrame(records)
    return pd.concat([forecasts.reset_index(drop=True), warnings_df], axis=1)
