"""
Run once to train all 9 models and save the best region + SKU models as pickle files.
Usage:  python train_models.py
"""

import sys, pickle, json
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor, AdaBoostRegressor
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sys.path.insert(0, str(Path(__file__).parent))
from utils.data_loader import load_raw_data, build_region_monthly, build_sku_monthly
from utils.feature_engineering import create_features, encode_region, encode_sku, REGION_FEATURES, SKU_FEATURES

MODELS_DIR = Path(__file__).parent / "models"
MODELS_DIR.mkdir(exist_ok=True)

LINEAR_MODELS = {"Ridge Regression", "Lasso Regression", "ElasticNet", "K-Nearest Neighbors"}

SPLIT_DATE = "2022-10-01"


def mape(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = y_true != 0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def evaluate(model, X_tr, y_tr, X_te, y_te, name):
    model.fit(X_tr, y_tr)
    p_tr = np.maximum(model.predict(X_tr), 0)
    p_te = np.maximum(model.predict(X_te), 0)
    return {
        "Model": name,
        "Train MAE":  float(mean_absolute_error(y_tr, p_tr)),
        "Test MAE":   float(mean_absolute_error(y_te, p_te)),
        "Train RMSE": float(np.sqrt(mean_squared_error(y_tr, p_tr))),
        "Test RMSE":  float(np.sqrt(mean_squared_error(y_te, p_te))),
        "Train MAPE": mape(y_tr, p_tr),
        "Test MAPE":  mape(y_te, p_te),
        "Train R2":   float(r2_score(y_tr, p_tr)),
        "Test R2":    float(r2_score(y_te, p_te)),
        "Overfitting": float(r2_score(y_tr, p_tr) - r2_score(y_te, p_te)),
    }


def get_model_pool_region():
    return [
        ("Ridge Regression",    Ridge(alpha=1.0),                                                    True),
        ("Lasso Regression",    Lasso(alpha=1.0, max_iter=5000),                                     True),
        ("ElasticNet",          ElasticNet(alpha=0.5, l1_ratio=0.5),                                 True),
        ("Decision Tree",       DecisionTreeRegressor(max_depth=6, random_state=42),                 False),
        ("Random Forest",       RandomForestRegressor(n_estimators=200, max_depth=10, min_samples_split=3, random_state=42, n_jobs=-1), False),
        ("Gradient Boosting",   GradientBoostingRegressor(n_estimators=200, max_depth=5, learning_rate=0.05, random_state=42), False),
        ("Extra Trees",         ExtraTreesRegressor(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1), False),
        ("AdaBoost",            AdaBoostRegressor(n_estimators=100, learning_rate=0.1, random_state=42), False),
        ("K-Nearest Neighbors", KNeighborsRegressor(n_neighbors=5, weights="distance"),              True),
    ]


def get_model_pool_sku():
    return [
        ("Ridge Regression",    Ridge(alpha=1.0),                                                    True),
        ("Lasso Regression",    Lasso(alpha=1.0, max_iter=5000),                                     True),
        ("ElasticNet",          ElasticNet(alpha=0.5, l1_ratio=0.5),                                 True),
        ("Decision Tree",       DecisionTreeRegressor(max_depth=8, random_state=42),                 False),
        ("Random Forest",       RandomForestRegressor(n_estimators=200, max_depth=12, min_samples_split=5, random_state=42, n_jobs=-1), False),
        ("Gradient Boosting",   GradientBoostingRegressor(n_estimators=200, max_depth=6, learning_rate=0.05, random_state=42), False),
        ("Extra Trees",         ExtraTreesRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1), False),
        ("AdaBoost",            AdaBoostRegressor(n_estimators=100, learning_rate=0.1, random_state=42), False),
        ("K-Nearest Neighbors", KNeighborsRegressor(n_neighbors=7, weights="distance"),              True),
    ]


def select_best(results: list) -> str:
    df = pd.DataFrame(results)
    df["rank_mape"] = df["Test MAPE"].rank()
    df["rank_r2"]   = df["Test R2"].rank(ascending=False)
    df["rank_of"]   = df["Overfitting"].rank()
    df["composite"] = df["rank_mape"] * 0.5 + df["rank_r2"] * 0.3 + df["rank_of"] * 0.2
    return df.loc[df["composite"].idxmin(), "Model"]


def train_level(label, monthly_df, group_cols, feature_cols, model_pool, encode_fn):
    print(f"\n{'='*60}")
    print(f"  {label.upper()} LEVEL")
    print(f"{'='*60}")

    monthly_df, *encoders = encode_fn(monthly_df)
    feat_df = create_features(monthly_df, group_cols=group_cols)

    train = feat_df[feat_df["date"] < SPLIT_DATE]
    test  = feat_df[feat_df["date"] >= SPLIT_DATE]

    X_tr, y_tr = train[feature_cols], train["sales_quantity"]
    X_te, y_te = test[feature_cols],  test["sales_quantity"]

    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr)
    X_te_sc  = scaler.transform(X_te)

    results = []
    for name, model, use_sc in model_pool:
        xtr = X_tr_sc if use_sc else X_tr
        xte = X_te_sc if use_sc else X_te
        metrics = evaluate(model, xtr, y_tr, xte, y_te, name)
        results.append(metrics)
        print(f"  ✓ {name:<25} | Test MAPE: {metrics['Test MAPE']:6.2f}% | Test R2: {metrics['Test R2']:.4f}")

    best_name = select_best(results)
    print(f"\n  🏆 Best model: {best_name}")

    # Retrain best on full data
    X_full, y_full = feat_df[feature_cols], feat_df["sales_quantity"]
    scaler_full = StandardScaler()
    X_full_sc = scaler_full.fit_transform(X_full)

    pool_dict = {n: (m, s) for n, m, s in model_pool}
    best_model, best_use_sc = pool_dict[best_name]

    # Re-instantiate fresh copy for full training
    best_model_fresh = type(best_model)(**best_model.get_params())
    if best_use_sc:
        best_model_fresh.fit(X_full_sc, y_full)
    else:
        best_model_fresh.fit(X_full, y_full)

    best_metrics = next(r for r in results if r["Model"] == best_name)

    return {
        "model": best_model_fresh,
        "scaler": scaler_full,
        "use_scaled": best_use_sc,
        "best_name": best_name,
        "best_metrics": best_metrics,
        "all_results": results,
        "feat_df": feat_df,
        "encoders": encoders,
        "feature_cols": feature_cols,
    }


def main():
    print("Loading data …")
    df = load_raw_data()
    region_monthly = build_region_monthly(df)
    sku_monthly    = build_sku_monthly(df)

    # ── REGION ──────────────────────────────────────────────
    reg = train_level(
        "region", region_monthly,
        group_cols=["region"],
        feature_cols=REGION_FEATURES,
        model_pool=get_model_pool_region(),
        encode_fn=encode_region,
    )

    # ── SKU ─────────────────────────────────────────────────
    sku = train_level(
        "sku", sku_monthly,
        group_cols=["sku_id", "region"],
        feature_cols=SKU_FEATURES,
        model_pool=get_model_pool_sku(),
        encode_fn=encode_sku,
    )

    # ── SAVE ────────────────────────────────────────────────
    print("\nSaving models …")

    with open(MODELS_DIR / "region_model.pkl", "wb") as f:
        pickle.dump(reg["model"], f)
    with open(MODELS_DIR / "region_scaler.pkl", "wb") as f:
        pickle.dump(reg["scaler"], f)
    with open(MODELS_DIR / "sku_model.pkl", "wb") as f:
        pickle.dump(sku["model"], f)
    with open(MODELS_DIR / "sku_scaler.pkl", "wb") as f:
        pickle.dump(sku["scaler"], f)

    # Save metadata (metrics + model names + all results)
    metadata = {
        "region": {
            "best_name": reg["best_name"],
            "use_scaled": reg["use_scaled"],
            "best_metrics": reg["best_metrics"],
            "all_results": reg["all_results"],
        },
        "sku": {
            "best_name": sku["best_name"],
            "use_scaled": sku["use_scaled"],
            "best_metrics": sku["best_metrics"],
            "all_results": sku["all_results"],
        },
    }
    with open(MODELS_DIR / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print("\n✓ Saved:")
    print("  models/region_model.pkl")
    print("  models/region_scaler.pkl")
    print("  models/sku_model.pkl")
    print("  models/sku_scaler.pkl")
    print("  models/metadata.json")
    print(f"\n  Region best : {reg['best_name']}  MAPE={reg['best_metrics']['Test MAPE']:.2f}%  R²={reg['best_metrics']['Test R2']:.4f}")
    print(f"  SKU best    : {sku['best_name']}  MAPE={sku['best_metrics']['Test MAPE']:.2f}%  R²={sku['best_metrics']['Test R2']:.4f}")
    print("\nDone. You can now run: streamlit run app.py")


if __name__ == "__main__":
    main()
