"""
Model training and benchmark for meteorological drought prediction.
Target  : SPEI_3(t+1) — 1 month ahead
Protocol: Walk-forward retraining (annual), same as RESEARCH_LOG.md

Models  : Persistence, Ridge, ElasticNet, Random Forest, XGBoost, LightGBM
Splits  : Train 1981-2015 | Val 2016-2020 | Test 2021-2025

Input   : testing/results/era5_chirps_indices.csv
          testing/results/feature_selection.json
Output  : testing/results/leaderboard_val.csv
          testing/results/leaderboard_test.csv
          testing/results/predictions.csv
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

warnings.filterwarnings("ignore")

IN_DATA = Path("testing/results/era5_chirps_indices.csv")
IN_SEL  = Path("testing/results/feature_selection.json")
OUT_DIR = Path("testing/results")

TARGET    = "SPEI_3"
TRAIN_END = 2015
VAL_START = 2016
VAL_END   = 2020
TEST_START = 2021


# ==========================================
# FEATURE ENGINEERING
# ==========================================

def build_features(df: pd.DataFrame, selected: list) -> pd.DataFrame:
    base_vars = [
        "TP_CHIRPS_MM", "TP_ERA5_MM", "PET_MM", "D_MM",
        "T2M_C", "T2M_MAX_C", "T2M_MIN_C", "T2M_DEW_C",
        "U10", "V10", "PS_HPA", "SSRD_MJ_M2",
        "SWVL1", "SWVL2", "SWVL3", "SWVL4",
        "SPI_1", "SPI_3", "SPI_6", "SPI_12",
        "SPEI_1", "SPEI_3", "SPEI_6", "SPEI_12",
    ]
    lags = [1, 2, 3, 6, 12]
    feat = df[["DATE", "YEAR", "MONTH"]].copy()

    for var in base_vars:
        if var not in df.columns:
            continue
        for lag in lags:
            feat[f"{var}_lag{lag}"] = df[var].shift(lag)

    feat["target_sin"] = np.sin(2 * np.pi * df["MONTH"] / 12)
    feat["target_cos"] = np.cos(2 * np.pi * df["MONTH"] / 12)
    feat["y"]          = df[TARGET].shift(-1)

    feat = feat.dropna()
    return feat[[c for c in feat.columns if c in ["DATE","YEAR","MONTH","y"] + selected]]


# ==========================================
# METRICS
# ==========================================

def f1_drought(y_true, y_pred, threshold=-1.0):
    tp = ((y_true < threshold) & (y_pred < threshold)).sum()
    fp = ((y_true >= threshold) & (y_pred < threshold)).sum()
    fn = ((y_true < threshold) & (y_pred >= threshold)).sum()
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    return round(f1, 3), round(recall, 3)


def evaluate(y_true, y_pred):
    mae  = round(mean_absolute_error(y_true, y_pred), 3)
    r2   = round(r2_score(y_true, y_pred), 3)
    f1, recall = f1_drought(y_true, y_pred)
    drought_idx = y_true < -1.0
    bias_d = round(abs(y_true[drought_idx].mean() - y_pred[drought_idx].mean()), 3) if drought_idx.sum() > 0 else np.nan
    return {"MAE": mae, "R2": r2, "F1": f1, "Recall": recall, "Bias_D": bias_d}


# ==========================================
# MODELS
# ==========================================

MODELS = {
    "Ridge"      : (Ridge(), {"alpha": [0.1, 1, 10, 100]}),
    "ElasticNet" : (ElasticNet(max_iter=5000), {"alpha": [0.01, 0.1, 1], "l1_ratio": [0.3, 0.5, 0.7]}),
    "RF"         : (RandomForestRegressor(random_state=42), {"n_estimators": [100, 200], "max_depth": [3, 5, None]}),
    "XGBoost"    : (XGBRegressor(random_state=42, verbosity=0), {"n_estimators": [100, 200], "max_depth": [3, 5], "learning_rate": [0.05, 0.1]}),
    "LightGBM"   : (LGBMRegressor(random_state=42, verbose=-1), {"n_estimators": [100, 200], "max_depth": [3, 5], "learning_rate": [0.05, 0.1]}),
}


def walk_forward_predict(feat: pd.DataFrame, model_cls, param_grid: dict, test_years: list) -> np.ndarray:
    feature_cols = [c for c in feat.columns if c not in ["DATE", "YEAR", "MONTH", "y"]]
    preds = []

    for year in test_years:
        train_data = feat[feat["YEAR"] < year]
        test_data  = feat[feat["YEAR"] == year]

        X_train = train_data[feature_cols].values
        y_train = train_data["y"].values
        X_test  = test_data[feature_cols].values

        scaler  = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test  = scaler.transform(X_test)

        tscv = TimeSeriesSplit(n_splits=5)
        gs   = GridSearchCV(model_cls, param_grid, cv=tscv, scoring="neg_mean_absolute_error", n_jobs=-1)
        gs.fit(X_train, y_train)
        preds.extend(gs.predict(X_test))

    return np.array(preds)


# ==========================================
# MAIN
# ==========================================

def main():
    df   = pd.read_csv(IN_DATA, parse_dates=["DATE"])
    with open(IN_SEL) as f:
        selected = json.load(f)["features"]

    feat = build_features(df, selected)
    feature_cols = [c for c in feat.columns if c not in ["DATE", "YEAR", "MONTH", "y"]]

    val_feat  = feat[(feat["YEAR"] >= VAL_START) & (feat["YEAR"] <= VAL_END)]
    test_feat = feat[feat["YEAR"] >= TEST_START]

    val_years  = list(range(VAL_START, VAL_END + 1))
    test_years = sorted(feat[feat["YEAR"] >= TEST_START]["YEAR"].unique().tolist())

    print(f"Features : {len(feature_cols)}")
    print(f"Train    : {feat[feat['YEAR'] <= TRAIN_END].shape[0]} rows")
    print(f"Val      : {val_feat.shape[0]} rows")
    print(f"Test     : {test_feat.shape[0]} rows")

    results_val  = []
    results_test = []
    all_preds    = []

    # --- Persistence baseline ---
    for split_name, split_feat in [("val", val_feat), ("test", test_feat)]:
        pers_pred = split_feat["SPEI_3_lag1"].values if "SPEI_3_lag1" in split_feat.columns else np.zeros(len(split_feat))
        metrics   = evaluate(split_feat["y"].values, pers_pred)
        metrics["model"] = "Persistence"
        if split_name == "val":
            results_val.append(metrics)
        else:
            results_test.append(metrics)

    # --- ML models (walk-forward) ---
    for name, (model, params) in MODELS.items():
        print(f"\nTraining {name}...")

        val_preds  = walk_forward_predict(feat, model, params, val_years)
        test_preds = walk_forward_predict(feat, model, params, test_years)

        m_val  = evaluate(val_feat["y"].values, val_preds)
        m_test = evaluate(test_feat["y"].values, test_preds)
        m_val["model"]  = name
        m_test["model"] = name

        results_val.append(m_val)
        results_test.append(m_test)

        for i, row in enumerate(test_feat.itertuples()):
            all_preds.append({"DATE": row.DATE, "YEAR": row.YEAR, "MONTH": row.MONTH,
                               "y_true": row.y, "model": name, "y_pred": test_preds[i]})

    # --- Save ---
    lb_val  = pd.DataFrame(results_val).sort_values("MAE")
    lb_test = pd.DataFrame(results_test).sort_values("MAE")

    lb_val.to_csv(OUT_DIR / "leaderboard_val.csv", index=False)
    lb_test.to_csv(OUT_DIR / "leaderboard_test.csv", index=False)
    pd.DataFrame(all_preds).to_csv(OUT_DIR / "predictions.csv", index=False)

    print("\n=== VALIDATION LEADERBOARD (2016-2020) ===")
    print(lb_val[["model","MAE","R2","F1","Recall","Bias_D"]].to_string(index=False))

    print("\n=== TEST LEADERBOARD (2021-2025) ===")
    print(lb_test[["model","MAE","R2","F1","Recall","Bias_D"]].to_string(index=False))

    print(f"\nSaved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
