"""
Model benchmark for ERA5 1950-2025.
Same pipeline as model_training.py (ERA5+CHIRPS 1981).
Input  : testing/results/era5_1950_indices.csv
Output : testing/results/leaderboard_val_1950.csv
         testing/results/leaderboard_test_1950.csv
         testing/results/comparison_summary.csv
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

warnings.filterwarnings("ignore")

IN_DATA    = Path("testing/results/era5_1950_indices.csv")
OUT_DIR    = Path("testing/results")
TARGET     = "SPEI_3"
TRAIN_END  = 2015
VAL_START  = 2016
VAL_END    = 2020
TEST_START = 2021

BASE_VARS = [
    "TP_MM", "PET_MM", "D_MM",
    "T2M_C", "T2M_MAX_C", "T2M_MIN_C", "T2M_DEW_C",
    "U10", "V10", "PS_HPA", "SSRD_MJ_M2",
    "SWVL1", "SWVL2", "SWVL3", "SWVL4",
    "SPI_1", "SPI_3", "SPI_6", "SPI_12",
    "SPEI_1", "SPEI_3", "SPEI_6", "SPEI_12",
]
LAGS = [1, 2, 3, 6, 12]

MODELS = {
    "Ridge"      : (Ridge(alpha=1.0), {}),
    "ElasticNet" : (ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=5000), {}),
    "RF"         : (RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42), {}),
    "XGBoost"    : (XGBRegressor(n_estimators=100, max_depth=3, learning_rate=0.1, random_state=42, verbosity=0), {}),
    "LightGBM"   : (LGBMRegressor(n_estimators=100, max_depth=3, learning_rate=0.1, random_state=42, verbose=-1), {}),
}


def build_features(df):
    cols = {}
    for var in BASE_VARS:
        if var not in df.columns:
            continue
        for lag in LAGS:
            cols[f"{var}_lag{lag}"] = df[var].shift(lag)
    cols["target_sin"] = np.sin(2 * np.pi * df["MONTH"] / 12)
    cols["target_cos"] = np.cos(2 * np.pi * df["MONTH"] / 12)
    cols["y"]          = df[TARGET].shift(-1)
    feat = pd.concat([df[["DATE", "YEAR", "MONTH"]], pd.DataFrame(cols, index=df.index)], axis=1)
    return feat.dropna()


def f1_drought(y_true, y_pred, thr=-1.0):
    tp = ((y_true < thr) & (y_pred < thr)).sum()
    fp = ((y_true >= thr) & (y_pred < thr)).sum()
    fn = ((y_true < thr) & (y_pred >= thr)).sum()
    p  = tp / (tp + fp) if (tp + fp) > 0 else 0
    r  = tp / (tp + fn) if (tp + fn) > 0 else 0
    return round(2*p*r/(p+r) if (p+r) > 0 else 0, 3), round(r, 3)


def evaluate(y_true, y_pred):
    f1, recall = f1_drought(y_true, y_pred)
    di = y_true < -1.0
    bias_d = round(abs(y_true[di].mean() - y_pred[di].mean()), 3) if di.sum() > 0 else np.nan
    return {"MAE": round(mean_absolute_error(y_true, y_pred), 3),
            "R2": round(r2_score(y_true, y_pred), 3),
            "F1": f1, "Recall": recall, "Bias_D": bias_d}


def walk_forward(feat, model_cls, params, years):
    fcols = [c for c in feat.columns if c not in ["DATE", "YEAR", "MONTH", "y"]]
    preds = []
    for year in years:
        tr = feat[feat["YEAR"] < year]
        te = feat[feat["YEAR"] == year]
        sc = StandardScaler()
        Xtr = sc.fit_transform(tr[fcols].values)
        Xte = sc.transform(te[fcols].values)
        model_cls.fit(Xtr, tr["y"].values)
        preds.extend(model_cls.predict(Xte))
    return np.array(preds)


def main():
    df   = pd.read_csv(IN_DATA, parse_dates=["DATE"])
    feat = build_features(df)

    val_feat   = feat[(feat["YEAR"] >= VAL_START) & (feat["YEAR"] <= VAL_END)]
    test_feat  = feat[feat["YEAR"] >= TEST_START]
    val_years  = list(range(VAL_START, VAL_END + 1))
    test_years = sorted(feat[feat["YEAR"] >= TEST_START]["YEAR"].unique().tolist())

    print(f"Features : {len([c for c in feat.columns if c not in ['DATE','YEAR','MONTH','y']])}")
    print(f"Train    : {feat[feat['YEAR'] <= TRAIN_END].shape[0]} rows")
    print(f"Val      : {val_feat.shape[0]} rows")
    print(f"Test     : {test_feat.shape[0]} rows")

    rows_val, rows_test = [], []

    # Persistence
    for sf, rows in [(val_feat, rows_val), (test_feat, rows_test)]:
        m = evaluate(sf["y"].values, sf["SPEI_3_lag1"].values)
        m["model"] = "Persistence"
        rows.append(m)

    # ML
    for name, (model, params) in MODELS.items():
        print(f"\nTraining {name}...")
        vp = walk_forward(feat, model, params, val_years)
        tp = walk_forward(feat, model, params, test_years)
        mv = evaluate(val_feat["y"].values, vp);  mv["model"] = name; rows_val.append(mv)
        mt = evaluate(test_feat["y"].values, tp); mt["model"] = name; rows_test.append(mt)

    lb_val  = pd.DataFrame(rows_val).sort_values("MAE")
    lb_test = pd.DataFrame(rows_test).sort_values("MAE")

    lb_val.to_csv(OUT_DIR / "leaderboard_val_1950.csv", index=False)
    lb_test.to_csv(OUT_DIR / "leaderboard_test_1950.csv", index=False)

    print("\n=== VALIDATION (2016-2020) — ERA5 1950 ===")
    print(lb_val[["model","MAE","R2","F1","Recall","Bias_D"]].to_string(index=False))
    print("\n=== TEST (2021-2025) — ERA5 1950 ===")
    print(lb_test[["model","MAE","R2","F1","Recall","Bias_D"]].to_string(index=False))

    # Comparison summary
    lb_1981 = pd.read_csv(OUT_DIR / "leaderboard_test.csv")
    lb_1950 = lb_test.copy()
    lb_1950["dataset"] = "ERA5_1950"
    lb_1981["dataset"] = "ERA5_CHIRPS_1981"
    summary = pd.concat([lb_1950, lb_1981]).sort_values(["model", "dataset"])
    summary.to_csv(OUT_DIR / "comparison_summary.csv", index=False)

    print("\n=== COMPARISON TEST : ERA5 1950 vs ERA5+CHIRPS 1981 ===")
    print(summary[["dataset","model","MAE","R2","F1","Recall","Bias_D"]].to_string(index=False))


if __name__ == "__main__":
    main()
