"""
Comparison: ERA5 1950-2025 (TP_M) vs ERA5+CHIRPS 1981-2025 (TP_CHIRPS_MM)
Question : does older data (1950) improve drought prediction vs 1981+CHIRPS?

Both datasets use the same model pipeline, same splits, same metrics.
Train ends 2015 | Val 2016-2020 | Test 2021-2025

Output : testing/results/comparison_1950_vs_1981.csv
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import gamma, norm
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

warnings.filterwarnings("ignore")

OUT_DIR   = Path("testing/results")
TRAIN_END = 2015
VAL_START = 2016
VAL_END   = 2020
TEST_START = 2021
SCALES    = [1, 3, 6, 12]


# ==========================================
# CLEANING
# ==========================================

def clean_1950(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    for col in ["T2M_K", "T2M_MAX_K", "T2M_MIN_K", "T2M_DEW_K"]:
        df[col] = df[col] - 273.15
    df["TP_MM"]    = df["TP_M"] * 1000
    df["PET_MM"]   = df["PET_M"] * -1000
    df["SSRD"]     = df["SSRD_J_M2"] / 1e6
    df["PS_HPA"]   = df["PS_PA"] / 100
    df.insert(0, "DATE", pd.to_datetime(df[["YEAR", "MONTH"]].assign(DAY=1)))
    return df.rename(columns={"T2M_K":"T2M_C","T2M_MAX_K":"T2M_MAX_C",
                               "T2M_MIN_K":"T2M_MIN_C","T2M_DEW_K":"T2M_DEW_C"})


def clean_1981(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    for col in ["T2M_K", "T2M_MAX_K", "T2M_MIN_K", "T2M_DEW_K"]:
        df[col] = df[col] - 273.15
    df["TP_MM"]    = df["TP_CHIRPS_MM"]          # use CHIRPS as precip reference
    df["PET_MM"]   = df["PET_M"] * -1000
    df["SSRD"]     = df["SSRD_J_M2"] / 1e6
    df["PS_HPA"]   = df["PS_PA"] / 100
    df.insert(0, "DATE", pd.to_datetime(df[["YEAR", "MONTH"]].assign(DAY=1)))
    return df.rename(columns={"T2M_K":"T2M_C","T2M_MAX_K":"T2M_MAX_C",
                               "T2M_MIN_K":"T2M_MIN_C","T2M_DEW_K":"T2M_DEW_C"})


# ==========================================
# SPI / SPEI
# ==========================================

def spi_series(p, scale, train_end, years, months):
    rolled = p.rolling(scale).sum()
    result = np.full(len(p), np.nan)
    for m in range(1, 13):
        mask_all   = (months == m) & rolled.notna()
        mask_train = mask_all & (years <= train_end)
        vals_train = rolled[mask_train].values
        if len(vals_train) < 10:
            continue
        nonzero = vals_train[vals_train > 0]
        p0      = (vals_train == 0).mean()
        if len(nonzero) < 5:
            continue
        a, loc, scale_g = gamma.fit(nonzero, floc=0)
        for i in np.where(mask_all)[0]:
            v   = rolled.iloc[i]
            cdf = p0 if v <= 0 else p0 + (1 - p0) * gamma.cdf(v, a, loc=loc, scale=scale_g)
            result[i] = norm.ppf(np.clip(cdf, 1e-6, 1 - 1e-6))
    return pd.Series(result, index=p.index)


def spei_series(d, scale, train_end, years, months):
    rolled = d.rolling(scale).sum()
    result = np.full(len(d), np.nan)
    for m in range(1, 13):
        mask_all   = (months == m) & rolled.notna()
        mask_train = mask_all & (years <= train_end)
        vals_train = rolled[mask_train].values
        if len(vals_train) < 10:
            continue
        mu, sigma = vals_train.mean(), vals_train.std()
        if sigma == 0:
            continue
        for i in np.where(mask_all)[0]:
            cdf = norm.cdf(rolled.iloc[i], loc=mu, scale=sigma)
            result[i] = norm.ppf(np.clip(cdf, 1e-6, 1 - 1e-6))
    return pd.Series(result, index=d.index)


def add_indices(df: pd.DataFrame) -> pd.DataFrame:
    df["D_MM"] = df["TP_MM"] - df["PET_MM"]
    for s in SCALES:
        df[f"SPI_{s}"]  = spi_series(df["TP_MM"], s, TRAIN_END, df["YEAR"], df["MONTH"])
        df[f"SPEI_{s}"] = spei_series(df["D_MM"], s, TRAIN_END, df["YEAR"], df["MONTH"])
    return df


# ==========================================
# FEATURES
# ==========================================

BASE_VARS = [
    "TP_MM", "PET_MM", "D_MM",
    "T2M_C", "T2M_MAX_C", "T2M_MIN_C",
    "SWVL1", "SWVL2", "SWVL3", "SWVL4",
    "SPI_1", "SPI_3", "SPI_6", "SPI_12",
    "SPEI_1", "SPEI_3", "SPEI_6", "SPEI_12",
]
LAGS = [1, 2, 3, 6, 12]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    cols = {}
    for var in BASE_VARS:
        if var not in df.columns:
            continue
        for lag in LAGS:
            cols[f"{var}_lag{lag}"] = df[var].shift(lag)
    cols["target_sin"] = np.sin(2 * np.pi * df["MONTH"] / 12)
    cols["target_cos"] = np.cos(2 * np.pi * df["MONTH"] / 12)
    cols["y"]          = df["SPEI_3"].shift(-1)

    feat = pd.concat([df[["DATE", "YEAR", "MONTH"]], pd.DataFrame(cols, index=df.index)], axis=1)
    return feat.dropna()


# ==========================================
# METRICS
# ==========================================

def f1_drought(y_true, y_pred, thr=-1.0):
    tp = ((y_true < thr) & (y_pred < thr)).sum()
    fp = ((y_true >= thr) & (y_pred < thr)).sum()
    fn = ((y_true < thr) & (y_pred >= thr)).sum()
    p  = tp / (tp + fp) if (tp + fp) > 0 else 0
    r  = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
    return round(f1, 3), round(r, 3)


def evaluate(y_true, y_pred):
    f1, recall = f1_drought(y_true, y_pred)
    di = y_true < -1.0
    bias_d = round(abs(y_true[di].mean() - y_pred[di].mean()), 3) if di.sum() > 0 else np.nan
    return {
        "MAE"   : round(mean_absolute_error(y_true, y_pred), 3),
        "R2"    : round(r2_score(y_true, y_pred), 3),
        "F1"    : f1,
        "Recall": recall,
        "Bias_D": bias_d,
    }


# ==========================================
# WALK-FORWARD
# ==========================================

MODELS = {
    "Ridge"      : (Ridge(), {"alpha": [0.1, 1, 10, 100]}),
    "ElasticNet" : (ElasticNet(max_iter=5000), {"alpha": [0.01, 0.1, 1], "l1_ratio": [0.3, 0.5, 0.7]}),
    "RF"         : (RandomForestRegressor(random_state=42), {"n_estimators": [100, 200], "max_depth": [3, 5]}),
    "XGBoost"    : (XGBRegressor(random_state=42, verbosity=0), {"n_estimators": [100, 200], "max_depth": [3, 5], "learning_rate": [0.05, 0.1]}),
    "LightGBM"   : (LGBMRegressor(random_state=42, verbose=-1), {"n_estimators": [100, 200], "max_depth": [3, 5], "learning_rate": [0.05, 0.1]}),
}


def walk_forward(feat, model_cls, params, years):
    fcols = [c for c in feat.columns if c not in ["DATE", "YEAR", "MONTH", "y"]]
    preds = []
    for year in years:
        tr = feat[feat["YEAR"] < year]
        te = feat[feat["YEAR"] == year]
        sc = StandardScaler()
        Xtr = sc.fit_transform(tr[fcols].values)
        Xte = sc.transform(te[fcols].values)
        gs  = GridSearchCV(model_cls, params, cv=TimeSeriesSplit(5),
                           scoring="neg_mean_absolute_error", n_jobs=-1)
        gs.fit(Xtr, tr["y"].values)
        preds.extend(gs.predict(Xte))
    return np.array(preds)


def benchmark(feat, label):
    print(f"\n{'='*50}")
    print(f"DATASET : {label}")
    print(f"Train rows : {feat[feat['YEAR'] <= TRAIN_END].shape[0]}")
    print(f"Val rows   : {feat[(feat['YEAR'] >= VAL_START) & (feat['YEAR'] <= VAL_END)].shape[0]}")
    print(f"Test rows  : {feat[feat['YEAR'] >= TEST_START].shape[0]}")

    val_feat  = feat[(feat["YEAR"] >= VAL_START) & (feat["YEAR"] <= VAL_END)]
    test_feat = feat[feat["YEAR"] >= TEST_START]
    val_years  = list(range(VAL_START, VAL_END + 1))
    test_years = sorted(feat[feat["YEAR"] >= TEST_START]["YEAR"].unique().tolist())

    rows = []

    # Persistence
    for split, sf in [("val", val_feat), ("test", test_feat)]:
        pers = sf["SPEI_3_lag1"].values
        m    = evaluate(sf["y"].values, pers)
        m.update({"model": "Persistence", "split": split, "dataset": label})
        rows.append(m)

    # ML models
    for name, (model, params) in MODELS.items():
        print(f"  Training {name}...")
        vp = walk_forward(feat, model, params, val_years)
        tp = walk_forward(feat, model, params, test_years)
        for split, sf, preds in [("val", val_feat, vp), ("test", test_feat, tp)]:
            m = evaluate(sf["y"].values, preds)
            m.update({"model": name, "split": split, "dataset": label})
            rows.append(m)

    return rows


# ==========================================
# MAIN
# ==========================================

def main():
    print("Loading datasets...")
    df_1950 = clean_1950(Path("data/raw/era5/era5land_haouz_monthly_1950_2025.csv"))
    df_1981 = clean_1981(Path("data/raw/era5/era5land_chirps_haouz_monthly_1981_2025.csv"))

    print("Computing indices...")
    df_1950 = add_indices(df_1950)
    df_1981 = add_indices(df_1981)

    print("Building features...")
    feat_1950 = build_features(df_1950)
    feat_1981 = build_features(df_1981)

    all_rows = []
    all_rows += benchmark(feat_1950, "ERA5_1950_2025")
    all_rows += benchmark(feat_1981, "ERA5_CHIRPS_1981_2025")

    results = pd.DataFrame(all_rows)
    results.to_csv(OUT_DIR / "comparison_1950_vs_1981.csv", index=False)

    # Print summary
    for split in ["val", "test"]:
        print(f"\n{'='*60}")
        print(f"{'VALIDATION' if split=='val' else 'TEST'} LEADERBOARD ({split.upper()})")
        print(f"{'='*60}")
        sub = results[results["split"] == split].sort_values(["dataset", "MAE"])
        print(sub[["dataset", "model", "MAE", "R2", "F1", "Recall", "Bias_D"]].to_string(index=False))

    print(f"\nSaved : {OUT_DIR}/comparison_1950_vs_1981.csv")


if __name__ == "__main__":
    main()
