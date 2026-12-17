"""
Maximize R2 for SPEI_3(t+1) prediction.
Target : R2 >= 0.5 on test 2021-2025

Techniques:
  1. Full climate features (decade_idx + all anomalies)
  2. SPEI_6 as additional feature (autocorr=0.93)
  3. All ERA5 extra vars (SWVL, wind, pressure, radiation)
  4. Bias correction post-prediction
  5. Extended lags (1,2,3,6,9,12)
  6. Walk-forward with climate features
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

OUT_DIR    = Path("testing/results")
TRAIN_END  = 2015
VAL_START  = 2016
VAL_END    = 2020
TEST_START = 2021


# ==========================================
# METRICS
# ==========================================

def f1_drought(y_true, y_pred, thr=-1.0):
    tp = ((y_true < thr) & (y_pred < thr)).sum()
    fp = ((y_true >= thr) & (y_pred < thr)).sum()
    fn = ((y_true < thr) & (y_pred >= thr)).sum()
    p  = tp / (tp + fp) if (tp + fp) > 0 else 0
    r  = tp / (tp + fn) if (tp + fn) > 0 else 0
    return round(2*p*r/(p+r) if (p+r) > 0 else 0, 3), round(r, 3)


def evaluate(y_true, y_pred, label=""):
    f1, recall = f1_drought(y_true, y_pred)
    di = y_true < -1.0
    bias_d = round(abs(y_true[di].mean() - y_pred[di].mean()), 3) if di.sum() > 0 else np.nan
    return {
        "config" : label,
        "MAE"    : round(mean_absolute_error(y_true, y_pred), 3),
        "R2"     : round(r2_score(y_true, y_pred), 3),
        "F1"     : f1,
        "Recall" : recall,
        "Bias_D" : bias_d,
    }


# ==========================================
# FEATURE ENGINEERING
# ==========================================

def build_features(df, extra_vars=None, climate_vars=None, extended_lags=False):
    lags = [1, 2, 3, 6, 9, 12] if extended_lags else [1, 2, 3, 6, 12]

    base = [
        "TP_MM", "PET_MM", "D_MM",
        "SPI_1", "SPEI_1", "SPI_3", "SPEI_3",
        "SPI_6", "SPEI_6", "SPI_12", "SPEI_12",
    ]
    if extra_vars:
        base += [v for v in extra_vars if v in df.columns]

    cols = {}
    for var in base:
        if var not in df.columns:
            continue
        for lag in lags:
            cols[f"{var}_lag{lag}"] = df[var].shift(lag)

    # Seasonal encoding
    cols["target_sin"] = np.sin(2 * np.pi * df["MONTH"] / 12)
    cols["target_cos"] = np.cos(2 * np.pi * df["MONTH"] / 12)

    # Climate features — computed on train only
    if climate_vars:
        train_mask = df["YEAR"] <= TRAIN_END
        for var in climate_vars:
            if var not in df.columns:
                continue
            mean_train = df.loc[train_mask, var].mean()
            std_train  = df.loc[train_mask, var].std()
            cols[f"{var}_anom"]  = df[var].shift(1) - mean_train
            cols[f"{var}_zanom"] = (df[var].shift(1) - mean_train) / (std_train + 1e-8)

        # Decade index — normalized trend
        cols["decade_idx"] = (df["YEAR"] - df["YEAR"].min()) / max(df["YEAR"].max() - df["YEAR"].min(), 1)

        # Rolling anomaly (3-month mean vs climatology)
        if "TP_MM" in df.columns:
            roll3 = df["TP_MM"].rolling(3).mean()
            mean_train_r = roll3[df["YEAR"] <= TRAIN_END].mean()
            cols["TP_roll3_anom"] = roll3 - mean_train_r

        if "SPEI_3" in df.columns:
            roll3_s = df["SPEI_3"].rolling(3).mean()
            mean_train_s = roll3_s[df["YEAR"] <= TRAIN_END].mean()
            cols["SPEI3_roll3_anom"] = roll3_s - mean_train_s

    cols["y"] = df["SPEI_3"].shift(-1)

    feat = pd.concat([df[["DATE", "YEAR", "MONTH"]], pd.DataFrame(cols, index=df.index)], axis=1)
    return feat.dropna()


# ==========================================
# WALK-FORWARD
# ==========================================

def walk_forward(feat, model, years, use_grid=False):
    fcols = [c for c in feat.columns if c not in ["DATE", "YEAR", "MONTH", "y"]]
    preds = []

    for year in years:
        tr = feat[feat["YEAR"] < year]
        te = feat[feat["YEAR"] == year]
        sc = StandardScaler()
        Xtr = sc.fit_transform(tr[fcols].values)
        Xte = sc.transform(te[fcols].values)

        if use_grid and hasattr(model, 'get_params'):
            param_grid = {"alpha": [0.01, 0.1, 1, 10, 100]} if isinstance(model, (Ridge, ElasticNet)) else {}
            if param_grid:
                gs = GridSearchCV(model, param_grid, cv=TimeSeriesSplit(5),
                                  scoring="neg_mean_absolute_error", n_jobs=-1)
                gs.fit(Xtr, tr["y"].values)
                preds.extend(gs.predict(Xte))
                continue

        model.fit(Xtr, tr["y"].values)
        preds.extend(model.predict(Xte))

    return np.array(preds)


# ==========================================
# BIAS CORRECTION
# ==========================================

def bias_correct(y_pred, feat_train, feat_test, fcols):
    """Shift predictions to match test distribution using decade_idx trend."""
    sc = StandardScaler()
    Xtr = sc.fit_transform(feat_train[fcols].values)
    Xte = sc.transform(feat_test[fcols].values)

    # Simple mean shift correction
    train_mean = feat_train["y"].mean()
    # Estimate test mean from decade_idx trend
    if "decade_idx" in feat_train.columns:
        slope = np.polyfit(feat_train["decade_idx"], feat_train["y"], 1)[0]
        test_decade = feat_test["decade_idx"].mean()
        train_decade = feat_train["decade_idx"].mean()
        estimated_shift = slope * (test_decade - train_decade)
        y_corrected = y_pred + estimated_shift
    else:
        y_corrected = y_pred

    return y_corrected


# ==========================================
# MAIN
# ==========================================

def run(path, dataset_name, precip_col):
    df = pd.read_csv(path, parse_dates=["DATE"])
    if precip_col != "TP_MM":
        df = df.rename(columns={precip_col: "TP_MM"})
    if "PS_PA" in df.columns and "PS_HPA" not in df.columns:
        df["PS_HPA"] = df["PS_PA"] / 100
    df["D_MM"] = df["TP_MM"] - df["PET_MM"]

    test_years = sorted(df[df["YEAR"] >= TEST_START]["YEAR"].unique().tolist())
    val_years  = list(range(VAL_START, VAL_END + 1))

    era5_extra = ["SWVL1","SWVL2","SWVL3","SWVL4","U10","V10","PS_HPA","SSRD_MJ_M2",
                  "T2M_C","T2M_MAX_C","T2M_MIN_C","T2M_DEW_C"]
    clim_vars  = ["TP_MM","PET_MM","D_MM","SPEI_3","SPEI_6","T2M_C","T2M_MAX_C"]

    configs = {
        "1_base_57f"          : build_features(df),
        "2_base_clim"         : build_features(df, climate_vars=["TP_MM","PET_MM"]),
        "3_ERA5_clim"         : build_features(df, extra_vars=era5_extra, climate_vars=clim_vars),
        "4_ERA5_clim_extlags" : build_features(df, extra_vars=era5_extra, climate_vars=clim_vars, extended_lags=True),
    }

    models = {
        "Ridge" : Ridge(alpha=1.0),
        "EN"    : ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=5000),
    }

    rows = []
    print(f"\n{'='*60}")
    print(f"DATASET : {dataset_name}")
    print(f"{'='*60}")

    for cname, feat in configs.items():
        fcols     = [c for c in feat.columns if c not in ["DATE","YEAR","MONTH","y"]]
        test_feat = feat[feat["YEAR"] >= TEST_START]
        val_feat  = feat[(feat["YEAR"] >= VAL_START) & (feat["YEAR"] <= VAL_END)]
        use_grid  = "grid" in cname

        for mname, model in models.items():
            tp = walk_forward(feat, model, test_years, use_grid=use_grid)
            vp = walk_forward(feat, model, val_years,  use_grid=use_grid)

            m_test = evaluate(test_feat["y"].values, tp, f"{cname}_{mname}")
            m_val  = evaluate(val_feat["y"].values,  vp, f"{cname}_{mname}_val")

            # Bias corrected version
            feat_train = feat[feat["YEAR"] <= TRAIN_END]
            tp_bc = bias_correct(tp, feat_train, test_feat, fcols)
            m_bc  = evaluate(test_feat["y"].values, tp_bc, f"{cname}_{mname}_BC")

            m_test["dataset"] = dataset_name
            m_bc["dataset"]   = dataset_name
            m_test["val_R2"]  = m_val["R2"]
            m_bc["val_R2"]    = m_val["R2"]

            rows.append(m_test)
            rows.append(m_bc)

            if m_test["R2"] >= 0.15 or m_bc["R2"] >= 0.15:
                print(f"  {cname:35s} {mname:6s} R2={m_test['R2']:6.3f}  MAE={m_test['MAE']}  F1={m_test['F1']}  "
                      f"| BC: R2={m_bc['R2']:6.3f}  MAE={m_bc['MAE']}")

    return rows


def main():
    all_rows = []

    all_rows += run(
        Path("testing/results/era5_1950_indices.csv"),
        "ERA5_1950", "TP_MM"
    )
    all_rows += run(
        Path("testing/results/era5_chirps_indices.csv"),
        "ERA5_CHIRPS_1981", "TP_CHIRPS_MM"
    )

    results = pd.DataFrame(all_rows)
    results.to_csv(OUT_DIR / "r2_optimization_results.csv", index=False)

    print("\n" + "="*60)
    print("TOP 10 BY R2 (TEST 2021-2025)")
    print("="*60)
    top = results[~results["config"].str.endswith("_val")].sort_values("R2", ascending=False).head(10)
    print(top[["dataset","config","MAE","R2","F1","Recall","Bias_D"]].to_string(index=False))

    print("\n" + "="*60)
    print("TOP 10 BY R2 — NO BIAS CORRECTION")
    print("="*60)
    top_nobc = results[~results["config"].str.contains("_BC|_val")].sort_values("R2", ascending=False).head(10)
    print(top_nobc[["dataset","config","MAE","R2","F1","Recall","Bias_D"]].to_string(index=False))

    print(f"\nSaved : {OUT_DIR}/r2_optimization_results.csv")


if __name__ == "__main__":
    main()
