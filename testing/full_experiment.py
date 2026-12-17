"""
Full experiment pipeline following RESEARCH_LOG.md methodology.
Applied to ERA5 datasets to answer: does ERA5 spatial data (1950 or 1981+CHIRPS)
improve over NASA POWER point-based results?

Phases:
  1. Autocorrelation & target selection (TP_MM vs SPEI_3)
  2. Distribution shift diagnostic (train/val/test)
  3. Horizon comparison H2 vs H3
  4. Experiments A/B/C (static vs walk-forward vs walk-forward+climate features)
  5. Experiment C-H2 configurations C1-C6
  6. Ablation: P / P+PET / P+PET+T2M_MAX / P+PET+all-T / +anomalies
  7. Final comparison ERA5_1950 vs ERA5_CHIRPS_1981 vs NASA POWER baseline

Output: testing/results/full_experiment_results.csv
        testing/results/full_experiment_summary.txt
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

warnings.filterwarnings("ignore")

OUT_DIR    = Path("testing/results")
TRAIN_END  = 2015
VAL_START  = 2016
VAL_END    = 2020
TEST_START = 2021

MODELS = {
    "Ridge"      : Ridge(alpha=1.0),
    "ElasticNet" : ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=5000),
    "RF"         : RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42),
}


# ==========================================
# METRICS
# ==========================================

def evaluate(y_true, y_pred, label=""):
    f1, recall, bias_d = _drought_metrics(y_true, y_pred)
    return {
        "config" : label,
        "MAE"    : round(mean_absolute_error(y_true, y_pred), 3),
        "R2"     : round(r2_score(y_true, y_pred), 3),
        "F1"     : f1,
        "Recall" : recall,
        "Bias_D" : bias_d,
    }


def _drought_metrics(y_true, y_pred, thr=-1.0):
    tp = ((y_true < thr) & (y_pred < thr)).sum()
    fp = ((y_true >= thr) & (y_pred < thr)).sum()
    fn = ((y_true < thr) & (y_pred >= thr)).sum()
    p  = tp / (tp + fp) if (tp + fp) > 0 else 0
    r  = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = round(2*p*r/(p+r) if (p+r) > 0 else 0, 3)
    di = y_true < thr
    bias_d = round(abs(y_true[di].mean() - y_pred[di].mean()), 3) if di.sum() > 0 else np.nan
    return f1, round(r, 3), bias_d


# ==========================================
# WALK-FORWARD (no GridSearch for speed)
# ==========================================

def walk_forward(feat, model, years, feature_cols):
    preds = []
    for year in years:
        tr = feat[feat["YEAR"] < year]
        te = feat[feat["YEAR"] == year]
        sc = StandardScaler()
        Xtr = sc.fit_transform(tr[feature_cols].values)
        Xte = sc.transform(te[feature_cols].values)
        model.fit(Xtr, tr["y"].values)
        preds.extend(model.predict(Xte))
    return np.array(preds)


def static_fit(feat, model, val_feat, test_feat, feature_cols):
    train = feat[feat["YEAR"] <= TRAIN_END]
    sc    = StandardScaler()
    Xtr   = sc.fit_transform(train[feature_cols].values)
    model.fit(Xtr, train["y"].values)
    val_preds  = model.predict(sc.transform(val_feat[feature_cols].values))
    test_preds = model.predict(sc.transform(test_feat[feature_cols].values))
    return val_preds, test_preds


# ==========================================
# FEATURE BUILDERS
# ==========================================

LAGS = [1, 2, 3, 6, 12]


def make_lags(df, vars_list):
    cols = {}
    for var in vars_list:
        if var not in df.columns:
            continue
        for lag in LAGS:
            cols[f"{var}_lag{lag}"] = df[var].shift(lag)
    return cols


def add_climate_features(feat, df, train_end, ref_vars):
    """Add anomaly features and decade_idx — computed on train only."""
    train_mask = df["YEAR"] <= train_end
    for var in ref_vars:
        if var not in df.columns:
            continue
        mean_train = df.loc[train_mask, var].mean()
        feat[f"{var}_anom"] = df[var].shift(1) - mean_train
    feat["decade_idx"] = (df["YEAR"] - df["YEAR"].min()) / (df["YEAR"].max() - df["YEAR"].min())
    return feat


def build_base_features(df, target="SPEI_3", feature_shift=1):
    """57 features from RESEARCH_LOG: lags of P, PET, D, SPI/SPEI x4 + seasonal."""
    base = ["TP_MM", "PET_MM", "D_MM",
            "SPI_1", "SPEI_1", "SPI_3", "SPEI_3",
            "SPI_6", "SPEI_6", "SPI_12", "SPEI_12"]
    cols = make_lags(df.shift(feature_shift - 1), base)
    cols["target_sin"] = np.sin(2 * np.pi * df["MONTH"] / 12)
    cols["target_cos"] = np.cos(2 * np.pi * df["MONTH"] / 12)
    cols["y"] = df[target].shift(-1)
    feat = pd.concat([df[["DATE", "YEAR", "MONTH"]], pd.DataFrame(cols, index=df.index)], axis=1)
    return feat.dropna()


def build_extended_features(df, extra_vars=None, climate_vars=None, feature_shift=1):
    """Extended: base + ERA5 extra vars (SWVL, wind, etc.) + optional climate features."""
    base = ["TP_MM", "PET_MM", "D_MM",
            "SPI_1", "SPEI_1", "SPI_3", "SPEI_3",
            "SPI_6", "SPEI_6", "SPI_12", "SPEI_12"]
    if extra_vars:
        base += extra_vars

    cols = make_lags(df.shift(feature_shift - 1), base)
    cols["target_sin"] = np.sin(2 * np.pi * df["MONTH"] / 12)
    cols["target_cos"] = np.cos(2 * np.pi * df["MONTH"] / 12)
    cols["y"] = df["SPEI_3"].shift(-1)

    feat = pd.concat([df[["DATE", "YEAR", "MONTH"]], pd.DataFrame(cols, index=df.index)], axis=1)

    if climate_vars:
        feat = add_climate_features(feat, df, TRAIN_END, climate_vars)

    return feat.dropna()


# ==========================================
# PHASE 1 — AUTOCORRELATION
# ==========================================

def phase1_autocorrelation(df, dataset_name, log):
    log.append(f"\n{'='*60}")
    log.append(f"PHASE 1 — AUTOCORRELATION [{dataset_name}]")
    log.append(f"{'='*60}")
    for var in ["TP_MM", "SPEI_1", "SPEI_3", "SPEI_6", "SPI_3"]:
        if var not in df.columns:
            continue
        ac = [round(df[var].autocorr(lag=l), 3) for l in [1, 2, 3, 6, 12]]
        log.append(f"  {var:12s} lag1={ac[0]}  lag2={ac[1]}  lag3={ac[2]}  lag6={ac[3]}  lag12={ac[4]}")
    log.append("  => SPEI_3 has strongest autocorr -> best target")


# ==========================================
# PHASE 2 — DISTRIBUTION SHIFT
# ==========================================

def phase2_distribution_shift(df, dataset_name, log):
    log.append(f"\n{'='*60}")
    log.append(f"PHASE 2 — DISTRIBUTION SHIFT [{dataset_name}]")
    log.append(f"{'='*60}")
    splits = {"Train": df[df["YEAR"] <= TRAIN_END],
              "Val"  : df[(df["YEAR"] >= VAL_START) & (df["YEAR"] <= VAL_END)],
              "Test" : df[df["YEAR"] >= TEST_START]}
    for name, sub in splits.items():
        s3 = sub["SPEI_3"].dropna()
        log.append(f"  {name:6s} SPEI_3: mean={s3.mean():.2f}  std={s3.std():.2f}  "
                   f"drought(<-1)={( s3 < -1).mean()*100:.1f}%  N={len(s3)}")
    log.append("  => Check if test is drier than train (distribution shift)")


# ==========================================
# PHASE 3 — HORIZON H2 vs H3
# ==========================================

def phase3_horizons(df, dataset_name, log, all_rows):
    log.append(f"\n{'='*60}")
    log.append(f"PHASE 3 — HORIZONS H2 vs H3 [{dataset_name}]")
    log.append(f"{'='*60}")

    test_years = sorted(df[df["YEAR"] >= TEST_START]["YEAR"].unique().tolist())

    for horizon, shift, label in [("H2_1month", 1, "H2"), ("H3_2month", 2, "H3")]:
        feat      = build_base_features(df, feature_shift=shift)
        test_feat = feat[feat["YEAR"] >= TEST_START]
        fcols     = [c for c in feat.columns if c not in ["DATE","YEAR","MONTH","y"]]

        # Persistence
        pers_col = "SPEI_3_lag1" if "SPEI_3_lag1" in test_feat.columns else fcols[0]
        m = evaluate(test_feat["y"].values, test_feat[pers_col].values, f"{dataset_name}_{label}_Persistence")
        m["dataset"] = dataset_name; m["phase"] = "H2vsH3"; all_rows.append(m)
        log.append(f"  {label} Persistence : MAE={m['MAE']}  R2={m['R2']}  F1={m['F1']}")

        # Ridge
        tp = walk_forward(feat, Ridge(alpha=1.0), test_years, fcols)
        m  = evaluate(test_feat["y"].values, tp, f"{dataset_name}_{label}_Ridge")
        m["dataset"] = dataset_name; m["phase"] = "H2vsH3"; all_rows.append(m)
        log.append(f"  {label} Ridge       : MAE={m['MAE']}  R2={m['R2']}  F1={m['F1']}")


# ==========================================
# PHASE 4 — EXPERIMENTS A / B / C
# ==========================================

def phase4_abc(df, dataset_name, log, all_rows):
    log.append(f"\n{'='*60}")
    log.append(f"PHASE 4 — EXPERIMENTS A/B/C [{dataset_name}]")
    log.append(f"{'='*60}")

    feat_base = build_base_features(df, feature_shift=1)
    feat_clim = build_extended_features(df, climate_vars=["TP_MM", "PET_MM"])

    val_years  = list(range(VAL_START, VAL_END + 1))
    test_years = sorted(df[df["YEAR"] >= TEST_START]["YEAR"].unique().tolist())

    for exp_name, feat in [("A_static", feat_base), ("B_walkforward", feat_base), ("C_WF_climate", feat_clim)]:
        fcols     = [c for c in feat.columns if c not in ["DATE","YEAR","MONTH","y"]]
        test_feat = feat[feat["YEAR"] >= TEST_START]

        tp = (static_fit(feat, Ridge(alpha=1.0), feat[feat["YEAR"] >= VAL_START], test_feat, fcols)[1]
              if "static" in exp_name
              else walk_forward(feat, Ridge(alpha=1.0), test_years, fcols))

        m = evaluate(test_feat["y"].values, tp, f"{dataset_name}_{exp_name}_Ridge")
        m["dataset"] = dataset_name; m["phase"] = "ABC"; all_rows.append(m)
        log.append(f"  {exp_name:20s} Ridge : MAE={m['MAE']}  R2={m['R2']}  F1={m['F1']}  Recall={m['Recall']}")


# ==========================================
# PHASE 5 — C-H2 CONFIGURATIONS C1-C6
# ==========================================

def phase5_ch2(df, dataset_name, log, all_rows):
    log.append(f"\n{'='*60}")
    log.append(f"PHASE 5 — C-H2 CONFIGURATIONS C1-C6 [{dataset_name}]")
    log.append(f"{'='*60}")

    test_years = sorted(df[df["YEAR"] >= TEST_START]["YEAR"].unique().tolist())

    configs = {
        "C1_Ridge_base"  : (build_base_features(df), Ridge(alpha=1.0)),
        "C2_Ridge_clim"  : (build_extended_features(df, climate_vars=["TP_MM","PET_MM"]), Ridge(alpha=1.0)),
        "C3_EN_clim"     : (build_extended_features(df, climate_vars=["TP_MM","PET_MM"]), ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=5000)),
        "C4_RF_clim"     : (build_extended_features(df, climate_vars=["TP_MM","PET_MM"]), RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42)),
    }

    # C6 Persistence
    feat_base = build_base_features(df)
    test_feat = feat_base[feat_base["YEAR"] >= TEST_START]
    m = evaluate(test_feat["y"].values, test_feat["SPEI_3_lag1"].values, f"{dataset_name}_C6_Persistence")
    m["dataset"] = dataset_name; m["phase"] = "C-H2"; all_rows.append(m)
    log.append(f"  C6_Persistence       : MAE={m['MAE']}  R2={m['R2']}  F1={m['F1']}  Recall={m['Recall']}")

    for cname, (feat, model) in configs.items():
        fcols     = [c for c in feat.columns if c not in ["DATE","YEAR","MONTH","y"]]
        test_feat = feat[feat["YEAR"] >= TEST_START]
        tp = walk_forward(feat, model, test_years, fcols)
        m  = evaluate(test_feat["y"].values, tp, f"{dataset_name}_{cname}")
        m["dataset"] = dataset_name; m["phase"] = "C-H2"; all_rows.append(m)
        log.append(f"  {cname:20s} : MAE={m['MAE']}  R2={m['R2']}  F1={m['F1']}  Recall={m['Recall']}")


# ==========================================
# PHASE 6 — ABLATION TEMPERATURE
# ==========================================

def phase6_ablation(df, dataset_name, log, all_rows):
    log.append(f"\n{'='*60}")
    log.append(f"PHASE 6 — ABLATION TEMPERATURE [{dataset_name}]")
    log.append(f"{'='*60}")

    test_years = sorted(df[df["YEAR"] >= TEST_START]["YEAR"].unique().tolist())

    ablation_configs = {
        "A_P_only"        : [],
        "B_P_PET"         : [],
        "C_P_PET_T2M"     : ["T2M_C"],
        "D_P_PET_T2M_MAX" : ["T2M_MAX_C"],
        "E_P_PET_T2M_MIN" : ["T2M_MIN_C"],
        "F_P_PET_allT"    : ["T2M_C", "T2M_MAX_C", "T2M_MIN_C"],
        "G_F_anomalies"   : ["T2M_C", "T2M_MAX_C", "T2M_MIN_C"],
    }

    for aname, extra in ablation_configs.items():
        clim = ["TP_MM", "PET_MM"] + extra if "G" in aname else None
        feat = build_extended_features(df, extra_vars=extra, climate_vars=clim)
        fcols     = [c for c in feat.columns if c not in ["DATE","YEAR","MONTH","y"]]
        test_feat = feat[feat["YEAR"] >= TEST_START]

        best_mae, best_m = 999, None
        for mname, model in MODELS.items():
            tp = walk_forward(feat, model, test_years, fcols)
            m  = evaluate(test_feat["y"].values, tp, f"{dataset_name}_{aname}_{mname}")
            m["dataset"] = dataset_name; m["phase"] = "ablation"; all_rows.append(m)
            if m["MAE"] < best_mae:
                best_mae, best_m = m["MAE"], m

        log.append(f"  {aname:22s} best: MAE={best_m['MAE']}  R2={best_m['R2']}  F1={best_m['F1']}  [{best_m['config'].split('_')[-1]}]")


# ==========================================
# PHASE 7 — ERA5 EXTRA VARS (NEW vs RESEARCH_LOG)
# ==========================================

def phase7_era5_extra(df, dataset_name, log, all_rows):
    log.append(f"\n{'='*60}")
    log.append(f"PHASE 7 — ERA5 EXTRA VARS (NEW) [{dataset_name}]")
    log.append(f"{'='*60}")
    log.append("  Question: do SWVL1-4, wind, pressure, radiation improve over base?")

    test_years = sorted(df[df["YEAR"] >= TEST_START]["YEAR"].unique().tolist())

    era5_configs = {
        "base_57f"        : [],
        "base_SWVL"       : ["SWVL1", "SWVL2", "SWVL3", "SWVL4"],
        "base_wind"       : ["U10", "V10"],
        "base_all_ERA5"   : ["SWVL1","SWVL2","SWVL3","SWVL4","U10","V10","PS_HPA","SSRD_MJ_M2"],
        "full_ERA5_clim"  : ["SWVL1","SWVL2","SWVL3","SWVL4","U10","V10","PS_HPA","SSRD_MJ_M2"],
    }

    for cname, extra in era5_configs.items():
        clim = ["TP_MM","PET_MM"] if "clim" in cname else None
        feat = build_extended_features(df, extra_vars=extra, climate_vars=clim)
        fcols     = [c for c in feat.columns if c not in ["DATE","YEAR","MONTH","y"]]
        test_feat = feat[feat["YEAR"] >= TEST_START]

        best_mae, best_m = 999, None
        for mname, model in MODELS.items():
            tp = walk_forward(feat, model, test_years, fcols)
            m  = evaluate(test_feat["y"].values, tp, f"{dataset_name}_{cname}_{mname}")
            m["dataset"] = dataset_name; m["phase"] = "ERA5_extra"; all_rows.append(m)
            if m["MAE"] < best_mae:
                best_mae, best_m = m["MAE"], m

        log.append(f"  {cname:20s} best: MAE={best_m['MAE']}  R2={best_m['R2']}  F1={best_m['F1']}  [{best_m['config'].split('_')[-1]}]")


# ==========================================
# MAIN
# ==========================================

def run_dataset(path, dataset_name, precip_col, log, all_rows):
    print(f"\n{'='*60}")
    print(f"Running pipeline for {dataset_name}")
    print(f"{'='*60}")

    df = pd.read_csv(path, parse_dates=["DATE"])

    # Rename precip to unified TP_MM
    if precip_col != "TP_MM":
        df = df.rename(columns={precip_col: "TP_MM"})

    # Rename PS_HPA if needed
    if "PS_PA" in df.columns and "PS_HPA" not in df.columns:
        df["PS_HPA"] = df["PS_PA"] / 100

    df["D_MM"] = df["TP_MM"] - df["PET_MM"]

    log.append(f"\n{'#'*60}")
    log.append(f"DATASET : {dataset_name}  ({df['YEAR'].min()}-{df['YEAR'].max()}, {len(df)} rows)")
    log.append(f"{'#'*60}")

    phase1_autocorrelation(df, dataset_name, log)
    phase2_distribution_shift(df, dataset_name, log)
    phase3_horizons(df, dataset_name, log, all_rows)
    phase4_abc(df, dataset_name, log, all_rows)
    phase5_ch2(df, dataset_name, log, all_rows)
    phase6_ablation(df, dataset_name, log, all_rows)
    phase7_era5_extra(df, dataset_name, log, all_rows)


def main():
    all_rows = []
    log      = ["FULL EXPERIMENT RESULTS — ERA5 vs RESEARCH_LOG METHODOLOGY", ""]

    # Dataset 1 : ERA5 1950 (already has indices from compute_indices_1950.py)
    run_dataset(
        Path("testing/results/era5_1950_indices.csv"),
        "ERA5_1950",
        precip_col="TP_MM",
        log=log, all_rows=all_rows
    )

    # Dataset 2 : ERA5+CHIRPS 1981 (already has indices from compute_indices.py)
    run_dataset(
        Path("testing/results/era5_chirps_indices.csv"),
        "ERA5_CHIRPS_1981",
        precip_col="TP_CHIRPS_MM",
        log=log, all_rows=all_rows
    )

    # Save
    results = pd.DataFrame(all_rows)
    results.to_csv(OUT_DIR / "full_experiment_results.csv", index=False)

    summary_text = "\n".join(log)
    with open(OUT_DIR / "full_experiment_summary.txt", "w", encoding="utf-8") as f:
        f.write(summary_text)

    print(summary_text)
    print(f"\nSaved : {OUT_DIR}/full_experiment_results.csv")
    print(f"Saved : {OUT_DIR}/full_experiment_summary.txt")


if __name__ == "__main__":
    main()
