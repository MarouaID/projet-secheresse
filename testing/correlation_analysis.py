"""
Correlation analysis and feature selection for drought prediction.
Input  : testing/results/era5_chirps_indices.csv
Output : testing/results/correlation_matrix.csv
         testing/results/feature_target_correlations.csv
         testing/results/feature_selection.json

Target : SPEI_3(t+1) — meteorological drought 1 month ahead
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

IN      = Path("testing/results/era5_chirps_indices.csv")
OUT_DIR = Path("testing/results")

TARGET    = "SPEI_3"
TRAIN_END = 2015


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Lag features (1,2,3,6,12) for all index and climate variables."""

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

    # Seasonal encoding of target month
    feat["target_sin"] = np.sin(2 * np.pi * df["MONTH"] / 12)
    feat["target_cos"] = np.cos(2 * np.pi * df["MONTH"] / 12)

    # Target : SPEI_3 one month ahead
    feat["y"] = df[TARGET].shift(-1)

    return feat.dropna()


def main():
    df   = pd.read_csv(IN, parse_dates=["DATE"])
    feat = build_features(df)

    train = feat[feat["YEAR"] <= TRAIN_END]

    feature_cols = [c for c in feat.columns if c not in ["DATE", "YEAR", "MONTH", "y"]]

    # --- Correlation matrix (train) ---
    corr_matrix = train[feature_cols + ["y"]].corr()
    corr_matrix.to_csv(OUT_DIR / "correlation_matrix.csv")

    # --- Feature-target correlations ---
    corr_target = (
        train[feature_cols + ["y"]]
        .corr()["y"]
        .drop("y")
        .abs()
        .sort_values(ascending=False)
        .reset_index()
    )
    corr_target.columns = ["feature", "abs_corr_with_target"]
    corr_target.to_csv(OUT_DIR / "feature_target_correlations.csv", index=False)

    print("=== TOP 20 FEATURES CORRELATED WITH SPEI_3(t+1) ===")
    print(corr_target.head(20).to_string(index=False))

    # --- Feature selection ---
    # Keep features with abs_corr > 0.05 (low bar — model will do the rest)
    selected = corr_target[corr_target["abs_corr_with_target"] > 0.05]["feature"].tolist()

    # Always keep seasonal encoding
    for f in ["target_sin", "target_cos"]:
        if f not in selected:
            selected.append(f)

    selection = {
        "target"          : "SPEI_3_t+1",
        "n_features_total": len(feature_cols),
        "n_features_kept" : len(selected),
        "features"        : selected,
        "note"            : "abs_corr > 0.05 on train 1981-2015. Even low-corr features kept for ablation in model_training.py"
    }

    with open(OUT_DIR / "feature_selection.json", "w") as f:
        json.dump(selection, f, indent=2)

    print(f"\nFeatures kept : {len(selected)} / {len(feature_cols)}")
    print(f"Saved : {OUT_DIR}/correlation_matrix.csv")
    print(f"Saved : {OUT_DIR}/feature_target_correlations.csv")
    print(f"Saved : {OUT_DIR}/feature_selection.json")

    # --- CHIRPS vs ERA5 precip comparison ---
    print("\n=== CHIRPS vs ERA5 PRECIPITATION CORRELATION ===")
    r = df[["TP_CHIRPS_MM", "TP_ERA5_MM"]].corr().iloc[0, 1]
    print(f"Pearson r : {r:.3f}")
    print(f"CHIRPS mean : {df['TP_CHIRPS_MM'].mean():.1f} mm   std : {df['TP_CHIRPS_MM'].std():.1f} mm")
    print(f"ERA5   mean : {df['TP_ERA5_MM'].mean():.1f} mm   std : {df['TP_ERA5_MM'].std():.1f} mm")


if __name__ == "__main__":
    main()
