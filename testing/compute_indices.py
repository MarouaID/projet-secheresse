"""
Compute SPI and SPEI indices (scales 1, 3, 6, 12) for the Haouz plain.
Input  : testing/results/era5_chirps_clean.csv
Output : testing/results/era5_chirps_indices.csv

SPI  : based on CHIRPS precipitation (observation-based reference)
SPEI : based on water balance D = TP_CHIRPS_MM - PET_MM

Fitted on TRAIN period only (1981-2015) to avoid data leakage.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import gamma, norm
from scipy.special import ndtri

IN  = Path("testing/results/era5_chirps_clean.csv")
OUT = Path("testing/results/era5_chirps_indices.csv")

TRAIN_END = 2015
SCALES    = [1, 3, 6, 12]


# ==========================================
# SPI
# ==========================================

def compute_spi(series: pd.Series, scale: int, train_mask: pd.Series) -> pd.Series:
    rolled = series.rolling(scale).sum()
    spi    = pd.Series(np.nan, index=series.index)

    for month in range(1, 13):
        idx_all   = series.index[series.index.get_level_values("MONTH") == month] if isinstance(series.index, pd.MultiIndex) else rolled.index[rolled.index.isin(series.index[series.index.map(lambda i: True)])]
        # use positional approach
        pass

    return spi


def spi_series(p: pd.Series, scale: int, train_end_year: int, years: pd.Series, months: pd.Series) -> pd.Series:
    rolled = p.rolling(scale).sum()
    result = np.full(len(p), np.nan)

    for m in range(1, 13):
        mask_all   = (months == m) & rolled.notna()
        mask_train = mask_all & (years <= train_end_year)

        vals_train = rolled[mask_train].values
        if len(vals_train) < 10:
            continue

        # Fit gamma on train (exclude zeros)
        nonzero = vals_train[vals_train > 0]
        p0      = (vals_train == 0).mean()

        if len(nonzero) < 5:
            continue

        a, loc, scale_g = gamma.fit(nonzero, floc=0)

        idx_all = np.where(mask_all)[0]
        for i in idx_all:
            v = rolled.iloc[i]
            if v <= 0:
                cdf = p0
            else:
                cdf = p0 + (1 - p0) * gamma.cdf(v, a, loc=loc, scale=scale_g)
            cdf     = np.clip(cdf, 1e-6, 1 - 1e-6)
            result[i] = norm.ppf(cdf)

    return pd.Series(result, index=p.index)


# ==========================================
# SPEI
# ==========================================

def spei_series(d: pd.Series, scale: int, train_end_year: int, years: pd.Series, months: pd.Series) -> pd.Series:
    rolled = d.rolling(scale).sum()
    result = np.full(len(d), np.nan)

    for m in range(1, 13):
        mask_all   = (months == m) & rolled.notna()
        mask_train = mask_all & (years <= train_end_year)

        vals_train = rolled[mask_train].values
        if len(vals_train) < 10:
            continue

        mu    = vals_train.mean()
        sigma = vals_train.std()
        if sigma == 0:
            continue

        idx_all = np.where(mask_all)[0]
        for i in idx_all:
            v = rolled.iloc[i]
            cdf = norm.cdf(v, loc=mu, scale=sigma)
            cdf = np.clip(cdf, 1e-6, 1 - 1e-6)
            result[i] = norm.ppf(cdf)

    return pd.Series(result, index=d.index)


# ==========================================
# MAIN
# ==========================================

def main():
    df     = pd.read_csv(IN, parse_dates=["DATE"])
    years  = df["YEAR"]
    months = df["MONTH"]

    df["D_MM"] = df["TP_CHIRPS_MM"] - df["PET_MM"]

    for s in SCALES:
        print(f"Computing SPI-{s} and SPEI-{s}...")
        df[f"SPI_{s}"]  = spi_series(df["TP_CHIRPS_MM"], s, TRAIN_END, years, months)
        df[f"SPEI_{s}"] = spei_series(df["D_MM"],        s, TRAIN_END, years, months)

    df.to_csv(OUT, index=False)
    print(f"\nSaved : {OUT}")
    print(f"Shape : {df.shape}")
    print("\nSample indices (last 5 rows):")
    cols = ["DATE", "YEAR", "MONTH", "TP_CHIRPS_MM", "PET_MM"] + \
           [f"SPI_{s}" for s in SCALES] + [f"SPEI_{s}" for s in SCALES]
    print(df[cols].tail(5).to_string())

    # Drought stats
    print("\n=== DROUGHT STATS (SPEI_3 < -1.0) ===")
    spei3 = df["SPEI_3"].dropna()
    print(f"Total months     : {len(spei3)}")
    print(f"Moderate (<-1.0) : {(spei3 < -1.0).sum()} ({(spei3 < -1.0).mean()*100:.1f}%)")
    print(f"Severe   (<-1.5) : {(spei3 < -1.5).sum()} ({(spei3 < -1.5).mean()*100:.1f}%)")
    print(f"Extreme  (<-2.0) : {(spei3 < -2.0).sum()} ({(spei3 < -2.0).mean()*100:.1f}%)")


if __name__ == "__main__":
    main()
