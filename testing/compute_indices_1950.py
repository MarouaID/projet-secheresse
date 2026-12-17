"""
Compute SPI and SPEI for ERA5 1950-2025.
Input  : testing/results/era5_1950_clean.csv
Output : testing/results/era5_1950_indices.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import gamma, norm

IN  = Path("testing/results/era5_1950_clean.csv")
OUT = Path("testing/results/era5_1950_indices.csv")

TRAIN_END = 2015
SCALES    = [1, 3, 6, 12]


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


def main():
    df     = pd.read_csv(IN, parse_dates=["DATE"])
    years  = df["YEAR"]
    months = df["MONTH"]

    df["D_MM"] = df["TP_MM"] - df["PET_MM"]

    for s in SCALES:
        print(f"Computing SPI-{s} and SPEI-{s}...")
        df[f"SPI_{s}"]  = spi_series(df["TP_MM"], s, TRAIN_END, years, months)
        df[f"SPEI_{s}"] = spei_series(df["D_MM"], s, TRAIN_END, years, months)

    df.to_csv(OUT, index=False)
    print(f"\nSaved : {OUT}  Shape : {df.shape}")

    spei3 = df["SPEI_3"].dropna()
    print(f"\n=== DROUGHT STATS (SPEI_3 < -1.0) ===")
    print(f"Total    : {len(spei3)}")
    print(f"Moderate : {(spei3 < -1.0).sum()} ({(spei3 < -1.0).mean()*100:.1f}%)")
    print(f"Severe   : {(spei3 < -1.5).sum()} ({(spei3 < -1.5).mean()*100:.1f}%)")
    print(f"Extreme  : {(spei3 < -2.0).sum()} ({(spei3 < -2.0).mean()*100:.1f}%)")


if __name__ == "__main__":
    main()
