"""
Cleaning ERA5 1950-2025 dataset.
Input  : data/raw/era5/era5land_haouz_monthly_1950_2025.csv
Output : testing/results/era5_1950_clean.csv
"""

from pathlib import Path
import pandas as pd

RAW = Path("data/raw/era5/era5land_haouz_monthly_1950_2025.csv")
OUT = Path("testing/results/era5_1950_clean.csv")


def main():
    df = pd.read_csv(RAW)
    print(f"Loaded : {df.shape}")

    for col in ["T2M_K", "T2M_MAX_K", "T2M_MIN_K", "T2M_DEW_K"]:
        df[col] = df[col] - 273.15
    df["TP_M"]      = df["TP_M"] * 1000
    df["PET_M"]     = df["PET_M"] * -1000
    df["SSRD_J_M2"] = df["SSRD_J_M2"] / 1e6
    df["PS_PA"]     = df["PS_PA"] / 100

    df = df.rename(columns={
        "T2M_K": "T2M_C", "T2M_MAX_K": "T2M_MAX_C",
        "T2M_MIN_K": "T2M_MIN_C", "T2M_DEW_K": "T2M_DEW_C",
        "TP_M": "TP_MM", "PET_M": "PET_MM",
        "SSRD_J_M2": "SSRD_MJ_M2", "PS_PA": "PS_HPA",
    })

    df.insert(0, "DATE", pd.to_datetime(df[["YEAR", "MONTH"]].assign(DAY=1)))

    assert df.isnull().sum().sum() == 0
    assert (df["TP_MM"] >= 0).all()
    assert (df["PET_MM"] >= 0).all()
    print("Validation passed.")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Saved  : {OUT}")
    print(df.head(3).to_string())


if __name__ == "__main__":
    main()
