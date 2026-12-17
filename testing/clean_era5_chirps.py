"""
Cleaning ERA5-Land + CHIRPS monthly dataset.
Input  : data/raw/era5/era5land_chirps_haouz_monthly_1981_2025.csv
Output : testing/results/era5_chirps_clean.csv

Conversions:
    T2M_K, T2M_MAX_K, T2M_MIN_K, T2M_DEW_K : K      -> C   (- 273.15)
    TP_ERA5_MM                               : m      -> mm  (* 1000)
    PET_M                                    : m      -> mm, flip sign (* -1000)
    SSRD_J_M2                                : J/m2   -> MJ/m2 (/ 1e6)
    PS_PA                                    : Pa     -> hPa (/ 100)
    TP_CHIRPS_MM                             : already mm, no change
"""

from pathlib import Path
import pandas as pd

RAW  = Path("data/raw/era5/era5land_chirps_haouz_monthly_1981_2025.csv")
OUT  = Path("testing/results/era5_chirps_clean.csv")


def clean(df: pd.DataFrame) -> pd.DataFrame:

    # Temperature K -> C
    for col in ["T2M_K", "T2M_MAX_K", "T2M_MIN_K", "T2M_DEW_K"]:
        df[col] = df[col] - 273.15

    # ERA5 precip m -> mm
    df["TP_ERA5_MM"] = df["TP_ERA5_MM"] * 1000

    # PET m -> mm, flip sign (ERA5 convention)
    df["PET_M"] = df["PET_M"] * -1000

    # Radiation J/m2 -> MJ/m2
    df["SSRD_J_M2"] = df["SSRD_J_M2"] / 1e6

    # Pressure Pa -> hPa
    df["PS_PA"] = df["PS_PA"] / 100

    return df.rename(columns={
        "T2M_K"     : "T2M_C",
        "T2M_MAX_K" : "T2M_MAX_C",
        "T2M_MIN_K" : "T2M_MIN_C",
        "T2M_DEW_K" : "T2M_DEW_C",
        "PET_M"     : "PET_MM",
        "SSRD_J_M2" : "SSRD_MJ_M2",
        "PS_PA"     : "PS_HPA",
    })


def validate(df: pd.DataFrame) -> None:
    assert df.isnull().sum().sum() == 0
    assert df.duplicated(["YEAR", "MONTH"]).sum() == 0
    assert (df["TP_ERA5_MM"] >= 0).all()
    assert (df["TP_CHIRPS_MM"] >= 0).all()
    assert (df["PET_MM"] >= 0).all()
    assert df["T2M_C"].between(-10, 50).all()
    print("Validation passed.")


def main():
    df = pd.read_csv(RAW)
    print(f"Loaded : {df.shape}")
    df = clean(df)
    df.insert(0, "DATE", pd.to_datetime(df[["YEAR", "MONTH"]].assign(DAY=1)))
    validate(df)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Saved  : {OUT}")
    print(df.head(3).to_string())


if __name__ == "__main__":
    main()
