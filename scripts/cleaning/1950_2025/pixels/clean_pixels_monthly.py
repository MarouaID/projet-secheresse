"""
ERA5-Land pixels monthly cleaning (1950-2025).

Conversions:
    T2M_K, T2M_MAX_K, T2M_MIN_K, T2M_DEW_K : K      -> °C    (- 273.15)
    TP_M                                      : m      -> mm    (* 1000)
    PET_M                                     : m      -> mm    (* -1000)
    SSRD_J_M2                                 : J/m²   -> MJ/m² (/ 1e6)
    PS_PA                                     : Pa     -> hPa   (/ 100)

Output: data/processed/era5land_haouz_pixels_monthly_1950_2025_clean.csv

Usage:
    python scripts/cleaning/1950_2025/pixels/clean_pixels_monthly.py
"""

from pathlib import Path
import pandas as pd

RAW_PATH      = Path("data/exports/era5land_haouz_pixels_monthly_1950_2025_v2.csv")
PROCESSED_DIR = Path("data/processed")
OUTPUT_PATH   = PROCESSED_DIR / "era5land_haouz_pixels_monthly_1950_2025_clean.csv"


def convert_units(df: pd.DataFrame) -> pd.DataFrame:
    for col in ["T2M_K", "T2M_MAX_K", "T2M_MIN_K", "T2M_DEW_K"]:
        df[col] = df[col] - 273.15
    df["TP_M"]      = df["TP_M"]      * 1000
    df["PET_M"]     = df["PET_M"]     * -1000
    df["SSRD_J_M2"] = df["SSRD_J_M2"] / 1e6
    df["PS_PA"]     = df["PS_PA"]     / 100
    return df


def rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(columns={
        "T2M_K": "T2M_C", "T2M_MAX_K": "T2M_MAX_C",
        "T2M_MIN_K": "T2M_MIN_C", "T2M_DEW_K": "T2M_DEW_C",
        "TP_M": "TP_MM", "PET_M": "PET_MM",
        "SSRD_J_M2": "SSRD_MJ_M2", "PS_PA": "PS_HPA",
    })


def add_date_column(df: pd.DataFrame) -> pd.DataFrame:
    df.insert(0, "DATE", pd.to_datetime(df[["YEAR", "MONTH"]].assign(DAY=1)))
    return df


def validate(df: pd.DataFrame) -> None:
    assert df.isnull().sum().sum() == 0,                        "Null values found"
    assert df.duplicated(["YEAR", "MONTH", "LAT", "LON"]).sum() == 0, "Duplicate pixel-months found"
    assert (df["TP_MM"] >= 0).all(),                            "Negative precipitation found"
    assert (df["PET_MM"] >= 0).all(),                           "Negative PET found"
    assert df["T2M_C"].between(-10, 50).all(),                  "T2M out of plausible range"
    n_pixels = df.groupby(["YEAR", "MONTH"]).size().unique()
    print(f"Pixels per month: {n_pixels}")
    print("Validation passed.")


def main():
    df = pd.read_csv(RAW_PATH)
    print(f"Loaded : {df.shape}")

    df = convert_units(df)
    df = rename_columns(df)
    df = add_date_column(df)
    df = df.sort_values(["YEAR", "MONTH", "LAT", "LON"]).reset_index(drop=True)
    validate(df)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved  : {OUTPUT_PATH} | {df.shape}")
    print(df.head(3).to_string())


if __name__ == "__main__":
    main()
