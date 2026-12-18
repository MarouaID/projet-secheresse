"""
ERA5-Land pixels daily cleaning (1981-2025).
Reads all annual files era5land_haouz_pixels_1981_YYYY.csv, concatenates
and applies unit conversions.

Conversions:
    T2M_K, T2M_MAX_K, T2M_MIN_K, T2M_DEW_K : K      -> °C    (- 273.15)
    TP_M                                      : m      -> mm    (* 1000)
    PET_M                                     : m      -> mm    (* -1000)
    SSRD_J_M2                                 : J/m²   -> MJ/m² (/ 1e6)
    PS_PA                                     : Pa     -> hPa   (/ 100)

Output: data/processed/era5land_haouz_pixels_daily_1981_2025_clean.csv

Usage:
    python scripts/cleaning/1981_2025/pixels/clean_pixels_daily.py
"""

from pathlib import Path
import pandas as pd

EXPORTS_DIR   = Path("data/exports")
PROCESSED_DIR = Path("data/processed")
OUTPUT_PATH   = PROCESSED_DIR / "era5land_haouz_pixels_daily_1981_2025_clean.csv"
START_YEAR    = 1981
END_YEAR      = 2025


def load_all(exports_dir: Path) -> pd.DataFrame:
    dfs = []
    for year in range(START_YEAR, END_YEAR + 1):
        path = exports_dir / f"era5land_haouz_pixels_1981_{year}.csv"
        if not path.exists():
            print(f"  WARNING: missing {path.name}")
            continue
        dfs.append(pd.read_csv(path, parse_dates=["DATE"]))
    df = pd.concat(dfs, ignore_index=True)
    print(f"Loaded : {len(dfs)} files | {df.shape}")
    return df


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


def validate(df: pd.DataFrame) -> None:
    assert df.isnull().sum().sum() == 0,                       "Null values found"
    assert df.duplicated(["DATE", "LAT", "LON"]).sum() == 0,   "Duplicate pixel-days found"
    assert (df["TP_MM"] >= 0).all(),                           "Negative precipitation found"
    assert (df["PET_MM"] >= 0).all(),                          "Negative PET found"
    assert df["T2M_C"].between(-10, 50).all(),                 "T2M out of plausible range"
    print("Validation passed.")


def main():
    df = load_all(EXPORTS_DIR)
    df = convert_units(df)
    df = rename_columns(df)
    df = df.sort_values(["DATE", "LAT", "LON"]).reset_index(drop=True)
    validate(df)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved  : {OUTPUT_PATH} | {df.shape}")
    print(df.head(3).to_string())


if __name__ == "__main__":
    main()
