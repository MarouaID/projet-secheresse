import pandas as pd
import numpy as np

INPUT  = "data/processed/era5land_haouz_monthly_clean.csv"
OUTPUT = "data/processed/temperature_features.csv"

df = pd.read_csv(INPUT, parse_dates=["DATE"])
df = df.sort_values(["YEAR", "MONTH"]).reset_index(drop=True)

# --- features de base ---
df["T_AMPLITUDE"]   = df["T2M_MAX_C"] - df["T2M_MIN_C"]
df["T_ANNUAL_MEAN"] = df.groupby("YEAR")["T2M_C"].transform("mean")

# --- anomalie mensuelle (référence 1981-2010) ---
ref = df[df["YEAR"] <= 2010].groupby("MONTH")["T2M_C"].mean().rename("T_CLIM")
df  = df.merge(ref, on="MONTH", how="left")
df["T_ANOMALY"] = df["T2M_C"] - df["T_CLIM"]

# --- moyennes glissantes ---
df["T_ROLL3"]  = df["T2M_C"].rolling(3,  min_periods=1).mean()
df["T_ROLL12"] = df["T2M_C"].rolling(12, min_periods=1).mean()
df["T_DIFF_ROLL12"] = df["T2M_C"] - df["T_ROLL12"]

# --- stress thermique (seuil 95e percentile de T2M_MAX) ---
seuil = df["T2M_MAX_C"].quantile(0.95)
df["T_HOT_MONTH"] = (df["T2M_MAX_C"] > seuil).astype(int)

def consecutive_hot(series):
    result, count = [], 0
    for v in series:
        count = count + 1 if v == 1 else 0
        result.append(count)
    return result

df["T_HOT_CONSEC"] = consecutive_hot(df["T_HOT_MONTH"].values)
df["T_HEAT_CUMUL"] = df.groupby("YEAR")["T2M_C"].transform("sum")

# --- encodage cyclique du mois ---
df["MONTH_SIN"] = np.sin(2 * np.pi * df["MONTH"] / 12)
df["MONTH_COS"] = np.cos(2 * np.pi * df["MONTH"] / 12)

# --- saison ---
saison_map = {12: "DJF", 1: "DJF", 2: "DJF",
              3: "MAM", 4: "MAM", 5: "MAM",
              6: "JJA", 7: "JJA", 8: "JJA",
              9: "SON", 10: "SON", 11: "SON"}
df["SEASON"] = df["MONTH"].map(saison_map)

cols = ["DATE", "YEAR", "MONTH", "SEASON",
        "T2M_C", "T2M_MAX_C", "T2M_MIN_C",
        "T_AMPLITUDE", "T_ANNUAL_MEAN", "T_CLIM", "T_ANOMALY",
        "T_ROLL3", "T_ROLL12", "T_DIFF_ROLL12",
        "T_HOT_MONTH", "T_HOT_CONSEC", "T_HEAT_CUMUL",
        "MONTH_SIN", "MONTH_COS"]

df[cols].to_csv(OUTPUT, index=False)
print(f"Saved: {OUTPUT}")
print(df[cols].head(12).to_string())
