"""
ERA5-Land + CHIRPS monthly extraction for the Haouz plain.
Same as extract_era5_monthly.py but adds CHIRPS precipitation (TP_CHIRPS_MM).

CHIRPS resolution : 0.05 deg (~5km), resampled to ERA5-Land scale (11132m).
CHIRPS unit       : mm/day -> summed to mm/month.

ERA5-Land precipitation (TP_ERA5_MM) is kept for comparison with CHIRPS.

Exports a single CSV: era5land_chirps_haouz_monthly_{start}_{end}.csv

Usage:
    python scripts/extraction/1981_2025/moyenne/monthly/era5_chirps_1981_2025_moyenne_monthly.py
    python scripts/extraction/1981_2025/moyenne/monthly/era5_chirps_1981_2025_moyenne_monthly.py --start_year 1981 --end_year 2025
"""

import argparse
import sys
from pathlib import Path

import ee

sys.path.append(str(Path(__file__).resolve().parents[5]))
from scripts.gee_connection import connect, get_haouz_asset

# ==========================================
# ERA5-LAND BANDS
# ==========================================

MEAN_BANDS = [
    "temperature_2m",
    "temperature_2m_max",
    "temperature_2m_min",
    "dewpoint_temperature_2m",
    "u_component_of_wind_10m",
    "v_component_of_wind_10m",
    "surface_pressure",
    "volumetric_soil_water_layer_1",
    "volumetric_soil_water_layer_2",
    "volumetric_soil_water_layer_3",
    "volumetric_soil_water_layer_4",
]

SUM_BANDS = [
    "total_precipitation_sum",
    "potential_evaporation_sum",
    "surface_solar_radiation_downwards_sum",
]

MEAN_NAMES = [
    "T2M_K",
    "T2M_MAX_K",
    "T2M_MIN_K",
    "T2M_DEW_K",
    "U10",
    "V10",
    "PS_PA",
    "SWVL1",
    "SWVL2",
    "SWVL3",
    "SWVL4",
]

SUM_NAMES = [
    "TP_ERA5_MM",   # ERA5 precip in meters -> converted in cleaning
    "PET_M",
    "SSRD_J_M2",
]

SELECTORS = ["YEAR", "MONTH"] + MEAN_NAMES + SUM_NAMES + ["TP_CHIRPS_MM"]

SCALE = 11132  # ERA5-Land native resolution (~0.1 deg)


# ==========================================
# CONSTRUCTION DE LA COLLECTION MENSUELLE
# ==========================================

def build_monthly_collection(
    era5: ee.ImageCollection,
    chirps: ee.ImageCollection,
    geometry: ee.Geometry,
    start_year: int,
    end_year: int,
) -> ee.FeatureCollection:

    year_month_pairs = [
        [y, m]
        for y in range(start_year, end_year + 1)
        for m in range(1, 13)
    ]

    def process_month(y_m):
        y_m   = ee.List(y_m)
        year  = ee.Number(y_m.get(0)).toInt()
        month = ee.Number(y_m.get(1)).toInt()

        start = ee.Date.fromYMD(year, month, 1)
        end   = start.advance(1, "month")

        # ERA5-Land aggregation
        monthly_mean = (
            era5.filterDate(start, end)
            .select(MEAN_BANDS, MEAN_NAMES)
            .mean()
        )

        monthly_sum = (
            era5.filterDate(start, end)
            .select(SUM_BANDS, SUM_NAMES)
            .sum()
        )

        era5_image = monthly_mean.addBands(monthly_sum)

        # CHIRPS aggregation : sum of daily mm -> mm/month
        chirps_monthly = (
            chirps.filterDate(start, end)
            .select(["precipitation"], ["TP_CHIRPS_MM"])
            .sum()
        )

        combined = era5_image.addBands(chirps_monthly)

        stats = combined.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=geometry,
            scale=SCALE,
            maxPixels=1e9,
        )

        return ee.Feature(None, stats).set({"YEAR": year, "MONTH": month})

    return ee.FeatureCollection(ee.List(year_month_pairs).map(process_month))


# ==========================================
# EXPORT VERS DRIVE
# ==========================================

def export_monthly(start_year: int, end_year: int) -> None:

    connect()
    print("Connexion GEE reussie.")

    geometry = ee.FeatureCollection(get_haouz_asset()).geometry()
    era5     = ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR")
    chirps   = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY")

    print(f"Construction de la collection mensuelle ERA5+CHIRPS {start_year}-{end_year}...")

    monthly_fc = build_monthly_collection(era5, chirps, geometry, start_year, end_year)

    filename = f"era5land_chirps_haouz_monthly_{start_year}_{end_year}"

    task = ee.batch.Export.table.toDrive(
        collection=monthly_fc,
        description=filename,
        folder="DroughtProject_ERA5Land",
        fileNamePrefix=filename,
        fileFormat="CSV",
        selectors=SELECTORS,
    )

    task.start()
    print(f"Export lance — Task ID : {task.id}")
    print(f"Fichier : DroughtProject_ERA5Land/{filename}.csv")


# ==========================================
# POINT D'ENTREE
# ==========================================

def main():
    parser = argparse.ArgumentParser(
        description="Extract ERA5-Land + CHIRPS monthly data for the Haouz plain."
    )
    parser.add_argument("--start_year", type=int, default=1981)
    parser.add_argument("--end_year",   type=int, default=2025)
    args = parser.parse_args()

    export_monthly(args.start_year, args.end_year)


if __name__ == "__main__":
    main()
