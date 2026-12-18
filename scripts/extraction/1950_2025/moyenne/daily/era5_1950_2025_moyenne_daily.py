"""
ERA5-Land daily extraction, spatial mean over the Haouz plain (1950-2025).
Each row = 1 day, one value for the whole Haouz (no LAT/LON).
Exports a single CSV to Google Drive: era5land_haouz_moyenne_daily_1950_2025.csv

Units are the raw ERA5-Land ones (K, m, J/m2, Pa): conversion is done in cleaning.

Usage:
    python scripts/extraction/1950_2025/moyenne/daily/era5_1950_2025_moyenne_daily.py
    python scripts/extraction/1950_2025/moyenne/daily/era5_1950_2025_moyenne_daily.py --start_year 1950 --end_year 2025
"""

import argparse
import sys
from pathlib import Path

import ee

sys.path.append(str(Path(__file__).resolve().parents[5]))
from scripts.gee_connection import connect, get_haouz_asset

BANDS = [
    "temperature_2m", "temperature_2m_max", "temperature_2m_min",
    "dewpoint_temperature_2m", "total_precipitation_sum",
    "potential_evaporation_sum", "u_component_of_wind_10m",
    "v_component_of_wind_10m", "surface_pressure",
    "volumetric_soil_water_layer_1", "volumetric_soil_water_layer_2",
    "volumetric_soil_water_layer_3", "volumetric_soil_water_layer_4",
    "surface_solar_radiation_downwards_sum",
]

OUTPUT_NAMES = [
    "T2M_K", "T2M_MAX_K", "T2M_MIN_K", "T2M_DEW_K",
    "TP_M", "PET_M", "U10", "V10", "PS_PA",
    "SWVL1", "SWVL2", "SWVL3", "SWVL4", "SSRD_J_M2",
]


def build_daily_mean(era5, geometry, start_year, end_year):

    collection = (
        era5.filterDate(f"{start_year}-01-01", f"{end_year + 1}-01-01")
        .select(BANDS, OUTPUT_NAMES)
    )

    def process_day(image):
        # Sans "scale" : GEE utilise la grille native ERA5-Land de l'image
        stats = image.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=geometry,
            maxPixels=1e9,
        )
        return ee.Feature(None, stats).set("DATE", image.date().format("YYYY-MM-dd"))

    return ee.FeatureCollection(collection.map(process_day))


def export_daily(start_year, end_year):
    connect()
    print("Connexion GEE reussie.")

    geometry = ee.FeatureCollection(get_haouz_asset()).geometry()
    era5     = ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR")

    print(f"Construction moyenne journaliere {start_year}-{end_year}...")

    fc       = build_daily_mean(era5, geometry, start_year, end_year)
    filename = f"era5land_haouz_moyenne_daily_{start_year}_{end_year}"

    task = ee.batch.Export.table.toDrive(
        collection=fc,
        description=filename,
        folder="DroughtProject_ERA5Land",
        fileNamePrefix=filename,
        fileFormat="CSV",
        selectors=["DATE"] + OUTPUT_NAMES,
    )
    task.start()
    print(f"Export lance — Task ID : {task.id}")
    print(f"Fichier : DroughtProject_ERA5Land/{filename}.csv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start_year", type=int, default=1950)
    parser.add_argument("--end_year",   type=int, default=2025)
    args = parser.parse_args()
    export_daily(args.start_year, args.end_year)


if __name__ == "__main__":
    main()
