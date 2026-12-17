"""
ERA5-Land monthly extraction per pixel for the Haouz plain (1950-2025).
Each row = 1 pixel x 1 month, with LAT/LON coordinates.
Exports a single CSV to Google Drive: era5land_haouz_pixels_monthly_1950_2025_v2.csv

Usage:
    python scripts/extraction/1950_2025/haouz_pixels/monthly/extract_era5_pixels_monthly.py
    python scripts/extraction/1950_2025/haouz_pixels/monthly/extract_era5_pixels_monthly.py --start_year 1950 --end_year 2025
"""

import argparse
import sys
from pathlib import Path

import ee

sys.path.append(str(Path(__file__).resolve().parents[5]))
from scripts.gee_connection import connect, get_haouz_asset

MEAN_BANDS = [
    "temperature_2m", "temperature_2m_max", "temperature_2m_min",
    "dewpoint_temperature_2m", "u_component_of_wind_10m",
    "v_component_of_wind_10m", "surface_pressure",
    "volumetric_soil_water_layer_1", "volumetric_soil_water_layer_2",
    "volumetric_soil_water_layer_3", "volumetric_soil_water_layer_4",
]

SUM_BANDS = [
    "total_precipitation_sum", "potential_evaporation_sum",
    "surface_solar_radiation_downwards_sum",
]

MEAN_NAMES = [
    "T2M_K", "T2M_MAX_K", "T2M_MIN_K", "T2M_DEW_K",
    "U10", "V10", "PS_PA",
    "SWVL1", "SWVL2", "SWVL3", "SWVL4",
]

SUM_NAMES = ["TP_M", "PET_M", "SSRD_J_M2"]

ALL_NAMES = MEAN_NAMES + SUM_NAMES
SELECTORS = ["YEAR", "MONTH", "LAT", "LON"] + ALL_NAMES


def build_monthly_pixels(era5, geometry, start_year, end_year):

    # .mean() et .sum() perdent la grille ERA5-Land : on la reprend de l'image d'origine
    projection = ee.Image(era5.first()).select("temperature_2m").projection()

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

        image = monthly_mean.addBands(monthly_sum)

        samples = image.sample(
            region=geometry,
            projection=projection,
            geometries=True,
            dropNulls=True,
            tileScale=4,
        )

        def add_metadata(feature):
            coords = feature.geometry().coordinates()
            return feature.set({
                "YEAR": year, "MONTH": month,
                "LON": coords.get(0), "LAT": coords.get(1),
            })

        return samples.map(add_metadata)

    return ee.FeatureCollection(
        ee.List(year_month_pairs).map(process_month)
    ).flatten()


def export_monthly(start_year, end_year):
    connect()
    print("Connexion GEE reussie.")

    geometry = ee.FeatureCollection(get_haouz_asset()).geometry()
    era5     = ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR")

    print(f"Construction pixels mensuels {start_year}-{end_year}...")

    fc       = build_monthly_pixels(era5, geometry, start_year, end_year)
    filename = f"era5land_haouz_pixels_monthly_{start_year}_{end_year}_v2"

    task = ee.batch.Export.table.toDrive(
        collection=fc,
        description=filename,
        folder="DroughtProject_ERA5Land",
        fileNamePrefix=filename,
        fileFormat="CSV",
        selectors=SELECTORS,
    )
    task.start()
    print(f"Export lance — Task ID : {task.id}")
    print(f"Fichier : DroughtProject_ERA5Land/{filename}.csv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start_year", type=int, default=1950)
    parser.add_argument("--end_year",   type=int, default=2025)
    args = parser.parse_args()
    export_monthly(args.start_year, args.end_year)


if __name__ == "__main__":
    main()
