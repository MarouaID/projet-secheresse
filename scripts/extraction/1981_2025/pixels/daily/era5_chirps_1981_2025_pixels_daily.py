"""
ERA5-Land + CHIRPS daily extraction for the Haouz plain.
Identical to extract_era5.py but adds CHIRPS precipitation (TP_CHIRPS_MM).

ERA5-Land already contains total_precipitation_sum (TP_M) but CHIRPS is
observation-based (satellite + stations) and is the reference for rainfall
in drought studies over Morocco. Having both allows direct comparison.

Exports one CSV per year to Google Drive under DroughtProject_ERA5Land_CHIRPS/.

Usage:
    python scripts/extraction/1981_2025/pixels/daily/era5_chirps_1981_2025_pixels_daily.py --year 1981
    python scripts/extraction/1981_2025/pixels/daily/era5_chirps_1981_2025_pixels_daily.py --year 1981 --end_year 2025
"""

import argparse
import sys
from pathlib import Path

import ee

sys.path.append(str(Path(__file__).resolve().parents[5]))
from scripts.gee_connection import connect, get_haouz_asset

# ==========================================
# ERA5-LAND BANDS (same as extract_era5.py)
# ==========================================

BANDS = [
    "temperature_2m",
    "temperature_2m_max",
    "temperature_2m_min",
    "dewpoint_temperature_2m",
    "total_precipitation_sum",
    "potential_evaporation_sum",
    "u_component_of_wind_10m",
    "v_component_of_wind_10m",
    "surface_pressure",
    "volumetric_soil_water_layer_1",
    "volumetric_soil_water_layer_2",
    "volumetric_soil_water_layer_3",
    "volumetric_soil_water_layer_4",
    "surface_solar_radiation_downwards_sum",
]

OUTPUT_NAMES = [
    "T2M_K",
    "T2M_MAX_K",
    "T2M_MIN_K",
    "T2M_DEW_K",
    "TP_ERA5_M",       # renamed to distinguish from CHIRPS
    "PET_M",
    "U10",
    "V10",
    "PS_PA",
    "SWVL1",
    "SWVL2",
    "SWVL3",
    "SWVL4",
    "SSRD_J_M2",
]

SELECTORS = ["DATE", "LAT", "LON"] + OUTPUT_NAMES + ["TP_CHIRPS_MM"]


# ==========================================
# VERIFIER LES BANDES ERA5
# ==========================================

def check_bands(era5: ee.ImageCollection) -> None:
    available = ee.Image(era5.first()).bandNames().getInfo()
    missing = [b for b in BANDS if b not in available]
    if missing:
        raise ValueError(f"Bandes indisponibles dans ERA5-Land : {missing}")
    print("Les 14 bandes ERA5-Land sont disponibles.")


# ==========================================
# EXTRACTION PAR ANNEE
# ==========================================

def export_year(year: int, geometry: ee.Geometry, era5: ee.ImageCollection) -> None:

    print(f"Preparation de {year}...")

    start = ee.Date.fromYMD(year, 1, 1)
    end   = start.advance(1, "year")

    # --- ERA5-Land collection ---
    era5_col = era5.filterDate(start, end).select(BANDS, OUTPUT_NAMES)

    # --- CHIRPS daily collection ---
    # CHIRPS unit : mm/day, no conversion needed
    chirps_col = (
        ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY")
        .filterDate(start, end)
        .select(["precipitation"], ["TP_CHIRPS_MM"])
    )

    number_images = era5_col.size().getInfo()
    print("Images ERA5 quotidiennes :", number_images)

    if number_images == 0:
        print("Aucune donnee ERA5 disponible.")
        return

    projection  = ee.Image(era5_col.first()).select(0).projection()
    era5_list   = era5_col.toList(number_images)
    chirps_list = chirps_col.toList(number_images)

    def extract_image(idx):
        idx   = ee.Number(idx)
        era5_image   = ee.Image(era5_list.get(idx))
        chirps_image = ee.Image(chirps_list.get(idx))

        date = ee.Date(era5_image.get("system:time_start")).format("YYYY-MM-dd")

        combined = era5_image.addBands(chirps_image)

        samples = combined.sample(
            region=geometry,
            projection=projection,
            geometries=True,
            dropNulls=True,
            tileScale=4,
        )

        def add_metadata(feature):
            coords = feature.geometry().coordinates()
            return feature.set({"DATE": date, "LON": coords.get(0), "LAT": coords.get(1)})

        return samples.map(add_metadata)

    indices = ee.List.sequence(0, number_images - 1)
    daily_samples = ee.FeatureCollection(indices.map(extract_image)).flatten()

    task = ee.batch.Export.table.toDrive(
        collection=daily_samples,
        description=f"ERA5Land_CHIRPS_Haouz_{year}",
        folder="DroughtProject_ERA5Land_CHIRPS",
        fileNamePrefix=f"era5land_chirps_haouz_{year}",
        fileFormat="CSV",
        selectors=SELECTORS,
    )

    task.start()
    print(f"Export lance pour {year} — Task ID : {task.id}")


# ==========================================
# POINT D'ENTREE
# ==========================================

def main():
    parser = argparse.ArgumentParser(
        description="Extract ERA5-Land + CHIRPS data for the Haouz plain."
    )
    parser.add_argument("--year",     type=int, required=True, help="Start year (ex: 1981)")
    parser.add_argument("--end_year", type=int, default=None,  help="End year inclusive (ex: 2025)")
    args = parser.parse_args()

    connect()
    print("Connexion GEE reussie.")

    geometry = ee.FeatureCollection(get_haouz_asset()).geometry()
    era5     = ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR")

    check_bands(era5)

    end_year = args.end_year if args.end_year else args.year
    for year in range(args.year, end_year + 1):
        export_year(year, geometry, era5)


if __name__ == "__main__":
    main()
