"""
Lecture et nettoyage des fichiers JOURNALIERS ERA5-Land de l'equipe
(plaine du Haouz, un pixel d'environ 9 km par ligne).

Les fichiers viennent du Drive de l'equipe (src/telecharger_era5_drive.py) et
ont ete produits par scripts/era5/extract_era5.py (branche "temperature").

Colonnes brutes -> colonnes d'equipe (avec l'unite dans le nom)
---------------------------------------------------------------
    SSRD_J_M2  (J/m2/jour)   -> rs_mj_m2      / 1e6
    T2M_MAX_K  (Kelvin)      -> tmax_c        - 273,15
    T2M_MIN_K  (Kelvin)      -> tmin_c        - 273,15
    T2M_K      (Kelvin)      -> tmoy_c        - 273,15
    T2M_DEW_K  (Kelvin)      -> tdew_c        - 273,15
    U10, V10   (m/s, 10 m)   -> vent_2m_ms    racine(U10^2 + V10^2) x 0,748
    PS_PA      (Pa)          -> pression_kpa  / 1000
    TP_M       (m/jour)      -> precip_mm     x 1000

Choix faits (a ecrire noir sur blanc)
-------------------------------------
- Vent : ERA5-Land donne deux composantes (est-ouest U10, nord-sud V10).
  La vitesse est calculee CHAQUE JOUR avant toute moyenne, sinon un vent
  d'est et un vent d'ouest s'annulent. Limite restante : U10 et V10 sont deja
  des moyennes de la journee, la vitesse reste un peu sous-estimee les jours
  ou le vent tourne.
- Vent a 10 m -> 2 m : FAO-56 equation 47, u2 = u10 x 4,87 / ln(67,8 x 10 - 5,42).
- PET_M (evaporation potentielle d'ERA5) n'est PAS utilisee : ce n'est pas
  une ETo FAO (environ 9 mm/jour en moyenne, irrealiste).
- Une valeur physiquement impossible est videe (case vide) et comptee.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.fao56 import rayonnement_extraterrestre

DOSSIER_ERA5 = Path("data/raw/era5")

# FAO-56, equation 47, pour un vent mesure a 10 m.
FACTEUR_VENT_10M_VERS_2M = 4.87 / np.log(67.8 * 10 - 5.42)

COLONNES = ["date", "lat", "lon", "rs_mj_m2", "tmax_c", "tmin_c", "tmoy_c",
            "tdew_c", "vent_2m_ms", "pression_kpa", "precip_mm"]


def charger_annees(debut: int, fin: int, dossier: Path = DOSSIER_ERA5) -> pd.DataFrame:
    """Lit et assemble les fichiers era5land_haouz_AAAA.csv de debut a fin."""
    tableaux = []
    for annee in range(debut, fin + 1):
        chemin = dossier / f"era5land_haouz_{annee}.csv"
        if not chemin.exists():
            raise FileNotFoundError(f"{chemin} manquant : lancer python -m src.telecharger_era5_drive")
        tableaux.append(pd.read_csv(chemin))
    return pd.concat(tableaux, ignore_index=True)


def convertir_unites(brut: pd.DataFrame) -> pd.DataFrame:
    """Passe des unites ERA5 aux unites de l'equipe (voir le tableau en haut)."""
    df = pd.DataFrame({
        "date": pd.to_datetime(brut["DATE"]),
        # Les coordonnees ont du bruit d'arrondi (31.799999999999997) : 2 decimales.
        "lat": brut["LAT"].round(2),
        "lon": brut["LON"].round(2),
        "rs_mj_m2": brut["SSRD_J_M2"] / 1e6,
        "tmax_c": brut["T2M_MAX_K"] - 273.15,
        "tmin_c": brut["T2M_MIN_K"] - 273.15,
        "tmoy_c": brut["T2M_K"] - 273.15,
        "tdew_c": brut["T2M_DEW_K"] - 273.15,
        "vent_2m_ms": np.hypot(brut["U10"], brut["V10"]) * FACTEUR_VENT_10M_VERS_2M,
        "pression_kpa": brut["PS_PA"] / 1000,
        "precip_mm": brut["TP_M"] * 1000,
    })
    return df.sort_values(["lat", "lon", "date"]).reset_index(drop=True)


def altitude_depuis_pression(pression_kpa):
    """Altitude (m) retrouvee a partir de la pression, FAO-56 equation 7 inversee.

    P = 101,3 x ((293 - 0,0065 z) / 293)^5,26  =>  z = 293/0,0065 x (1 - (P/101,3)^(1/5,26))
    Sert pour Rso, qui depend un peu de l'altitude.
    """
    p = np.asarray(pression_kpa, dtype=float)
    return 293 / 0.0065 * (1 - (p / 101.3) ** (1 / 5.26))


def regles_physiques(df: pd.DataFrame, ra) -> dict:
    """{nom de la regle: (colonnes a vider, masque des lignes impossibles)}"""
    rs, tmin, tmoy, tmax = df["rs_mj_m2"], df["tmin_c"], df["tmoy_c"], df["tmax_c"]
    return {
        "0 <= Rs <= Ra": (["rs_mj_m2"], (rs < 0) | (rs > ra)),
        "Tmin <= Tmoy <= Tmax": (["tmin_c", "tmoy_c", "tmax_c"], (tmin > tmoy) | (tmoy > tmax)),
        "-30 <= T <= 55 degC": (["tmin_c", "tmoy_c", "tmax_c"], (tmin < -30) | (tmax > 55)),
        "point de rosee <= Tmax": (["tdew_c"], df["tdew_c"] > tmax),
        "0 <= vent <= 40 m/s": (["vent_2m_ms"], (df["vent_2m_ms"] < 0) | (df["vent_2m_ms"] > 40)),
        "50 <= pression <= 110 kPa": (["pression_kpa"], (df["pression_kpa"] < 50) | (df["pression_kpa"] > 110)),
        "pluie >= 0": (["precip_mm"], df["precip_mm"] < 0),
    }


def appliquer_regles(df: pd.DataFrame):
    """Vide les valeurs impossibles. Renvoie (tableau propre, lignes rejetees par regle)."""
    ra = rayonnement_extraterrestre(df["lat"].to_numpy(), df["date"].dt.dayofyear.to_numpy())
    propre = df.copy()
    rapport = {}
    for nom, (colonnes, masque) in regles_physiques(df, ra).items():
        rapport[nom] = int(masque.sum())
        propre.loc[masque, colonnes] = np.nan
    return propre, pd.Series(rapport, name="lignes_rejetees")


def charger_propre(debut: int, fin: int, dossier: Path = DOSSIER_ERA5):
    """Lecture + conversion + controles + altitude de chaque pixel.

    Returns
    -------
    (pandas.DataFrame, pandas.Series)
        Tableau journalier propre (une ligne par jour et par pixel, avec la
        colonne altitude_m) et le rapport des valeurs rejetees.
    """
    df = convertir_unites(charger_annees(debut, fin, dossier))
    df, rapport = appliquer_regles(df)
    altitude = df.groupby(["lat", "lon"])["pression_kpa"].transform("mean")
    df["altitude_m"] = altitude_depuis_pression(altitude)
    return df, rapport
