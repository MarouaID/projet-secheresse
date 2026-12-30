"""
Features de temperature, plaine du Haouz, pas mensuel, 1981-2025.

Entree
------
    data/processed/era5land_haouz_pixels_monthly_1981_2025_clean.csv
    (ERA5-Land, 64 pixels de 0,1 degre, temperatures deja en degC)

Sortie
------
    data/processed/features/features_temperature_haouz_mensuel.csv
    Une ligne = un mois (540 lignes), cle de jointure DATE (AAAA-MM-01).

Regles (contrat de l'equipe)
----------------------------
1. Moyenne des 64 pixels pour chaque mois (pas l'ancien fichier "moyenne",
   dont la pluie est fausse de 13 %).
2. Aucune information future : la valeur du mois t n'utilise que t et les
   mois d'avant. Verifie par tests/test_features_temperature.py.
3. Normales calculees sur 1981-2010 seulement ; seuil "mois chaud" calcule
   sur la periode d'entrainement 1981-2015 seulement.
4. Case vide = valeur inconnue (debut des moyennes glissantes), jamais 0.

Remplace temperature_features.py et pixels_monthly/..., qui utilisaient la
moyenne de l'annee entiere (T_ANNUAL_MEAN, T_HEAT_CUMUL) et un seuil calcule
sur toute la periode : ces deux choix font entrer le futur dans les features.

Utilisation (depuis la racine du projet)
----------------------------------------
    python scripts/features/temperature/haouz_mensuel/features_temperature_haouz_mensuel.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ENTREE = Path("data/processed/era5land_haouz_pixels_monthly_1981_2025_clean.csv")
SORTIE = Path("data/processed/features/features_temperature_haouz_mensuel.csv")

DEBUT, FIN = "1981-01-01", "2025-12-01"
NORMALE = (1981, 2010)      # periode des normales (comme humidite et rayonnement)
FIN_TRAIN = 2015            # le seuil "mois chaud" ne voit que l'entrainement
N_PIXELS = 64
QUANTILE_CHAUD = 0.90       # mois chaud = anomalie de Tmax dans les 10 % les plus forts

COLONNES = [
    "DATE",
    # valeurs du mois (contexte, utiles pour l'ETo de Hargreaves)
    "T2M_C", "T2M_MAX_C", "T2M_MIN_C",
    # features
    "T_AMPLITUDE_C", "T_ANOM_C", "TMAX_ANOM_C",
    "T_ANOM_ROLL3_C", "T_ANOM_ROLL12_C", "T_HOT_MONTH", "T_HOT_CONSEC",
]


def moyenne_haouz(pixels: pd.DataFrame) -> pd.DataFrame:
    """Moyenne des pixels pour chaque mois, sur la liste complete des mois."""
    n = pixels.groupby("DATE")["LAT"].size()
    if (n != N_PIXELS).any():
        raise ValueError(f"mois avec un nombre de pixels different de {N_PIXELS} : {n[n != N_PIXELS].to_dict()}")
    m = pixels.groupby("DATE")[["T2M_C", "T2M_MAX_C", "T2M_MIN_C"]].mean()
    tous = pd.date_range(DEBUT, FIN, freq="MS")
    manquants = tous.difference(m.index)
    if len(manquants):
        raise ValueError(f"mois manquants : {list(manquants[:5])}")
    return m.reindex(tous).rename_axis("DATE")


def normale_par_mois(serie: pd.Series) -> pd.Series:
    """Normale de chaque mois du calendrier (1981-2010), repetee sur toute la serie."""
    dans = (serie.index.year >= NORMALE[0]) & (serie.index.year <= NORMALE[1])
    clim = serie[dans].groupby(serie.index[dans].month).mean()
    return pd.Series(clim.reindex(serie.index.month).to_numpy(), index=serie.index)


def glissante(serie: pd.Series, k: int) -> pd.Series:
    """Moyenne du mois et des k-1 mois d'avant ; vide tant que k mois n'existent pas."""
    return serie.rolling(k, min_periods=k).mean()


def mois_consecutifs(indicateur: pd.Series) -> pd.Series:
    """Nombre de mois chauds d'affilee jusqu'au mois t (0 si le mois t n'est pas chaud)."""
    compte, sortie = 0, []
    for v in indicateur.to_numpy():
        compte = compte + 1 if v == 1 else 0
        sortie.append(compte)
    return pd.Series(sortie, index=indicateur.index)


def construire(m: pd.DataFrame) -> pd.DataFrame:
    """Calcule toutes les features a partir de la moyenne mensuelle du Haouz."""
    f = m.copy()
    f["T_AMPLITUDE_C"] = f["T2M_MAX_C"] - f["T2M_MIN_C"]
    f["T_ANOM_C"] = f["T2M_C"] - normale_par_mois(f["T2M_C"])
    f["TMAX_ANOM_C"] = f["T2M_MAX_C"] - normale_par_mois(f["T2M_MAX_C"])
    f["T_ANOM_ROLL3_C"] = glissante(f["T_ANOM_C"], 3)
    f["T_ANOM_ROLL12_C"] = glissante(f["T_ANOM_C"], 12)

    train = f.index.year <= FIN_TRAIN
    seuil = f.loc[train, "TMAX_ANOM_C"].quantile(QUANTILE_CHAUD)
    f["T_HOT_MONTH"] = (f["TMAX_ANOM_C"] > seuil).astype(int)
    f["T_HOT_CONSEC"] = mois_consecutifs(f["T_HOT_MONTH"])
    return f.reset_index()[COLONNES]


def controler(f: pd.DataFrame) -> None:
    """Arrete le programme si le fichier ne respecte pas le contrat."""
    assert len(f) == 540, f"{len(f)} lignes au lieu de 540"
    assert f["DATE"].is_unique, "dates en double"
    assert f["DATE"].diff().dropna().dt.days.between(28, 31).all(), "mois non consecutifs"
    vides_permis = {"T_ANOM_ROLL3_C": 2, "T_ANOM_ROLL12_C": 11}
    for col in COLONNES[1:]:
        attendu = vides_permis.get(col, 0)
        assert f[col].isna().sum() == attendu, f"{col} : {f[col].isna().sum()} cases vides, attendu {attendu}"
    assert f["T2M_C"].between(0, 40).all(), "temperature moyenne hors de 0-40 degC"
    assert (f["T2M_MAX_C"] >= f["T2M_MIN_C"]).all(), "Tmax < Tmin"
    normale = f["DATE"].dt.year.between(*NORMALE)
    assert abs(f.loc[normale, "T_ANOM_C"].mean()) < 1e-9, "anomalie non centree sur la normale"


def main() -> None:
    pixels = pd.read_csv(ENTREE, parse_dates=["DATE"], usecols=["DATE", "LAT", "LON", "T2M_C", "T2M_MAX_C", "T2M_MIN_C"])
    f = construire(moyenne_haouz(pixels))
    controler(f)
    SORTIE.parent.mkdir(parents=True, exist_ok=True)
    f.to_csv(SORTIE, index=False, date_format="%Y-%m-%d", float_format="%.4f")
    train = f["DATE"].dt.year <= FIN_TRAIN
    print(f"OK : {SORTIE} ({len(f)} mois, {f['DATE'].min():%Y-%m} -> {f['DATE'].max():%Y-%m})")
    print(f"Temperature moyenne {f['T2M_C'].mean():.2f} degC ; anomalie 2021-2025 {f.loc[f['DATE'].dt.year >= 2021, 'T_ANOM_C'].mean():+.2f} degC")
    print(f"Mois chauds : {f.loc[train, 'T_HOT_MONTH'].mean():.0%} jusqu'en {FIN_TRAIN}, "
          f"{f.loc[f['DATE'].dt.year >= 2021, 'T_HOT_MONTH'].mean():.0%} en 2021-2025")


if __name__ == "__main__":
    main()
