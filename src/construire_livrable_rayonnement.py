"""
Livrable de la partie "rayonnement" : les features a donner a l'equipe.

Meme format que les features d'humidite (branche Humidite) et de temperature :
noms de colonnes en MAJUSCULES avec l'unite, cle DATE (AAAA-MM-01) + YEAR +
MONTH, une version par case et une version moyenne du Haouz, dossier
data/processed/features/.

Trois fichiers
--------------
1. rayonnement_mensuel_cases.csv
   Une ligne = une case ERA5-Land (~9 km) x un mois. Cle : DATE, LAT, LON.
2. rayonnement_mensuel_haouz.csv
   Une ligne = un mois, moyenne des 64 cases de la plaine. Cle : DATE.
3. rayonnement_sensibilite_par_mois.csv
   12 lignes, une par mois du calendrier : le tableau pratique pour
   l'irrigation (module Cultures).

Entrees (produites par les etapes precedentes)
----------------------------------------------
    data/processed/era5_mensuel_pixels.csv      (src/calculer_eto_era5.py,
                                                 avec la colonne jours_nuageux)
    data/processed/effet_rayonnement_haouz.csv  (src/effet_rayonnement.py)

Regle anti-fuite
----------------
Les "normales" sont calculees sur 1981-2010 seulement (comme la temperature
et l'humidite). Les moyennes sur 3 mois n'utilisent que le mois en cours et
les 2 mois d'avant, et seulement s'ils se suivent vraiment.

Utilisation (depuis la racine du projet)
----------------------------------------
    python -m src.construire_livrable_rayonnement
Le detail des colonnes est dans docs/features_rayonnement.md.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.fao56 import rayonnement_extraterrestre

ENTREE_PIXELS = Path("data/processed/era5_mensuel_pixels.csv")
ENTREE_EFFET = Path("data/processed/effet_rayonnement_haouz.csv")
DOSSIER_SORTIE = Path("data/processed/features")
SORTIE_CASES = DOSSIER_SORTIE / "rayonnement_mensuel_cases.csv"
SORTIE_HAOUZ = DOSSIER_SORTIE / "rayonnement_mensuel_haouz.csv"
SORTIE_SENSIBILITE = DOSSIER_SORTIE / "rayonnement_sensibilite_par_mois.csv"

DEBUT_NORMALE, FIN_NORMALE = 1981, 2010
LATITUDE_HAOUZ = 31.55     # latitude moyenne des 64 cases

NOMS_MOIS = ["janvier", "fevrier", "mars", "avril", "mai", "juin", "juillet",
             "aout", "septembre", "octobre", "novembre", "decembre"]


# ----------------------------------------------------------------------------
# CALCULS
# ----------------------------------------------------------------------------

def ra_moyen_du_mois(dates, latitudes) -> np.ndarray:
    """Soleil maximum possible (Ra), en moyenne sur les jours du mois (MJ/m2/jour).

    dates : 1er du mois de chaque ligne ; latitudes : latitude de chaque ligne.
    Le calcul est fait une seule fois par couple (mois, latitude).
    """
    lignes = pd.DataFrame({"DATE": pd.to_datetime(dates), "LAT": np.asarray(latitudes, dtype=float)})
    couples = lignes.drop_duplicates().reset_index(drop=True)
    valeurs = []
    for debut, lat in zip(couples["DATE"], couples["LAT"]):
        jours = pd.date_range(debut, debut + pd.offsets.MonthEnd(0), freq="D")
        valeurs.append(rayonnement_extraterrestre(lat, jours.dayofyear.to_numpy()).mean())
    couples["RA"] = valeurs
    return lignes.merge(couples, on=["DATE", "LAT"], how="left")["RA"].to_numpy()


def normale_par_mois(f: pd.DataFrame, valeurs, cles: list, debut: int, fin: int) -> np.ndarray:
    """Pour chaque ligne, la moyenne de `valeurs` pour le meme mois du calendrier
    (et la meme case), calculee sur les annees debut a fin seulement."""
    groupes = cles + ["MONTH"]
    t = f[groupes + ["YEAR"]].assign(v=np.asarray(valeurs, dtype=float))
    reference = t[t["YEAR"].between(debut, fin)].groupby(groupes)["v"].mean().rename("normale").reset_index()
    return t.merge(reference, on=groupes, how="left")["normale"].to_numpy()


def moyenne_3_mois(f: pd.DataFrame, colonne: str, cles: list) -> pd.Series:
    """Moyenne du mois en cours et des 2 precedents, seulement si les 3 mois se suivent."""
    num_mois = f["YEAR"] * 12 + f["MONTH"]
    if cles:
        il_y_a_2_mois = num_mois - num_mois.groupby([f[c] for c in cles]).shift(2)
        moyenne3 = f.groupby(cles)[colonne].transform(lambda s: s.rolling(3, min_periods=3).mean())
    else:
        il_y_a_2_mois = num_mois - num_mois.shift(2)
        moyenne3 = f[colonne].rolling(3, min_periods=3).mean()
    return moyenne3.where(il_y_a_2_mois == 2)


def construire_features(base: pd.DataFrame, cles: list,
                        debut_normale: int = DEBUT_NORMALE, fin_normale: int = FIN_NORMALE) -> pd.DataFrame:
    """Features du rayonnement, une ligne par mois (et par case si cles = ["LAT", "LON"]).

    base : colonnes DATE, LAT (et LON pour les cases), rs_mj_m2, jours_nuageux,
           eto_mm, eto_soleil_mm, eto_hg_mm, n_jours.
    """
    b = base.sort_values(cles + ["DATE"]).reset_index(drop=True)
    f = pd.DataFrame({"DATE": b["DATE"], "YEAR": b["DATE"].dt.year, "MONTH": b["DATE"].dt.month})
    for cle in cles:
        f[cle] = b[cle]

    # Le soleil, et son ecart a la normale 1981-2010.
    f["RS_MEAN_MJM2"] = b["rs_mj_m2"]
    f["RS_NORMAL_MJM2"] = normale_par_mois(f, b["rs_mj_m2"], cles, debut_normale, fin_normale)
    f["RS_ANOM_PCT"] = 100 * (f["RS_MEAN_MJM2"] / f["RS_NORMAL_MJM2"] - 1)
    f["RS_ANOM_ROLL3_PCT"] = moyenne_3_mois(f, "RS_ANOM_PCT", cles)

    # Les nuages : indice de clarte et nombre de jours nuageux.
    latitudes = f["LAT"] if "LAT" in f.columns else np.full(len(f), LATITUDE_HAOUZ)
    f["CLEARNESS_INDEX"] = f["RS_MEAN_MJM2"] / ra_moyen_du_mois(f["DATE"], latitudes)
    f["CLOUDY_DAYS"] = b["jours_nuageux"]

    # La demande en eau (ETo), et son ecart a la normale 1981-2010.
    f["ETO_MM"] = b["eto_mm"]
    eto_normale = normale_par_mois(f, b["eto_mm"], cles, debut_normale, fin_normale)
    f["ETO_ANOM_PCT"] = 100 * (f["ETO_MM"] / eto_normale - 1)
    f["ETO_ANOM_ROLL3_PCT"] = moyenne_3_mois(f, "ETO_ANOM_PCT", cles)
    f["ETO_RAD_MM"] = b["eto_soleil_mm"]
    f["RAD_SHARE_ETO"] = f["ETO_RAD_MM"] / f["ETO_MM"]
    f["ETO_HG_MM"] = b["eto_hg_mm"]

    # Controle.
    f["N_DAYS"] = b["n_jours"]
    f["MONTH_COMPLETE"] = f["N_DAYS"] == f["DATE"].dt.days_in_month

    ordre = ["DATE", "YEAR", "MONTH"] + cles + [
        "RS_MEAN_MJM2", "RS_NORMAL_MJM2", "RS_ANOM_PCT", "RS_ANOM_ROLL3_PCT",
        "CLEARNESS_INDEX", "CLOUDY_DAYS",
        "ETO_MM", "ETO_ANOM_PCT", "ETO_ANOM_ROLL3_PCT", "ETO_RAD_MM", "RAD_SHARE_ETO", "ETO_HG_MM",
        "N_DAYS", "MONTH_COMPLETE"]
    return f[ordre]


def base_haouz(pixels: pd.DataFrame) -> pd.DataFrame:
    """Moyenne des cases, mois par mois.

    n_jours = le minimum des cases (un mois est complet si toutes les cases le
    sont) ; n_cases = le nombre de cases utilisees.
    """
    colonnes = ["rs_mj_m2", "jours_nuageux", "eto_mm", "eto_soleil_mm", "eto_hg_mm"]
    groupes = pixels.groupby("DATE")
    zone = groupes[colonnes].mean()
    zone["n_jours"] = groupes["n_jours"].min()
    zone["n_cases"] = groupes.size()
    return zone.reset_index()


def table_par_mois(effet: pd.DataFrame, zone: pd.DataFrame,
                   debut: int = DEBUT_NORMALE, fin: int = FIN_NORMALE) -> pd.DataFrame:
    """Le tableau pratique : 12 lignes, une par mois du calendrier (periode debut-fin).

    effet : indexe par date, colonnes eto_mm, eto_rs_plus10_mm
    zone  : colonnes DATE, rs_mj_m2, eto_mm, eto_soleil_mm, eto_hg_mm
    """
    e = effet[(effet.index.year >= debut) & (effet.index.year <= fin)]
    z = zone[zone["DATE"].dt.year.between(debut, fin)]
    pe = e.groupby(e.index.month)
    pz = z.groupby(z["DATE"].dt.month)
    return pd.DataFrame({
        "MONTH_NAME": NOMS_MOIS,
        "REFERENCE_PERIOD": f"{debut}-{fin}",
        "RS_NORMAL_MJM2": pz["rs_mj_m2"].mean().to_numpy(),
        "ETO_NORMAL_MM": pz["eto_mm"].mean().to_numpy(),
        "RAD_SHARE_PCT": 100 * (pz["eto_soleil_mm"].sum() / pz["eto_mm"].sum()).to_numpy(),
        "ETO_INCREASE_PCT_IF_RS_PLUS10": 100 * (pe["eto_rs_plus10_mm"].sum() / pe["eto_mm"].sum() - 1).to_numpy(),
        "HARGREAVES_CORRECTION": (pz["eto_mm"].sum() / pz["eto_hg_mm"].sum()).to_numpy(),
    }, index=pd.Index(range(1, 13), name="MONTH"))


# ----------------------------------------------------------------------------
# PROGRAMME PRINCIPAL
# ----------------------------------------------------------------------------

def main() -> None:
    pixels = pd.read_csv(ENTREE_PIXELS, parse_dates=["date"]).rename(
        columns={"date": "DATE", "lat": "LAT", "lon": "LON"})
    effet = pd.read_csv(ENTREE_EFFET, parse_dates=["date"]).set_index("date")

    cases = construire_features(pixels, ["LAT", "LON"])
    zone = base_haouz(pixels)
    haouz = construire_features(zone, [])
    haouz["CONTRIB_RS_SPEI3"] = effet["contribution_rayonnement"].reindex(haouz["DATE"]).to_numpy()
    haouz["N_CASES"] = zone.set_index("DATE")["n_cases"].reindex(haouz["DATE"]).to_numpy()
    table = table_par_mois(effet, zone)

    DOSSIER_SORTIE.mkdir(parents=True, exist_ok=True)
    for tableau, chemin in [(cases, SORTIE_CASES), (haouz, SORTIE_HAOUZ)]:
        tableau.to_csv(chemin, index=False, date_format="%Y-%m-%d", float_format="%.3f")
    table.to_csv(SORTIE_SENSIBILITE, float_format="%.3f")

    for nom, tableau in [("CASES", cases), ("HAOUZ", haouz)]:
        vides = tableau.isna().sum()
        print(f"=== {nom} : {len(tableau)} lignes, {tableau.shape[1]} colonnes | "
              f"cases vides : {vides[vides > 0].to_dict()} | mois incomplets : {(~tableau['MONTH_COMPLETE']).sum()}")
    print(haouz.tail(3).to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"\n=== SENSIBILITE (normale {DEBUT_NORMALE}-{FIN_NORMALE}) ===")
    print(table.round(2).to_string())
    print(f"\nFichiers : {SORTIE_CASES}, {SORTIE_HAOUZ}, {SORTIE_SENSIBILITE}")


if __name__ == "__main__":
    main()
