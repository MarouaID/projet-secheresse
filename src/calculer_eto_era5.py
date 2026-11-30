"""
ETo de la plaine du Haouz a partir d'ERA5-Land (etapes 2 et 3).

Entree
------
    data/raw/era5/era5land_haouz_AAAA.csv  (journalier, 64 pixels ~9 km)
    -> lus et nettoyes par src/era5.py

Methode
-------
0. Vent : 2 m/s par defaut FAO-56 (le vent ERA5-Land est sous-estime au
   Haouz, voir VENT_2M plus bas).
1. Pour chaque pixel et chaque JOUR :
   - ETo de Penman-Monteith FAO-56, separee en deux termes :
       terme soleil (energie du rayonnement) + terme air (air sec et vent) ;
   - ETo de Hargreaves (temperature seulement, servira pour le futur).
   Choix : T moyenne = (Tmax + Tmin)/2 ; vapeur ea depuis le point de rosee ;
   Rso = (0,75 + 2e-5 x altitude) x Ra ; Rs/Rso plafonne a 1 ; altitude du
   pixel retrouvee depuis sa pression moyenne.
2. Somme par MOIS et par pixel (un mois incomplet devient une case vide).
3. Moyenne des 64 pixels = la plaine du Haouz.

Utilisation (depuis la racine du projet)
----------------------------------------
    python -m src.calculer_eto_era5

Sorties
-------
    data/processed/era5_mensuel_pixels.csv
        date, lat, lon, n_jours, rs_mj_m2, jours_nuageux, eto_mm, eto_soleil_mm,
        eto_air_mm, eto_hg_mm, precip_era5_mm
    data/processed/rayonnement_eto_haouz_mensuel.csv   (moyenne des pixels)
        date, zone, rs_mj_m2, eto_mm, eto_soleil_mm, eto_air_mm, eto_hg_mm,
        precip_era5_mm
    docs/figures/controle_eto_era5.png
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.era5 import charger_propre
from src.fao56 import (
    ea_depuis_point_de_rosee,
    eto_hargreaves,
    rayonnement_extraterrestre,
    termes_penman_monteith,
)

# ----------------------------------------------------------------------------
# CONFIGURATION
# ----------------------------------------------------------------------------

DEBUT, FIN = 1981, 2025            # annees disponibles dans le Drive de l'equipe
ZONE = "plaine_haouz"

# Vent utilise dans Penman-Monteith :
#   "fao_2ms" : 2 m/s constant, valeur par defaut de FAO-56 quand le vent
#               mesure n'est pas fiable (chapitre 3, "missing wind speed data") ;
#   "era5"    : vent ERA5-Land. ATTENTION : ERA5 donne la moyenne du jour de
#               chaque direction du vent ; au Haouz, la brise montante (jour) et
#               descendante (nuit) s'annulent, d'ou ~1 m/s au lieu de ~2 m/s.
#               ETo obtenue : 1 306 mm/an, contre 1 531 avec "fao_2ms" et
#               ~1 600 dans les etudes locales.
# Pour un vrai vent ERA5, il faudrait la vitesse calculee HEURE par heure
# (collection ECMWF/ERA5_LAND/HOURLY), a demander a l'equipe.
VENT_2M = "fao_2ms"
VENT_FAO_DEFAUT_MS = 2.0

# Un jour est "nuageux" si moins de la moitie du soleil maximum possible
# arrive au sol (indice de clarte Rs/Ra < 0,5).
SEUIL_JOUR_NUAGEUX = 0.5
SORTIE_PIXELS = Path("data/processed/era5_mensuel_pixels.csv")
SORTIE_ZONE = Path("data/processed/rayonnement_eto_haouz_mensuel.csv")
SORTIE_FIGURE = Path("docs/figures/controle_eto_era5.png")

COLONNES_SOMMES = ["eto_mm", "eto_soleil_mm", "eto_air_mm", "eto_hg_mm", "precip_era5_mm"]


# ----------------------------------------------------------------------------
# CALCULS
# ----------------------------------------------------------------------------

def choisir_vent(jours: pd.DataFrame, option: str) -> pd.DataFrame:
    """Applique le choix de vent (voir VENT_2M)."""
    if option == "era5":
        return jours
    if option == "fao_2ms":
        return jours.assign(vent_2m_ms=VENT_FAO_DEFAUT_MS)
    raise ValueError(f"option de vent inconnue : {option!r} (attendu 'fao_2ms' ou 'era5')")


def preparer_jours(debut: int = DEBUT, fin: int = FIN, vent: str = VENT_2M):
    """Donnees journalieres propres, avec le vent choisi. Renvoie (jours, rapport)."""
    jours, rapport = charger_propre(debut, fin)
    return choisir_vent(jours, vent), rapport


def ajouter_eto(df: pd.DataFrame, colonne_rs: str = "rs_mj_m2") -> pd.DataFrame:
    """Ajoute ra_mj_m2, eto_soleil_mm, eto_air_mm, eto_mm et eto_hg_mm (par jour).

    `colonne_rs` permet de calculer l'ETo avec un autre rayonnement (etape 5 :
    rayonnement "normal" a la place du vrai).
    """
    d = df.copy()
    jour = d["date"].dt.dayofyear.to_numpy()
    lat = d["lat"].to_numpy()
    d["ra_mj_m2"] = rayonnement_extraterrestre(lat, jour)
    d["jour_nuageux"] = d[colonne_rs] / d["ra_mj_m2"] < SEUIL_JOUR_NUAGEUX
    soleil, air = termes_penman_monteith(
        tmax=d["tmax_c"],
        tmin=d["tmin_c"],
        rs=d[colonne_rs],
        ea=ea_depuis_point_de_rosee(d["tdew_c"]),
        u2=d["vent_2m_ms"],
        pression_kpa=d["pression_kpa"],
        lat_deg=lat,
        jour_annee=jour,
        altitude_m=d["altitude_m"],
    )
    d["eto_soleil_mm"] = soleil
    d["eto_air_mm"] = air
    d["eto_mm"] = soleil + air
    d["eto_hg_mm"] = eto_hargreaves(d["tmax_c"], d["tmin_c"], d["ra_mj_m2"])
    return d


def agreger_par_mois(df: pd.DataFrame) -> pd.DataFrame:
    """Du jour au mois, pixel par pixel.

    rs_mj_m2 : moyenne des jours (MJ/m2/jour) ; ETo et pluie : sommes (mm/mois).
    Un mois avec un jour manquant aurait une somme trop petite : il devient vide.
    """
    d = df.rename(columns={"precip_mm": "precip_era5_mm"})
    d = d.assign(date=d["date"].dt.to_period("M").dt.to_timestamp())
    groupes = d.groupby(["date", "lat", "lon"])
    mensuel = groupes.agg(
        n_jours=("eto_mm", "count"),
        rs_mj_m2=("rs_mj_m2", "mean"),
        jours_nuageux=("jour_nuageux", "sum"),
        **{col: (col, "sum") for col in COLONNES_SOMMES},
    ).reset_index()
    incomplet = mensuel["n_jours"] < mensuel["date"].dt.days_in_month
    mensuel.loc[incomplet, COLONNES_SOMMES] = np.nan
    return mensuel


def moyenne_zone(mensuel: pd.DataFrame, zone: str) -> pd.DataFrame:
    """Moyenne des pixels, mois par mois."""
    colonnes = ["rs_mj_m2"] + COLONNES_SOMMES
    resultat = mensuel.groupby("date")[colonnes].mean().reset_index()
    resultat.insert(1, "zone", zone)
    return resultat


# ----------------------------------------------------------------------------
# FIGURE
# ----------------------------------------------------------------------------

def figure_controle(zone: pd.DataFrame, chemin: Path) -> None:
    """En haut : ETo de chaque mois (terme soleil + terme air) et Hargreaves.
    En bas : ETo et rayonnement annuels."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    par_mois = zone.groupby(zone["date"].dt.month)[["eto_soleil_mm", "eto_air_mm", "eto_hg_mm"]].mean()
    par_an = zone.groupby(zone["date"].dt.year).agg(eto_mm=("eto_mm", "sum"), rs=("rs_mj_m2", "mean"))

    fig, (haut, bas) = plt.subplots(2, 1, figsize=(10, 8))
    x = par_mois.index
    haut.bar(x - 0.2, par_mois["eto_soleil_mm"], 0.4, color="orange", label="ETo : terme soleil")
    haut.bar(x - 0.2, par_mois["eto_air_mm"], 0.4, bottom=par_mois["eto_soleil_mm"],
             color="steelblue", label="ETo : terme air (air sec + vent)")
    haut.bar(x + 0.2, par_mois["eto_hg_mm"], 0.4, color="grey", label="Hargreaves")
    haut.set_xticks(range(1, 13))
    haut.set_xlabel("mois")
    haut.set_ylabel("mm / mois")
    haut.set_title("ETo de chaque mois, plaine du Haouz (ERA5-Land, moyenne 1981-2025)")
    haut.legend(fontsize=8)

    bas.plot(par_an.index, par_an["eto_mm"], "o-", ms=3, color="red", label="ETo (mm/an)")
    bas.set_ylabel("ETo (mm / an)", color="red")
    droite = bas.twinx()
    droite.plot(par_an.index, par_an["rs"], "s--", ms=3, color="orange", label="rayonnement")
    droite.set_ylabel("rayonnement (MJ/m2/jour)", color="orange")
    bas.set_title("ETo annuelle et rayonnement moyen")

    fig.tight_layout()
    chemin.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chemin, dpi=120)
    plt.close(fig)


# ----------------------------------------------------------------------------
# PROGRAMME PRINCIPAL
# ----------------------------------------------------------------------------

def main() -> None:
    jours, rapport = preparer_jours()
    jours = ajouter_eto(jours)
    mensuel = agreger_par_mois(jours)
    zone = moyenne_zone(mensuel, ZONE)

    SORTIE_PIXELS.parent.mkdir(parents=True, exist_ok=True)
    mensuel.to_csv(SORTIE_PIXELS, index=False, date_format="%Y-%m-%d", float_format="%.3f")
    zone.to_csv(SORTIE_ZONE, index=False, date_format="%Y-%m-%d", float_format="%.3f")
    figure_controle(zone, SORTIE_FIGURE)

    pixels = jours.groupby(["lat", "lon"])["altitude_m"].first()
    print("=== DONNEES ERA5-LAND (plaine du Haouz) ===")
    print(f"Jours x pixels : {len(jours)} | pixels : {len(pixels)} | "
          f"{jours['date'].min():%Y-%m-%d} -> {jours['date'].max():%Y-%m-%d}")
    print(f"Altitude des pixels (depuis la pression) : {pixels.min():.0f} a {pixels.max():.0f} m")
    print(f"Vent utilise : {VENT_2M}")
    print("Valeurs impossibles videes :")
    print(rapport.to_string())
    print(f"Jours avec ETo < 0 : {(jours['eto_mm'] < 0).sum()}")

    par_an = zone.groupby(zone["date"].dt.year)[COLONNES_SOMMES].sum()
    print("\n=== MOYENNES ANNUELLES (zone) ===")
    print(f"Rayonnement : {zone['rs_mj_m2'].mean():.1f} MJ/m2/jour")
    print(f"ETo Penman-Monteith : {par_an['eto_mm'].mean():.0f} mm/an "
          f"(soleil {par_an['eto_soleil_mm'].mean():.0f} + air {par_an['eto_air_mm'].mean():.0f})")
    print(f"Part du soleil dans l'ETo : {par_an['eto_soleil_mm'].sum() / par_an['eto_mm'].sum():.0%}")
    print(f"ETo Hargreaves : {par_an['eto_hg_mm'].mean():.0f} mm/an")
    print(f"Pluie ERA5-Land : {par_an['precip_era5_mm'].mean():.0f} mm/an")

    print("\n=== PAR MOIS (zone, moyenne) ===")
    colonnes = ["rs_mj_m2", "eto_mm", "eto_soleil_mm", "eto_air_mm", "eto_hg_mm", "precip_era5_mm"]
    print(zone.groupby(zone["date"].dt.month)[colonnes].mean().round(1).to_string())
    print(f"\nFichiers : {SORTIE_PIXELS}, {SORTIE_ZONE}, {SORTIE_FIGURE}")


if __name__ == "__main__":
    main()
