"""
SPEI 3 de la plaine du Haouz (etape 4) : pluie - ETo, cumul sur 3 mois,
puis standardisation (src/spei.py).

Entrees
-------
    data/processed/rayonnement_eto_haouz_mensuel.csv   ETo (src/calculer_eto_era5.py)
    ENTREE_PLUIE / COLONNE_PLUIE                       pluie mensuelle de la zone

!!! PLUIE PROVISOIRE !!!
Le dossier RAW/CHIRPS du Drive de l'equipe est vide. En attendant, la pluie
est celle d'ERA5-Land (meme fichier que l'ETo). Pour passer a CHIRPS avec le
fichier de l'equipe (era5land_chirps_haouz_monthly_1981_2025.csv, colonnes
YEAR, MONTH, TP_CHIRPS_MM), il suffit de changer les 3 lignes de
configuration ci-dessous : lire_pluie() accepte une colonne "date" ou les
colonnes YEAR et MONTH.

Choix faits
-----------
- Echelle 3 mois (SPEI 3 = secheresse agricole).
- Calibration 1981-2015 seulement (periode d'entrainement) : les annees
  suivantes sont notees avec les lois du passe, jamais l'inverse.
- Loi log-logistique generalisee, L-moments sans biais ; SPEI borne a -3/+3.

Utilisation (depuis la racine du projet)
----------------------------------------
    python -m src.calculer_spei

Sorties
-------
    data/processed/spei3_haouz.csv
        date, zone, source_pluie, precip_mm, eto_mm, bilan_mm, bilan_3m_mm, spei3, classe
    docs/figures/spei3_haouz.png
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.spei import bilan_cumule, classe_secheresse, spei

# ----------------------------------------------------------------------------
# CONFIGURATION
# ----------------------------------------------------------------------------

ENTREE_PLUIE = Path("data/processed/rayonnement_eto_haouz_mensuel.csv")
COLONNE_PLUIE = "precip_era5_mm"
SOURCE_PLUIE = "era5_land_provisoire"

ENTREE_ETO = Path("data/processed/rayonnement_eto_haouz_mensuel.csv")
SORTIE = Path("data/processed/spei3_haouz.csv")
SORTIE_FIGURE = Path("docs/figures/spei3_haouz.png")

ECHELLE_MOIS = 3
FIN_CALIBRATION = 2015


# ----------------------------------------------------------------------------
# CALCULS
# ----------------------------------------------------------------------------

def lire_pluie(chemin: Path, colonne: str) -> pd.DataFrame:
    """Pluie mensuelle -> colonnes date (1er du mois) et precip_mm.

    Accepte une colonne "date" (nos fichiers) ou YEAR + MONTH (fichiers ERA5 de
    l'equipe).
    """
    brut = pd.read_csv(chemin)
    if "date" in brut.columns:
        dates = pd.to_datetime(brut["date"])
    elif {"YEAR", "MONTH"} <= set(brut.columns):
        dates = pd.to_datetime(brut[["YEAR", "MONTH"]].rename(columns=str.lower).assign(day=1))
    else:
        raise ValueError(f"{chemin} : il faut une colonne 'date' ou les colonnes YEAR et MONTH")
    return pd.DataFrame({"date": dates, "precip_mm": brut[colonne]})


def construire_bilan(eto: pd.DataFrame, pluie: pd.DataFrame, k: int) -> pd.DataFrame:
    """Tableau mensuel : pluie, ETo, bilan du mois, bilan cumule sur k mois.
    Les mois sont remis bout a bout : un mois absent devient une ligne vide,
    et le cumul ne saute jamais un mois."""
    df = eto[["date", "eto_mm"]].merge(pluie, on="date", how="inner").set_index("date").sort_index()
    tous = pd.date_range(df.index.min(), df.index.max(), freq="MS")
    df = df.reindex(tous).rename_axis("date")
    df["bilan_mm"] = df["precip_mm"] - df["eto_mm"]
    df[f"bilan_{k}m_mm"] = bilan_cumule(df["bilan_mm"], k)
    return df[["precip_mm", "eto_mm", "bilan_mm", f"bilan_{k}m_mm"]]


def ajouter_spei(df: pd.DataFrame, k: int, fin_calibration: int) -> pd.DataFrame:
    """Ajoute les colonnes spei{k} et classe."""
    resultat = df.copy()
    calibration = resultat.index.year <= fin_calibration
    resultat[f"spei{k}"] = spei(resultat[f"bilan_{k}m_mm"], calibration)
    resultat["classe"] = classe_secheresse(resultat[f"spei{k}"])
    return resultat


# ----------------------------------------------------------------------------
# FIGURE
# ----------------------------------------------------------------------------

def figure_spei(df: pd.DataFrame, k: int, fin_calibration: int, source: str, chemin: Path) -> None:
    """En haut : pluie et ETo de chaque mois. En bas : le SPEI dans le temps."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    par_mois = df.groupby(df.index.month)[["precip_mm", "eto_mm"]].mean()
    valeur = df[f"spei{k}"]

    fig, (haut, bas) = plt.subplots(2, 1, figsize=(10, 8))
    haut.bar(par_mois.index - 0.2, par_mois["precip_mm"], 0.4, color="steelblue", label="pluie (entree d'eau)")
    haut.bar(par_mois.index + 0.2, par_mois["eto_mm"], 0.4, color="red", label="ETo (sortie d'eau)")
    haut.set_xticks(range(1, 13))
    haut.set_xlabel("mois")
    haut.set_ylabel("mm / mois")
    haut.set_title(f"Plaine du Haouz : pluie et ETo moyennes de chaque mois (pluie : {source})")
    haut.legend()

    bas.bar(valeur.index, valeur, width=25, color=np.where(valeur < 0, "firebrick", "steelblue"))
    for seuil, style in [(-1, ":"), (-2, "--")]:
        bas.axhline(seuil, color="black", ls=style, lw=0.8)
    bas.axvline(pd.Timestamp(f"{fin_calibration + 1}-01-01"), color="grey", lw=1)
    bas.text(pd.Timestamp(f"{fin_calibration + 1}-03-01"), 2.5, "apres calibration", color="grey", fontsize=8)
    bas.set_ylim(-3.2, 3.2)
    bas.set_ylabel(f"SPEI {k}")
    bas.set_title(f"SPEI {k} (rouge = plus sec que la normale ; pointilles : -1 secheresse, -2 extreme)")

    fig.tight_layout()
    chemin.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chemin, dpi=120)
    plt.close(fig)


# ----------------------------------------------------------------------------
# PROGRAMME PRINCIPAL
# ----------------------------------------------------------------------------

def main() -> None:
    k = ECHELLE_MOIS
    eto = pd.read_csv(ENTREE_ETO, parse_dates=["date"])
    df = construire_bilan(eto, lire_pluie(ENTREE_PLUIE, COLONNE_PLUIE), k)
    df = ajouter_spei(df, k, FIN_CALIBRATION)

    sortie = df.reset_index()
    sortie.insert(1, "zone", eto["zone"].iloc[0])
    sortie.insert(2, "source_pluie", SOURCE_PLUIE)
    SORTIE.parent.mkdir(parents=True, exist_ok=True)
    sortie.to_csv(SORTIE, index=False, date_format="%Y-%m-%d", float_format="%.3f")
    figure_spei(df, k, FIN_CALIBRATION, SOURCE_PLUIE, SORTIE_FIGURE)

    s = df[f"spei{k}"]
    calibration = df.index.year <= FIN_CALIBRATION
    par_an = df.groupby(df.index.year)[["precip_mm", "eto_mm", "bilan_mm"]].sum()
    print(f"=== SPEI {k}, plaine du Haouz (pluie : {SOURCE_PLUIE}) ===")
    print(f"Mois : {len(df)} ({df.index.min():%Y-%m} -> {df.index.max():%Y-%m}), SPEI calcule : {s.notna().sum()}")
    print(f"Moyenne annuelle : pluie {par_an['precip_mm'].mean():.0f} mm, "
          f"ETo {par_an['eto_mm'].mean():.0f} mm, bilan {par_an['bilan_mm'].mean():.0f} mm")
    print(f"Controle calibration : moyenne {s[calibration].mean():+.2f} (attendu 0), "
          f"ecart-type {s[calibration].std():.2f} (attendu 1)")
    secheresse = s <= -1
    print(f"Mois en secheresse (SPEI <= -1) : jusqu'a {FIN_CALIBRATION} = {secheresse[calibration].mean():.0%}, "
          f"apres = {secheresse[~calibration].mean():.0%}")
    recent = s[s.index.year >= 2015]
    print("\nSPEI par annee (recentes) :")
    print(recent.groupby(recent.index.year).agg(["mean", "min"]).round(2).to_string())
    print("\nLes 10 mois les plus secs :")
    print(df.loc[s.nsmallest(10).index, ["precip_mm", "eto_mm", f"bilan_{k}m_mm", f"spei{k}", "classe"]]
          .round(2).to_string())
    print(f"\nFichiers : {SORTIE}, {SORTIE_FIGURE}")


if __name__ == "__main__":
    main()
