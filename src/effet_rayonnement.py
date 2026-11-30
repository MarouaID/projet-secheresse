"""
Etape 5 : quelle part de la secheresse agricole vient du rayonnement ?
(plaine du Haouz, ERA5-Land)

Trois mesures simples
---------------------
1. Part du soleil dans l'ETo : terme soleil / ETo, mois par mois.
2. Sensibilite : si le rayonnement augmente de 10 %, de combien l'ETo augmente-t-elle ?
3. Experience "et si" :
   - on remplace le rayonnement de chaque jour par le rayonnement NORMAL du
     mois (moyenne 1981-2010 du meme pixel, meme periode de reference que les
     features de temperature et d'humidite de l'equipe), on recalcule l'ETo
     puis le SPEI 3 (calibre, lui, sur 1981-2015 comme le dit le README) ;
   - contribution du rayonnement = SPEI 3 reel - SPEI 3 "soleil normal".
     Negative = le soleil a rendu le mois plus sec que d'habitude.
   - meme experience avec la pluie normale, pour comparer les deux causes.
   Les SPEI "et si" sont notes avec les MEMES lois que le SPEI reel
   (spei_avec_reference) : la difference vient seulement de la modification.

Utilisation (depuis la racine du projet)
----------------------------------------
    python -m src.effet_rayonnement

Sorties
-------
    data/processed/effet_rayonnement_haouz.csv
        date, rs_mj_m2, rs_normal_mj_m2, eto_mm, eto_soleil_mm,
        eto_rs_normal_mm, eto_rs_plus10_mm, precip_mm, precip_normale_mm,
        spei3, spei3_rs_normal, spei3_pluie_normale,
        contribution_rayonnement, contribution_pluie
    docs/figures/effet_rayonnement_haouz.png
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.calculer_eto_era5 import agreger_par_mois, ajouter_eto, moyenne_zone, preparer_jours
from src.calculer_spei import (
    COLONNE_PLUIE,
    ECHELLE_MOIS,
    ENTREE_PLUIE,
    FIN_CALIBRATION,
    SOURCE_PLUIE,
    lire_pluie,
)
from src.spei import bilan_cumule, spei_avec_reference

SORTIE = Path("data/processed/effet_rayonnement_haouz.csv")
SORTIE_FIGURE = Path("docs/figures/effet_rayonnement_haouz.png")
HAUSSE_TEST = 0.10      # +10 % de rayonnement pour la sensibilite

# Periode des "normales" (soleil normal, pluie normale) : 1981-2010, comme les
# features de temperature et d'humidite de l'equipe. Elle est incluse dans la
# periode d'entrainement : aucune fuite du futur.
FIN_NORMALE = 2010


# ----------------------------------------------------------------------------
# CALCULS
# ----------------------------------------------------------------------------

def ajouter_rayonnement_normal(jours: pd.DataFrame, fin_normale: int) -> pd.DataFrame:
    """Ajoute rs_normal_mj_m2 : pour chaque pixel et chaque mois du calendrier,
    la moyenne du rayonnement journalier sur les annees <= fin_normale."""
    d = jours.copy()
    d["mois"] = d["date"].dt.month
    reference = d[d["date"].dt.year <= fin_normale]
    normal = (reference.groupby(["lat", "lon", "mois"])["rs_mj_m2"].mean()
              .rename("rs_normal_mj_m2").reset_index())
    return d.merge(normal, on=["lat", "lon", "mois"], how="left").drop(columns="mois")


def eto_zone(jours: pd.DataFrame, colonne_rs: str) -> pd.DataFrame:
    """ETo mensuelle de la zone (mm/mois), calculee avec la colonne de rayonnement donnee."""
    utiles = ["date", "lat", "lon", colonne_rs, "tmax_c", "tmin_c", "tmoy_c", "tdew_c",
              "vent_2m_ms", "pression_kpa", "precip_mm", "altitude_m"]
    d = ajouter_eto(jours[utiles].rename(columns={colonne_rs: "rs_mj_m2"}))
    return moyenne_zone(agreger_par_mois(d), "zone").set_index("date")


def climatologie_mensuelle(serie: pd.Series, fin_normale: int) -> pd.Series:
    """Remplace chaque valeur par la moyenne de son mois du calendrier
    (annees <= fin_normale)."""
    reference = serie[serie.index.year <= fin_normale]
    normale = reference.groupby(reference.index.month).mean()
    return pd.Series(normale.loc[serie.index.month].to_numpy(), index=serie.index, name=serie.name)


def spei_et_si(pluie_reelle, eto_reelle, pluie_et_si, eto_et_si, k: int, calibration):
    """SPEI reel et SPEI "et si", notes avec les lois du bilan reel."""
    bilan_reel = bilan_cumule(pluie_reelle - eto_reelle, k)
    bilan_et_si = bilan_cumule(pluie_et_si - eto_et_si, k)
    return (spei_avec_reference(bilan_reel, bilan_reel, calibration),
            spei_avec_reference(bilan_et_si, bilan_reel, calibration))


# ----------------------------------------------------------------------------
# FIGURE
# ----------------------------------------------------------------------------

def figure_effet(t: pd.DataFrame, chemin: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (h, m, b) = plt.subplots(3, 1, figsize=(10, 11))

    par_mois = t.groupby(t.index.month)
    part = par_mois["eto_soleil_mm"].sum() / par_mois["eto_mm"].sum()
    sensib = par_mois["eto_rs_plus10_mm"].sum() / par_mois["eto_mm"].sum() - 1
    h.bar(part.index - 0.2, part * 100, 0.4, color="orange", label="part du soleil dans l'ETo (%)")
    h.bar(sensib.index + 0.2, sensib * 1000, 0.4, color="firebrick",
          label="hausse de l'ETo pour +10 % de soleil (x10, en %)")
    h.set_xticks(range(1, 13))
    h.set_xlabel("mois")
    h.set_title("Poids du rayonnement dans la demande en eau, mois par mois")
    h.legend(fontsize=8)

    annuel = t.groupby(t.index.year)[["contribution_rayonnement", "contribution_pluie"]].mean()
    x = annuel.index
    m.bar(x - 0.2, annuel["contribution_pluie"], 0.4, color="steelblue", label="cause : pluie")
    m.bar(x + 0.2, annuel["contribution_rayonnement"], 0.4, color="orange", label="cause : rayonnement")
    m.axhline(0, color="black", lw=0.8)
    m.set_ylabel("points de SPEI 3")
    m.set_title("Ce que chaque cause a ajoute au SPEI 3 (moyenne de l'annee ; negatif = plus sec)")
    m.legend(fontsize=8)

    recent = t[t.index.year >= 2019]
    b.plot(recent.index, recent["spei3"], color="black", label="SPEI 3 reel")
    b.plot(recent.index, recent["spei3_rs_normal"], color="orange", ls="--", label="SPEI 3 si le soleil avait ete normal")
    b.axhline(-1, color="grey", ls=":", lw=0.8)
    b.axhline(-2, color="grey", ls="--", lw=0.8)
    b.set_ylabel("SPEI 3")
    b.set_title("2019-2025 : la secheresse avec et sans l'ecart de rayonnement")
    b.legend(fontsize=8)

    fig.tight_layout()
    chemin.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chemin, dpi=120)
    plt.close(fig)


# ----------------------------------------------------------------------------
# PROGRAMME PRINCIPAL
# ----------------------------------------------------------------------------

def main() -> None:
    k = ECHELLE_MOIS
    jours, _ = preparer_jours()
    jours = ajouter_rayonnement_normal(jours, FIN_NORMALE)
    jours["rs_plus10_mj_m2"] = jours["rs_mj_m2"] * (1 + HAUSSE_TEST)

    reel = eto_zone(jours, "rs_mj_m2")
    rs_normal = eto_zone(jours, "rs_normal_mj_m2")
    rs_plus10 = eto_zone(jours, "rs_plus10_mj_m2")

    pluie = lire_pluie(ENTREE_PLUIE, COLONNE_PLUIE).set_index("date")["precip_mm"].reindex(reel.index)
    pluie_normale = climatologie_mensuelle(pluie, FIN_NORMALE)
    calibration = reel.index.year <= FIN_CALIBRATION

    spei_reel, spei_rs_normal = spei_et_si(pluie, reel["eto_mm"], pluie, rs_normal["eto_mm"], k, calibration)
    _, spei_pluie_normale = spei_et_si(pluie, reel["eto_mm"], pluie_normale, reel["eto_mm"], k, calibration)

    t = pd.DataFrame({
        "rs_mj_m2": reel["rs_mj_m2"],
        "rs_normal_mj_m2": rs_normal["rs_mj_m2"],
        "eto_mm": reel["eto_mm"],
        "eto_soleil_mm": reel["eto_soleil_mm"],
        "eto_rs_normal_mm": rs_normal["eto_mm"],
        "eto_rs_plus10_mm": rs_plus10["eto_mm"],
        "precip_mm": pluie,
        "precip_normale_mm": pluie_normale,
        "spei3": spei_reel,
        "spei3_rs_normal": spei_rs_normal,
        "spei3_pluie_normale": spei_pluie_normale,
    })
    t["contribution_rayonnement"] = t["spei3"] - t["spei3_rs_normal"]
    t["contribution_pluie"] = t["spei3"] - t["spei3_pluie_normale"]

    SORTIE.parent.mkdir(parents=True, exist_ok=True)
    t.rename_axis("date").to_csv(SORTIE, date_format="%Y-%m-%d", float_format="%.3f")
    figure_effet(t, SORTIE_FIGURE)

    # ------------------------------------------------------------------ rapport
    print(f"=== EFFET DU RAYONNEMENT, plaine du Haouz (pluie : {SOURCE_PLUIE}) ===")
    print(f"\n1. Part du soleil dans l'ETo : {t['eto_soleil_mm'].sum() / t['eto_mm'].sum():.0%} sur l'annee")
    par_mois = t.groupby(t.index.month)
    tableau = pd.DataFrame({
        "part_soleil_%": 100 * par_mois["eto_soleil_mm"].sum() / par_mois["eto_mm"].sum(),
        "eto_si_+10%_soleil_%": 100 * (par_mois["eto_rs_plus10_mm"].sum() / par_mois["eto_mm"].sum() - 1),
    })
    print(tableau.round(1).to_string())
    print(f"\n2. Sensibilite : +10 % de rayonnement -> "
          f"+{100 * (t['eto_rs_plus10_mm'].sum() / t['eto_mm'].sum() - 1):.1f} % d'ETo sur l'annee")

    print("\n3. Annees recentes : ecart de rayonnement et causes de la secheresse")
    recent = t[t.index.year >= 2015]
    g = recent.groupby(recent.index.year)
    print(pd.DataFrame({
        "ecart_soleil_%": 100 * (g["rs_mj_m2"].mean() / g["rs_normal_mj_m2"].mean() - 1),
        "spei3_moyen": g["spei3"].mean(),
        "part_due_au_soleil": g["contribution_rayonnement"].mean(),
        "part_due_a_la_pluie": g["contribution_pluie"].mean(),
    }).round(2).to_string())

    valide = t.dropna(subset=["spei3", "spei3_rs_normal"])
    print(f"\nEcart-type des contributions (1981-2025) : rayonnement "
          f"{valide['contribution_rayonnement'].std():.2f}, pluie {t['contribution_pluie'].std():.2f}")
    a_cause_soleil = valide[(valide["spei3"] <= -1) & (valide["spei3_rs_normal"] > -1)]
    evite_grace_soleil = valide[(valide["spei3"] > -1) & (valide["spei3_rs_normal"] <= -1)]
    print(f"Mois en secheresse (SPEI 3 <= -1) : {(valide['spei3'] <= -1).sum()}")
    print(f"  dont {len(a_cause_soleil)} qui ne l'auraient PAS ete avec un soleil normal")
    print(f"  et {len(evite_grace_soleil)} mois evites grace a un soleil plus faible que d'habitude")
    if len(a_cause_soleil):
        print(a_cause_soleil[["rs_mj_m2", "rs_normal_mj_m2", "spei3", "spei3_rs_normal"]].round(2).to_string())
    print(f"\nFichiers : {SORTIE}, {SORTIE_FIGURE}")


if __name__ == "__main__":
    main()
