"""
Tableau master du projet : toutes les features de l'equipe sur une ligne par mois.

Entrees
-------
    data/processed/features/features_<variable>_haouz_mensuel.csv
    (un fichier par membre ; contrat : colonne DATE au 1er du mois, une ligne
    par mois, moyenne du Haouz, uniquement le mois t et les mois d'avant)

Sortie
------
    data/processed/master_haouz_mensuel.csv
    data/processed/master_haouz_mensuel_rapport.txt

Ce que fait le script
---------------------
1. Part de la liste complete des 540 mois (1981-01 -> 2025-12) et y joint
   chaque fichier (left join) : un mois absent d'un fichier devient une case
   vide, jamais une ligne perdue.
2. Refuse un fichier qui a des dates en double, des colonnes LAT/LON (version
   par case) ou une colonne deja fournie par un autre fichier.
3. Ajoute MONTH, MONTH_SIN, MONTH_COS et SPLIT
   (train <= 2015, val 2016-2020, test >= 2021).
4. Si la colonne cible existe (par defaut SPEI3_CHIRPS, fournie par le fichier
   eto_spei) : ajoute la persistance (SPEI3_T = cible du mois t,
   SPEI3_TM1 = mois t-1) et la cible Y = cible du mois t+1.
   On decale la cible vers le passe, jamais les features.
5. Ecrit un rapport : fichiers lus, cases vides, paires de features tres
   correlees (|r| > 0,8 sur l'entrainement).

Utilisation (depuis la racine du projet)
----------------------------------------
    python scripts/master/construire_master.py
    python scripts/master/construire_master.py --cible SPEI3_ERA5
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DOSSIER = Path("data/processed/features")
MOTIF = "features_*_haouz_mensuel.csv"
SORTIE = Path("data/processed/master_haouz_mensuel.csv")
RAPPORT = Path("data/processed/master_haouz_mensuel_rapport.txt")
DEBUT, FIN = "1981-01-01", "2025-12-01"
FIN_TRAIN, FIN_VAL = 2015, 2020
SEUIL_CORR = 0.8
IGNOREES = {"YEAR", "MONTH", "N_DAYS", "N_CASES", "MONTH_COMPLETE", "SEASON"}


def lire_feature(chemin: Path) -> pd.DataFrame:
    df = pd.read_csv(chemin)
    if "DATE" not in df.columns:
        raise ValueError(f"{chemin.name} : pas de colonne DATE")
    if {"LAT", "LON"} & set(df.columns):
        raise ValueError(f"{chemin.name} : version par case (LAT/LON) ; il faut la moyenne du Haouz")
    df["DATE"] = pd.to_datetime(df["DATE"])
    if (df["DATE"].dt.day != 1).any():
        raise ValueError(f"{chemin.name} : DATE doit etre le 1er du mois")
    if df["DATE"].duplicated().any():
        raise ValueError(f"{chemin.name} : dates en double")
    return df.drop(columns=[c for c in df.columns if c in IGNOREES])


def construire(fichiers: list, cible: str) -> tuple:
    master = pd.DataFrame({"DATE": pd.date_range(DEBUT, FIN, freq="MS")})
    journal, origine = [], {}
    for chemin in fichiers:
        df = lire_feature(chemin)
        doublons = [c for c in df.columns if c != "DATE" and c in origine]
        if doublons:
            raise ValueError(f"{chemin.name} : colonnes deja fournies par {[origine[c] for c in doublons]} : {doublons}")
        for c in df.columns:
            if c != "DATE":
                origine[c] = chemin.name
        hors = (~df["DATE"].isin(master["DATE"])).sum()
        master = master.merge(df, on="DATE", how="left")
        journal.append(f"- {chemin.name} : {df.shape[1] - 1} colonnes, {len(df)} lignes, {hors} lignes hors 1981-2025 ignorees")

    mois = master["DATE"].dt.month
    master["MONTH"] = mois
    master["MONTH_SIN"] = np.sin(2 * np.pi * mois / 12)
    master["MONTH_COS"] = np.cos(2 * np.pi * mois / 12)
    annee = master["DATE"].dt.year
    master["SPLIT"] = np.where(annee <= FIN_TRAIN, "train", np.where(annee <= FIN_VAL, "val", "test"))

    if cible in master.columns:
        master["SPEI3_T"] = master[cible]
        master["SPEI3_TM1"] = master[cible].shift(1)
        master["Y"] = master[cible].shift(-1)
        journal.append(f"- cible : Y = {cible} du mois suivant ; persistance SPEI3_T et SPEI3_TM1")
    else:
        journal.append(f"- cible {cible} absente : Y non cree (le fichier eto_spei n'est pas encore livre)")
    return master, journal, origine


def controler(master: pd.DataFrame) -> None:
    assert len(master) == 540, f"{len(master)} lignes au lieu de 540"
    assert master["DATE"].is_unique
    if "Y" in master.columns:
        # la cible du mois t doit etre la valeur du mois t+1 : test direct
        assert np.allclose(master["Y"].iloc[:-1].to_numpy(), master["SPEI3_T"].iloc[1:].to_numpy(), equal_nan=True)


def rapport(master: pd.DataFrame, journal: list, origine: dict, cible: str) -> str:
    lignes = ["Tableau master du Haouz (mensuel)", f"{len(master)} mois, {master.shape[1]} colonnes", "", "Fichiers :"] + journal
    lignes += ["", "Cases vides par colonne (0 = complet) :"]
    for c, n in master.isna().sum().items():
        if n:
            lignes.append(f"- {c} : {n} ({origine.get(c, 'calcule ici')})")
    feats = [c for c in origine if pd.api.types.is_numeric_dtype(master[c]) and c != cible]
    train = master[master["SPLIT"] == "train"]
    corr = train[feats].corr()
    paires = []
    for i, a in enumerate(feats):
        for b in feats[i + 1:]:
            r = corr.loc[a, b]
            if abs(r) > SEUIL_CORR:
                paires.append((abs(r), f"- {a} ~ {b} : {r:+.2f}"))
    lignes += ["", f"Paires tres correlees (|r| > {SEUIL_CORR}, entrainement) :"]
    lignes += [p for _, p in sorted(paires, reverse=True)] or ["- aucune"]
    lignes += ["", "Rappel : choisir les modeles sur SPLIT == 'val', tester une seule fois sur 'test'."]
    return "\n".join(lignes)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cible", default="SPEI3_CHIRPS")
    args = parser.parse_args()
    fichiers = sorted(DOSSIER.glob(MOTIF))
    if not fichiers:
        raise SystemExit(f"Aucun fichier {MOTIF} dans {DOSSIER}")
    master, journal, origine = construire(fichiers, args.cible)
    controler(master)
    SORTIE.parent.mkdir(parents=True, exist_ok=True)
    master.to_csv(SORTIE, index=False, date_format="%Y-%m-%d", float_format="%.4f")
    texte = rapport(master, journal, origine, args.cible)
    RAPPORT.write_text(texte, encoding="utf-8")
    print(texte)
    print(f"\nOK : {SORTIE}")


if __name__ == "__main__":
    main()
