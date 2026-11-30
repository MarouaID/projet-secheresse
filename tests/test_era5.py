"""Tests hors ligne de src/era5.py (lecture et nettoyage ERA5-Land)."""
import numpy as np
import pandas as pd
import pytest

from src.era5 import (
    FACTEUR_VENT_10M_VERS_2M,
    altitude_depuis_pression,
    appliquer_regles,
    charger_annees,
    convertir_unites,
)


def ligne_brute(**changements) -> dict:
    """Une journee de janvier plausible au Haouz, au format brut ERA5."""
    ligne = {
        "DATE": "1984-01-01", "LAT": 31.799999999999997, "LON": -7.0,
        "T2M_K": 283.15, "T2M_MAX_K": 290.15, "T2M_MIN_K": 276.15, "T2M_DEW_K": 275.15,
        "TP_M": 0.002, "PET_M": -0.003, "U10": 3.0, "V10": 4.0, "PS_PA": 95000.0,
        "SWVL1": 0.2, "SWVL2": 0.2, "SWVL3": 0.2, "SWVL4": 0.2, "SSRD_J_M2": 1.2e7,
    }
    ligne.update(changements)
    return ligne


def test_conversion_des_unites():
    df = convertir_unites(pd.DataFrame([ligne_brute()]))
    ligne = df.iloc[0]
    assert ligne["lat"] == 31.8                              # bruit d'arrondi enleve
    assert ligne["tmoy_c"] == pytest.approx(10.0)            # 283,15 K
    assert ligne["tmax_c"] == pytest.approx(17.0)
    assert ligne["rs_mj_m2"] == pytest.approx(12.0)          # 1,2e7 J/m2
    assert ligne["pression_kpa"] == pytest.approx(95.0)      # 95 000 Pa
    assert ligne["precip_mm"] == pytest.approx(2.0)          # 0,002 m
    # U10 = 3, V10 = 4 -> 5 m/s a 10 m -> 5 x 0,748 a 2 m.
    assert ligne["vent_2m_ms"] == pytest.approx(5 * 0.748, abs=0.01)


def test_facteur_vent_fao56():
    # FAO-56, equation 47 pour z = 10 m : facteur 0,748.
    assert FACTEUR_VENT_10M_VERS_2M == pytest.approx(0.748, abs=0.001)


def test_vent_calcule_avant_moyenne():
    # Un jour vent d'est, un jour vent d'ouest : la vitesse de chaque jour
    # vaut 5 m/s (a 10 m), elle ne s'annule pas.
    brut = pd.DataFrame([ligne_brute(U10=5.0, V10=0.0),
                         ligne_brute(DATE="1984-01-02", U10=-5.0, V10=0.0)])
    df = convertir_unites(brut)
    assert df["vent_2m_ms"].mean() == pytest.approx(5 * FACTEUR_VENT_10M_VERS_2M)


def test_altitude_depuis_pression():
    assert altitude_depuis_pression(101.3) == pytest.approx(0.0, abs=1)
    # 90 kPa correspond a environ 1 000 m.
    assert altitude_depuis_pression(90.0) == pytest.approx(1003, abs=5)


def test_rayonnement_impossible_est_vide():
    df = convertir_unites(pd.DataFrame([ligne_brute(), ligne_brute(DATE="1984-01-02", SSRD_J_M2=6e7)]))
    propre, rapport = appliquer_regles(df)
    assert rapport["0 <= Rs <= Ra"] == 1
    assert propre["rs_mj_m2"].isna().sum() == 1
    assert rapport.drop("0 <= Rs <= Ra").sum() == 0


def test_charger_annees(tmp_path):
    for annee in (1984, 1985):
        pd.DataFrame([ligne_brute(DATE=f"{annee}-01-01")]).to_csv(
            tmp_path / f"era5land_haouz_{annee}.csv", index=False)
    assert len(charger_annees(1984, 1985, tmp_path)) == 2
    with pytest.raises(FileNotFoundError, match="telecharger_era5_drive"):
        charger_annees(1984, 1986, tmp_path)
