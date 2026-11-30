"""Tests hors ligne de src/calculer_spei.py."""
import numpy as np
import pandas as pd
import pytest

from src.calculer_spei import ajouter_spei, construire_bilan, lire_pluie


def test_lire_pluie_colonne_date(tmp_path):
    chemin = tmp_path / "pluie.csv"
    pd.DataFrame({"date": ["2020-01-01"], "precip_era5_mm": [12.0]}).to_csv(chemin, index=False)
    pluie = lire_pluie(chemin, "precip_era5_mm")
    assert pluie.iloc[0]["date"] == pd.Timestamp("2020-01-01")
    assert pluie.iloc[0]["precip_mm"] == 12.0


def test_lire_pluie_format_equipe_year_month(tmp_path):
    # Format du fichier ERA5 + CHIRPS de l'equipe.
    chemin = tmp_path / "era5land_chirps.csv"
    pd.DataFrame({"YEAR": [2020], "MONTH": [3], "TP_CHIRPS_MM": [40.0]}).to_csv(chemin, index=False)
    pluie = lire_pluie(chemin, "TP_CHIRPS_MM")
    assert pluie.iloc[0]["date"] == pd.Timestamp("2020-03-01")
    assert pluie.iloc[0]["precip_mm"] == 40.0


def test_lire_pluie_sans_date_message_clair(tmp_path):
    chemin = tmp_path / "x.csv"
    pd.DataFrame({"a": [1], "pluie": [2]}).to_csv(chemin, index=False)
    with pytest.raises(ValueError, match="YEAR et MONTH"):
        lire_pluie(chemin, "pluie")


def test_bilan_et_cumul_sans_sauter_de_mois():
    eto = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=4, freq="MS"),
                        "eto_mm": [50.0, 60.0, 70.0, 80.0]})
    pluie = pd.DataFrame({"date": pd.to_datetime(["2020-01-01", "2020-02-01", "2020-04-01"]),
                          "precip_mm": [40.0, 10.0, 5.0]})      # mars manque
    df = construire_bilan(eto, pluie, 3)
    assert len(df) == 4
    assert df.loc["2020-01-01", "bilan_mm"] == -10.0
    assert np.isnan(df.loc["2020-04-01", "bilan_3m_mm"])        # touche mars, vide


def test_chaine_complete():
    rng = np.random.default_rng(3)
    dates = pd.date_range("1981-01-01", "2025-12-01", freq="MS")
    eto = pd.DataFrame({"date": dates, "eto_mm": 140 + 80 * np.sin(2 * np.pi * (dates.month - 4) / 12)})
    pluie = pd.DataFrame({"date": dates, "precip_mm": rng.gamma(1.5, 20, len(dates))})
    df = ajouter_spei(construire_bilan(eto, pluie, 3), 3, 2015)
    calibration = df.index.year <= 2015
    assert df["spei3"].iloc[:2].isna().all()
    assert df.loc[calibration, "spei3"].mean() == pytest.approx(0, abs=0.1)
    assert df.loc[calibration, "spei3"].std() == pytest.approx(1, abs=0.1)
