"""Tests hors ligne de src/effet_rayonnement.py."""
import numpy as np
import pandas as pd
import pytest

from src.effet_rayonnement import ajouter_rayonnement_normal, climatologie_mensuelle, spei_et_si


def test_rayonnement_normal_par_pixel_et_par_mois():
    jours = pd.DataFrame({
        "date": pd.to_datetime(["2010-01-05", "2011-01-05", "2020-01-05", "2010-07-05"]),
        "lat": 31.5, "lon": -8.0,
        "rs_mj_m2": [10.0, 14.0, 30.0, 28.0],
    })
    d = ajouter_rayonnement_normal(jours, fin_normale=2015)
    # Janvier normal = moyenne de 2010 et 2011 (2020 est apres la periode de reference).
    assert d.loc[d["date"] == "2020-01-05", "rs_normal_mj_m2"].iloc[0] == pytest.approx(12.0)
    assert d.loc[d["date"] == "2010-07-05", "rs_normal_mj_m2"].iloc[0] == pytest.approx(28.0)


def test_climatologie_mensuelle():
    dates = pd.to_datetime(["2010-01-01", "2011-01-01", "2020-01-01", "2010-02-01"])
    serie = pd.Series([10.0, 20.0, 99.0, 5.0], index=dates)
    normale = climatologie_mensuelle(serie, 2015)
    assert normale.tolist() == [15.0, 15.0, 15.0, 5.0]


def test_sans_modification_contribution_nulle():
    rng = np.random.default_rng(0)
    dates = pd.date_range("1981-01-01", "2025-12-01", freq="MS")
    eto = pd.Series(140 + 80 * np.sin(2 * np.pi * (dates.month - 4) / 12), index=dates)
    pluie = pd.Series(rng.gamma(1.5, 20, len(dates)), index=dates)
    calibration = dates.year <= 2015
    reel, et_si = spei_et_si(pluie, eto, pluie, eto, 3, calibration)
    pd.testing.assert_series_equal(reel, et_si)


def test_plus_de_soleil_donne_un_spei_plus_sec():
    # Si l'ETo "et si" est plus faible (soleil normal au lieu d'un soleil fort),
    # le SPEI "et si" est plus humide : la contribution du soleil est negative.
    rng = np.random.default_rng(1)
    dates = pd.date_range("1981-01-01", "2025-12-01", freq="MS")
    eto = pd.Series(140 + 80 * np.sin(2 * np.pi * (dates.month - 4) / 12), index=dates)
    pluie = pd.Series(rng.gamma(1.5, 20, len(dates)), index=dates)
    calibration = dates.year <= 2015
    reel, et_si = spei_et_si(pluie, eto, pluie, eto - 10, 3, calibration)
    contribution = (reel - et_si).dropna()
    assert (contribution <= 0).all()
    assert (contribution < 0).mean() > 0.9
