"""Tests des features de temperature et du tableau master.

    python -m pytest tests/test_features_temperature.py
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

RACINE = Path(__file__).resolve().parents[1]


def charger(chemin):
    spec = importlib.util.spec_from_file_location(Path(chemin).stem, RACINE / chemin)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


temp = charger("scripts/features/temperature/haouz_mensuel/features_temperature_haouz_mensuel.py")
master = charger("scripts/master/construire_master.py")


def faux_pixels(seed=0):
    """64 pixels x 540 mois avec un cycle saisonnier, une tendance et du bruit."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("1981-01-01", "2025-12-01", freq="MS")
    t = np.arange(len(dates))
    base = 19 - 8 * np.cos(2 * np.pi * (dates.month - 1) / 12) + 0.003 * t + rng.normal(0, 0.8, len(dates))
    lignes = []
    for i in range(64):
        tm = base + rng.normal(0, 0.2, len(dates))
        lignes.append(pd.DataFrame({"DATE": dates, "LAT": 31 + i // 8 * 0.1, "LON": -8.8 + i % 8 * 0.1,
                                    "T2M_C": tm, "T2M_MAX_C": tm + 7, "T2M_MIN_C": tm - 7}))
    return pd.concat(lignes, ignore_index=True)


@pytest.fixture(scope="module")
def features():
    f = temp.construire(temp.moyenne_haouz(faux_pixels()))
    temp.controler(f)
    return f


def test_forme(features):
    assert len(features) == 540 and features["DATE"].is_unique
    assert list(features.columns) == temp.COLONNES


def test_pas_de_futur(features):
    """Couper la serie au mois t ne doit changer aucune valeur jusqu'a t.
    (Seul le seuil T_HOT_MONTH depend de 1981-2015 : on coupe apres 2015.)"""
    m = temp.moyenne_haouz(faux_pixels())
    for coupure in ["2016-06-01", "2020-01-01", "2023-11-01"]:
        partiel = temp.construire(m.loc[:coupure])
        complet = features[features["DATE"] <= coupure].reset_index(drop=True)
        pd.testing.assert_frame_equal(partiel, complet)


def test_normale_sans_le_futur(features):
    """Changer les annees apres 2010 ne change pas l'anomalie avant 2011."""
    m = temp.moyenne_haouz(faux_pixels())
    m2 = m.copy()
    m2.loc["2011":, "T2M_C"] += 5
    a = temp.construire(m).set_index("DATE").loc[:"2010", "T_ANOM_C"]
    b = temp.construire(m2).set_index("DATE").loc[:"2010", "T_ANOM_C"]
    pd.testing.assert_series_equal(a, b)


def test_pixels_manquants():
    p = faux_pixels()
    p = p.drop(p.index[0])
    with pytest.raises(ValueError):
        temp.moyenne_haouz(p)


def test_master_cible_decalee(tmp_path, features):
    f1 = tmp_path / "features_temperature_haouz_mensuel.csv"
    features.to_csv(f1, index=False)
    spei = pd.DataFrame({"DATE": features["DATE"], "SPEI3_CHIRPS": np.arange(540, dtype=float)})
    f2 = tmp_path / "features_eto_spei_haouz_mensuel.csv"
    spei.to_csv(f2, index=False)
    m, _, _ = master.construire([f2, f1], "SPEI3_CHIRPS")
    master.controler(m)
    assert m.loc[10, "Y"] == 11 and m.loc[10, "SPEI3_T"] == 10 and m.loc[10, "SPEI3_TM1"] == 9
    assert np.isnan(m["Y"].iloc[-1])
    assert (m.loc[m.DATE.dt.year <= 2015, "SPLIT"] == "train").all()
    assert (m.loc[m.DATE.dt.year >= 2021, "SPLIT"] == "test").all()


def test_master_refuse_doublons(tmp_path, features):
    f1 = tmp_path / "features_a_haouz_mensuel.csv"
    f2 = tmp_path / "features_b_haouz_mensuel.csv"
    features.to_csv(f1, index=False)
    features.to_csv(f2, index=False)
    with pytest.raises(ValueError):
        master.construire([f1, f2], "SPEI3_CHIRPS")


def test_master_refuse_par_case(tmp_path, features):
    f = tmp_path / "features_x_haouz_mensuel.csv"
    features.assign(LAT=31.0, LON=-8.0).to_csv(f, index=False)
    with pytest.raises(ValueError):
        master.construire([f], "SPEI3_CHIRPS")
