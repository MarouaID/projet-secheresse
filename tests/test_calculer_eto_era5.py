"""Tests hors ligne de src/calculer_eto_era5.py."""
import numpy as np
import pandas as pd
import pytest

from src.calculer_eto_era5 import agreger_par_mois, ajouter_eto, choisir_vent, moyenne_zone


def jours_propres(debut: str, fin: str, lat: float = 31.5, lon: float = -8.0, rs: float = 20.0) -> pd.DataFrame:
    """Meme meteo tous les jours, pour un pixel, deja au format nettoye."""
    dates = pd.date_range(debut, fin, freq="D")
    return pd.DataFrame({
        "date": dates, "lat": lat, "lon": lon, "rs_mj_m2": rs,
        "tmax_c": 25.0, "tmin_c": 10.0, "tmoy_c": 17.0, "tdew_c": 5.0,
        "vent_2m_ms": 2.0, "pression_kpa": 95.0, "precip_mm": 1.0, "altitude_m": 500.0,
    })


def test_eto_egale_soleil_plus_air():
    d = ajouter_eto(jours_propres("2020-06-01", "2020-06-03"))
    assert d["eto_mm"].tolist() == pytest.approx((d["eto_soleil_mm"] + d["eto_air_mm"]).tolist())
    assert ((d["eto_mm"] > 2) & (d["eto_mm"] < 10)).all()
    assert (d["eto_hg_mm"] > 0).all()


def test_autre_colonne_de_rayonnement():
    # Avec plus de soleil, le terme soleil augmente et le terme air ne change pas.
    d = jours_propres("2020-06-01", "2020-06-01")
    d["rs_plus"] = 28.0
    normal = ajouter_eto(d)
    plus = ajouter_eto(d, colonne_rs="rs_plus")
    assert plus["eto_soleil_mm"].iloc[0] > normal["eto_soleil_mm"].iloc[0]
    assert plus["eto_air_mm"].iloc[0] == pytest.approx(normal["eto_air_mm"].iloc[0])


def test_somme_par_mois_et_mois_incomplet():
    d = ajouter_eto(jours_propres("2020-01-01", "2020-02-29"))
    d.loc[d["date"] == "2020-02-10", "eto_mm"] = np.nan      # un jour manquant en fevrier
    mensuel = agreger_par_mois(d)
    janvier = mensuel[mensuel["date"] == "2020-01-01"].iloc[0]
    fevrier = mensuel[mensuel["date"] == "2020-02-01"].iloc[0]
    assert janvier["n_jours"] == 31
    assert janvier["precip_era5_mm"] == pytest.approx(31.0)  # 1 mm par jour
    assert janvier["rs_mj_m2"] == pytest.approx(20.0)
    assert np.isnan(fevrier["eto_mm"])


def test_jours_nuageux():
    # Janvier : Ra ~ 21 MJ/m2. Soleil 20 = ciel clair ; soleil 5 = moins de la
    # moitie du maximum, donc jour nuageux. 5 jours nuageux sur 31.
    d = jours_propres("2020-01-01", "2020-01-31")
    d.loc[d.index[:5], "rs_mj_m2"] = 5.0
    mensuel = agreger_par_mois(ajouter_eto(d))
    assert mensuel.iloc[0]["jours_nuageux"] == 5


def test_choix_du_vent():
    d = jours_propres("2020-01-01", "2020-01-02").assign(vent_2m_ms=0.9)
    assert (choisir_vent(d, "fao_2ms")["vent_2m_ms"] == 2.0).all()
    assert (choisir_vent(d, "era5")["vent_2m_ms"] == 0.9).all()
    with pytest.raises(ValueError, match="inconnue"):
        choisir_vent(d, "autre")


def test_moyenne_des_pixels():
    a = ajouter_eto(jours_propres("2020-01-01", "2020-01-31", lat=31.5, rs=15.0))
    b = ajouter_eto(jours_propres("2020-01-01", "2020-01-31", lat=31.6, rs=25.0))
    zone = moyenne_zone(agreger_par_mois(pd.concat([a, b])), "test")
    assert len(zone) == 1
    assert zone.iloc[0]["rs_mj_m2"] == pytest.approx(20.0)
    assert zone.iloc[0]["zone"] == "test"
