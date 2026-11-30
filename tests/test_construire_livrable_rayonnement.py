"""Tests hors ligne de src/construire_livrable_rayonnement.py."""
import numpy as np
import pandas as pd
import pytest

from src.construire_livrable_rayonnement import (
    base_haouz,
    construire_features,
    ra_moyen_du_mois,
    table_par_mois,
)


def base_cases(annees=range(2005, 2016)):
    """Deux cases, soleil realiste (60 % du maximum), mars 2015 a +10 % sur la case A."""
    dates = pd.date_range(f"{annees[0]}-01-01", f"{annees[-1]}-12-01", freq="MS")
    tableaux = []
    for lat, lon in [(31.5, -8.0), (31.6, -7.9)]:
        b = pd.DataFrame({"DATE": dates, "LAT": lat, "LON": lon})
        b["rs_mj_m2"] = 0.6 * ra_moyen_du_mois(b["DATE"], b["LAT"])
        b["jours_nuageux"] = 2.0
        b["eto_mm"] = 100.0
        b["eto_soleil_mm"] = 60.0
        b["eto_hg_mm"] = 80.0
        b["n_jours"] = b["DATE"].dt.days_in_month
        tableaux.append(b)
    base = pd.concat(tableaux, ignore_index=True)
    a_mars_2015 = (base["LAT"] == 31.5) & (base["DATE"] == "2015-03-01")
    base.loc[a_mars_2015, "rs_mj_m2"] *= 1.10
    base.loc[a_mars_2015, "eto_mm"] = 120.0          # ETo 20 % au-dessus de la normale
    return base


def test_ra_moyen_hiver_plus_faible_que_ete():
    ra = ra_moyen_du_mois(pd.to_datetime(["2020-01-01", "2020-06-01"]), [31.55, 31.55])
    assert ra[1] > 1.5 * ra[0]


def test_format_comme_l_equipe():
    f = construire_features(base_cases(), ["LAT", "LON"])
    assert list(f.columns[:5]) == ["DATE", "YEAR", "MONTH", "LAT", "LON"]
    assert all(c == c.upper() for c in f.columns)
    assert len(f) == 2 * 11 * 12


def test_anomalie_par_rapport_a_la_normale_1981_2010():
    f = construire_features(base_cases(), ["LAT", "LON"]).set_index(["LAT", "LON", "DATE"])
    # La normale vient de 2005-2010 seulement : mars 2015 (+10 %) ne la change pas.
    # Tolerance 0,2 : les annees bissextiles decalent un peu Ra de mars.
    assert f.loc[(31.5, -8.0, pd.Timestamp("2015-03-01")), "RS_ANOM_PCT"] == pytest.approx(10.0, abs=0.2)
    assert f.loc[(31.6, -7.9, pd.Timestamp("2015-03-01")), "RS_ANOM_PCT"] == pytest.approx(0.0, abs=0.2)


def test_nouvelles_colonnes_eto_et_nuages():
    f = construire_features(base_cases(), ["LAT", "LON"]).set_index(["LAT", "LON", "DATE"])
    case_a = f.loc[(31.5, -8.0)]
    assert case_a.loc["2015-03-01", "ETO_ANOM_PCT"] == pytest.approx(20.0)
    assert case_a.loc["2015-02-01", "ETO_ANOM_PCT"] == pytest.approx(0.0)
    assert case_a.loc["2015-05-01", "ETO_ANOM_ROLL3_PCT"] == pytest.approx(20 / 3)
    assert case_a.loc["2015-02-01", "ETO_ANOM_ROLL3_PCT"] == pytest.approx(0.0)   # pas de futur
    assert case_a["ETO_ANOM_ROLL3_PCT"].iloc[:2].isna().all()
    assert (f["CLOUDY_DAYS"] == 2.0).all()


def test_moyenne_3_mois_sans_futur():
    f = construire_features(base_cases(), ["LAT", "LON"]).set_index(["LAT", "LON", "DATE"])
    case_a = f.loc[(31.5, -8.0)]
    assert case_a["RS_ANOM_ROLL3_PCT"].iloc[:2].isna().all()
    assert case_a.loc["2015-05-01", "RS_ANOM_ROLL3_PCT"] == pytest.approx(10 / 3, abs=0.2)
    assert case_a.loc["2015-02-01", "RS_ANOM_ROLL3_PCT"] == pytest.approx(0.0, abs=0.2)


def test_mois_manquant_pas_de_faux_cumul():
    base = base_cases()
    base = base[~((base["LAT"] == 31.5) & (base["DATE"] == "2014-06-01"))]
    f = construire_features(base, ["LAT", "LON"]).set_index(["LAT", "LON", "DATE"])
    # Juillet et aout 2014 touchent juin 2014 (absent) : pas de moyenne sur 3 mois.
    assert np.isnan(f.loc[(31.5, -8.0, pd.Timestamp("2014-07-01")), "RS_ANOM_ROLL3_PCT"])
    assert np.isnan(f.loc[(31.5, -8.0, pd.Timestamp("2014-08-01")), "RS_ANOM_ROLL3_PCT"])


def test_clarte_part_du_soleil_et_controle():
    f = construire_features(base_cases(), ["LAT", "LON"])
    assert f["CLEARNESS_INDEX"].to_numpy() == pytest.approx(np.full(len(f), 0.6), abs=0.07)
    assert f["RAD_SHARE_ETO"].to_numpy() == pytest.approx((f["ETO_RAD_MM"] / f["ETO_MM"]).to_numpy())
    assert f["MONTH_COMPLETE"].all()


def test_version_haouz():
    zone = base_haouz(base_cases())
    assert (zone["n_cases"] == 2).all()
    f = construire_features(zone, [])
    assert "LAT" not in f.columns
    assert len(f) == 11 * 12
    assert f["RS_ANOM_ROLL3_PCT"].iloc[:2].isna().all()


def test_table_par_mois():
    base = base_cases()
    zone = base_haouz(base)
    effet = pd.DataFrame({"eto_mm": 100.0, "eto_rs_plus10_mm": 106.0},
                         index=pd.DatetimeIndex(zone["DATE"]))
    table = table_par_mois(effet, zone, 2005, 2010)
    assert len(table) == 12
    assert table.loc[3, "MONTH_NAME"] == "mars"
    assert table.loc[1, "REFERENCE_PERIOD"] == "2005-2010"
    assert table.loc[1, "RAD_SHARE_PCT"] == pytest.approx(60.0)
    assert table.loc[1, "ETO_INCREASE_PCT_IF_RS_PLUS10"] == pytest.approx(6.0)
    assert table.loc[1, "HARGREAVES_CORRECTION"] == pytest.approx(100 / 80)
