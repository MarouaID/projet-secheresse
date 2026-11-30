"""Tests des formules du SPEI (src/spei.py)."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import fisk

from src.spei import (
    ajuster_glo,
    bilan_cumule,
    cdf_glo,
    classe_secheresse,
    l_moments,
    spei,
)


def serie_mensuelle(n_annees: int = 40, graine: int = 0) -> pd.Series:
    """Bilan mensuel synthetique : chaque mois a sa propre loi log-logistique,
    comme dans la realite (juillet tres negatif, janvier proche de 0)."""
    rng = np.random.default_rng(graine)
    dates = pd.date_range("1980-01-01", periods=12 * n_annees, freq="MS")
    origine = -300 + 20 * np.cos(2 * np.pi * (dates.month - 1) / 12) * 5
    valeurs = fisk.rvs(c=6, loc=origine, scale=200, random_state=rng)
    return pd.Series(valeurs, index=dates)


def test_l_moments_serie_symetrique():
    # Calcul a la main pour 1, 2, 3 : moyenne 2, lambda2 = 2/3, asymetrie 0.
    lambda1, lambda2, tau3 = l_moments([3.0, 1.0, 2.0])
    assert lambda1 == pytest.approx(2.0)
    assert lambda2 == pytest.approx(2 / 3)
    assert tau3 == pytest.approx(0.0)


def test_glo_mediane_et_bornes():
    # Au point xi (la mediane), la probabilite vaut 0,5.
    assert cdf_glo(np.array([10.0]), 10.0, 5.0, -0.2)[0] == pytest.approx(0.5)
    # k < 0 : loi bornee en bas (xi + alpha/k = -15) -> probabilite 0 dessous.
    assert cdf_glo(np.array([-100.0]), 10.0, 5.0, -0.2)[0] == 0.0
    # k > 0 : loi bornee en haut (xi + alpha/k = 35) -> probabilite 1 dessus.
    assert cdf_glo(np.array([100.0]), 10.0, 5.0, 0.2)[0] == 1.0
    assert np.isnan(cdf_glo(np.array([np.nan]), 10.0, 5.0, -0.2)[0])


def test_glo_reproduit_la_loglogistique():
    # Sur un grand echantillon log-logistique ("fisk" dans scipy), la GLO
    # ajustee donne les memes probabilites que la vraie loi.
    vraie = fisk(c=5.0, loc=-100.0, scale=150.0)
    x = vraie.rvs(size=20000, random_state=1)
    xi, alpha, k = ajuster_glo(x)
    assert k < 0
    quantiles = vraie.ppf([0.05, 0.25, 0.5, 0.75, 0.95])
    assert cdf_glo(quantiles, xi, alpha, k) == pytest.approx(
        [0.05, 0.25, 0.5, 0.75, 0.95], abs=0.01
    )


def test_ajustement_ne_tombe_jamais_en_panne():
    # 2000 echantillons de 30 valeurs (30 ans de calibration) : toujours un
    # resultat fini. L'ancienne methode echouait dans ~4 % des cas.
    rng = np.random.default_rng(0)
    for _ in range(2000):
        x = fisk.rvs(c=6, loc=-300, scale=200, size=30, random_state=rng)
        assert np.isfinite(ajuster_glo(x)).all()


def test_bilan_cumule_sur_3_mois():
    resultat = bilan_cumule(pd.Series([1.0, 2.0, 3.0, 4.0]), 3)
    assert np.isnan(resultat[0]) and np.isnan(resultat[1])
    assert resultat[2] == 6.0 and resultat[3] == 9.0


def test_spei_centre_reduit_sur_la_calibration():
    bilan = serie_mensuelle()
    calibration = bilan.index.year < 2010
    s = spei(bilan, calibration)
    assert s[calibration].mean() == pytest.approx(0.0, abs=0.1)
    assert s[calibration].std() == pytest.approx(1.0, abs=0.1)
    assert s.between(-3, 3).all()


def test_spei_plus_de_deficit_donne_plus_sec():
    bilan = serie_mensuelle()
    s = spei(bilan, bilan.index.year < 2010)
    juillets = bilan.index.month == 7
    # Dans un meme mois, l'ordre du bilan et l'ordre du SPEI sont identiques.
    ordre_bilan = bilan[juillets].rank()
    ordre_spei = s[juillets].rank()
    assert (ordre_bilan == ordre_spei).all()


def test_pas_de_fuite_d_information():
    # Modifier les annees apres la calibration ne change pas le SPEI des
    # annees de calibration : le futur n'est jamais utilise.
    bilan = serie_mensuelle()
    calibration = bilan.index.year < 2010
    avant = spei(bilan, calibration)
    modifie = bilan.copy()
    modifie[~calibration] = modifie[~calibration] - 500
    apres = spei(modifie, calibration)
    pd.testing.assert_series_equal(avant[calibration], apres[calibration])


def test_classes():
    classes = classe_secheresse(pd.Series([-2.5, -1.7, -1.2, 0.0, 1.5, np.nan]))
    assert classes.tolist()[:5] == [
        "secheresse extreme",
        "secheresse severe",
        "secheresse moderee",
        "normal",
        "humide",
    ]
    assert pd.isna(classes.iloc[5])
