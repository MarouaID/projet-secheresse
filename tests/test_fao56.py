"""Tests des formules FAO-56 (src/fao56.py)."""
import numpy as np
import pytest

from src.fao56 import (
    constante_psychrometrique,
    ea_depuis_point_de_rosee,
    eto_hargreaves,
    eto_penman_monteith,
    pente_pression_vapeur,
    pression_vapeur_saturante,
    rayonnement_ciel_clair,
    rayonnement_extraterrestre,
    rayonnement_net,
)

# FAO-56, exemple 18 : Uccle (Bruxelles), 6 juillet (jour 187),
# latitude 50 degres 48' N, altitude 100 m. Resultat du guide : ETo = 3,9 mm/jour.
EX18 = dict(
    tmax=21.5, tmin=12.3, rs=22.07, ea=1.409, u2=2.078,
    pression_kpa=100.1, lat_deg=50.80, jour_annee=187, altitude_m=100,
)


def test_ex18_eto_penman_monteith():
    assert eto_penman_monteith(**EX18) == pytest.approx(3.9, abs=0.05)


def test_ex18_etapes_intermediaires():
    # Valeurs intermediaires donnees par le guide pour l'exemple 18.
    assert pente_pression_vapeur(16.9) == pytest.approx(0.122, abs=0.001)
    assert constante_psychrometrique(100.1) == pytest.approx(0.0666, abs=0.0001)
    ra = rayonnement_extraterrestre(50.80, 187)
    assert ra == pytest.approx(41.09, abs=0.1)
    rso = rayonnement_ciel_clair(ra, 100)
    assert rso == pytest.approx(30.90, abs=0.1)
    assert rayonnement_net(22.07, rso, 21.5, 12.3, 1.409) == pytest.approx(13.28, abs=0.05)


def test_pression_vapeur_exemple_3():
    # FAO-56, exemple 3 : e°(24,5) = 3,075 kPa et e°(15) = 1,705 kPa.
    assert pression_vapeur_saturante(24.5) == pytest.approx(3.075, abs=0.002)
    assert pression_vapeur_saturante(15.0) == pytest.approx(1.705, abs=0.002)
    # ea depuis le point de rosee = e° a cette temperature.
    assert ea_depuis_point_de_rosee(15.0) == pytest.approx(1.705, abs=0.002)


def test_rapport_rs_rso_plafonne_a_1():
    # Si Rs > Rso (cas des donnees avant 2001), Rnl est calcule comme si
    # Rs/Rso = 1 : le resultat doit etre le meme qu'avec Rso = Rs.
    rn_depasse = rayonnement_net(35.0, 30.0, 30.0, 15.0, 1.2)
    rn_plafond = rayonnement_net(35.0, 35.0, 30.0, 15.0, 1.2)
    assert rn_depasse == pytest.approx(rn_plafond)


def test_hargreaves_calcul_a_la_main():
    # Tmax 30, Tmin 15, Ra 40 : 0,0023 x 40,3 x racine(15) x 0,408 x 40 = 5,86
    assert eto_hargreaves(30.0, 15.0, 40.0) == pytest.approx(5.86, abs=0.01)


def test_plus_de_soleil_donne_plus_d_eto():
    # C'est le coeur de notre partie : a meteo egale, plus de rayonnement
    # = plus d'eau evaporee.
    peu = eto_penman_monteith(**{**EX18, "rs": 15.0})
    beaucoup = eto_penman_monteith(**{**EX18, "rs": 28.0})
    assert beaucoup > peu


def test_ra_exemple_8_fao56():
    # FAO-56, exemple 8 : latitude 20 degres sud, 3 septembre (jour 246).
    # Resultat du guide : Ra = 32,2 MJ/m2/jour.
    assert rayonnement_extraterrestre(-20.0, 246) == pytest.approx(32.2, abs=0.1)


def test_ra_marrakech_ete_superieur_hiver():
    hiver = rayonnement_extraterrestre(31.63, 355)  # ~21 decembre
    ete = rayonnement_extraterrestre(31.63, 172)    # ~21 juin
    assert ete > 2 * hiver


def test_ra_accepte_des_tableaux():
    ra = rayonnement_extraterrestre(np.array([30.75, 32.75]), np.array([1, 1]))
    assert ra.shape == (2,)
    # Plus au nord, moins de soleil en janvier.
    assert ra[0] > ra[1]
