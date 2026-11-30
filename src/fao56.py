"""
Formules du guide FAO-56 (Allen et al., 1998) utilisees par la partie
"rayonnement" du projet.

Reference : FAO Irrigation and Drainage Paper 56, chapitre 3.
Les numeros d'equation renvoient a ce guide.

Contenu :
- rayonnement extraterrestre Ra (etape 2, controles) ;
- ETo de Penman-Monteith, au pas journalier (etape 3) ;
- ETo de Hargreaves, qui n'a besoin que de la temperature (etape 3).

Unites : temperatures en degC, rayonnement en MJ/m2/jour, pression en kPa,
vent en m/s, ETo en mm/jour.
"""
import numpy as np

# Constante solaire (MJ/m2/min), FAO-56.
GSC = 0.0820

# Constante de Stefan-Boltzmann (MJ/K4/m2/jour), FAO-56.
SIGMA = 4.903e-9

# Albedo de la culture de reference (gazon), FAO-56.
ALBEDO = 0.23


def rayonnement_extraterrestre(lat_deg, jour_annee):
    """Rayonnement au sommet de l'atmosphere, Ra (MJ/m2/jour).

    C'est le maximum theorique d'energie solaire pour un lieu et un jour :
    il ne depend que de la latitude et de la date (pas des nuages). Le
    rayonnement mesure au sol (Rs) doit toujours etre plus petit.

    FAO-56, equations 21 (Ra), 23 (dr), 24 (declinaison), 25 (angle ws).

    Parameters
    ----------
    lat_deg : float ou tableau
        Latitude en degres decimaux (positive au nord).
    jour_annee : int ou tableau
        Numero du jour dans l'annee (1 = 1er janvier).

    Returns
    -------
    float ou numpy.ndarray
        Ra en MJ/m2/jour.
    """
    phi = np.radians(np.asarray(lat_deg, dtype=float))
    j = np.asarray(jour_annee, dtype=float)

    dr = 1 + 0.033 * np.cos(2 * np.pi * j / 365)            # distance Terre-Soleil
    delta = 0.409 * np.sin(2 * np.pi * j / 365 - 1.39)       # declinaison solaire
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(delta), -1, 1))  # angle au coucher

    return (24 * 60 / np.pi) * GSC * dr * (
        ws * np.sin(phi) * np.sin(delta) + np.cos(phi) * np.cos(delta) * np.sin(ws)
    )


# ----------------------------------------------------------------------------
# Briques de Penman-Monteith
# ----------------------------------------------------------------------------

def pression_vapeur_saturante(t):
    """e°(T) : quantite maximale de vapeur que l'air peut contenir a T (kPa).
    FAO-56, equation 11."""
    t = np.asarray(t, dtype=float)
    return 0.6108 * np.exp(17.27 * t / (t + 237.3))


def pente_pression_vapeur(t):
    """Delta : pente de la courbe e°(T) a la temperature T (kPa/degC).
    FAO-56, equation 13."""
    t = np.asarray(t, dtype=float)
    return 4098 * pression_vapeur_saturante(t) / (t + 237.3) ** 2


def constante_psychrometrique(pression_kpa):
    """gamma (kPa/degC), FAO-56, equation 8."""
    return 0.665e-3 * np.asarray(pression_kpa, dtype=float)


def rayonnement_ciel_clair(ra, altitude_m):
    """Rso : rayonnement au sol par ciel clair (MJ/m2/jour).
    FAO-56, equation 37 : Rso = (0,75 + 2e-5 * altitude) * Ra.

    On utilise cette formule plutot que le Rso de NASA POWER, qui depasse
    Rs sur 11 % des jours avant 2001 (ancienne source SRB)."""
    return (0.75 + 2e-5 * np.asarray(altitude_m, dtype=float)) * ra


def rayonnement_net(rs, rso, tmax, tmin, ea):
    """Rn : energie qui reste au sol pour evaporer l'eau (MJ/m2/jour).

    Rn = Rns - Rnl
    - Rns (equation 38) : soleil recu moins la part renvoyee (albedo 0,23).
    - Rnl (equation 39) : chaleur perdue par le sol vers le ciel, la nuit
      surtout. Elle est plus forte par ciel clair (Rs/Rso proche de 1) et par
      air sec (ea faible). Le rapport Rs/Rso est plafonne a 1, comme le
      demande FAO-56.
    """
    rs = np.asarray(rs, dtype=float)
    rns = (1 - ALBEDO) * rs
    rapport_ciel = np.minimum(rs / rso, 1.0)
    tmax_k4 = (np.asarray(tmax, dtype=float) + 273.16) ** 4
    tmin_k4 = (np.asarray(tmin, dtype=float) + 273.16) ** 4
    rnl = (
        SIGMA * (tmax_k4 + tmin_k4) / 2
        * (0.34 - 0.14 * np.sqrt(ea))
        * (1.35 * rapport_ciel - 0.35)
    )
    return rns - rnl


# ----------------------------------------------------------------------------
# ETo
# ----------------------------------------------------------------------------

def eto_penman_monteith(tmax, tmin, rs, ea, u2, pression_kpa, lat_deg, jour_annee, altitude_m):
    """ETo journaliere de Penman-Monteith FAO-56 (mm/jour), equation 6.
    Somme des deux termes de termes_penman_monteith()."""
    soleil, air = termes_penman_monteith(
        tmax, tmin, rs, ea, u2, pression_kpa, lat_deg, jour_annee, altitude_m
    )
    return soleil + air


def termes_penman_monteith(tmax, tmin, rs, ea, u2, pression_kpa, lat_deg, jour_annee, altitude_m):
    """Les deux morceaux de l'ETo de Penman-Monteith FAO-56 (mm/jour), equation 6.

    Renvoie (terme_soleil, terme_air) ; ETo = terme_soleil + terme_air.

    ETo = [0,408 Delta (Rn - G) + gamma 900/(T+273) u2 (es - ea)]
          / [Delta + gamma (1 + 0,34 u2)]

    Le premier terme vient du soleil (Rn), le second de l'air sec et du
    vent (es - ea). G (chaleur stockee dans le sol) vaut 0 au pas journalier
    (equation 42).

    Parameters
    ----------
    tmax, tmin : temperatures max et min (degC)
    rs : rayonnement au sol, ciel reel (MJ/m2/jour)
    ea : pression de vapeur reelle (kPa), voir ea_depuis_point_de_rosee()
    u2 : vent a 2 m (m/s)
    pression_kpa : pression de l'air (kPa)
    lat_deg, jour_annee : pour calculer Ra puis Rso
    altitude_m : altitude, pour Rso
    """
    tmax = np.asarray(tmax, dtype=float)
    tmin = np.asarray(tmin, dtype=float)
    u2 = np.asarray(u2, dtype=float)
    ea = np.asarray(ea, dtype=float)

    t = (tmax + tmin) / 2                                   # equation 9
    es = (pression_vapeur_saturante(tmax) + pression_vapeur_saturante(tmin)) / 2  # eq. 12
    delta = pente_pression_vapeur(t)
    gamma = constante_psychrometrique(pression_kpa)

    ra = rayonnement_extraterrestre(lat_deg, jour_annee)
    rso = rayonnement_ciel_clair(ra, altitude_m)
    rn = rayonnement_net(rs, rso, tmax, tmin, ea)
    g = 0.0

    denominateur = delta + gamma * (1 + 0.34 * u2)
    terme_soleil = 0.408 * delta * (rn - g) / denominateur
    terme_air = gamma * (900 / (t + 273)) * u2 * (es - ea) / denominateur
    return terme_soleil, terme_air


def ea_depuis_point_de_rosee(tdew):
    """Pression de vapeur reelle ea (kPa) a partir du point de rosee.
    FAO-56, equation 14 : ea = e°(Tdew). C'est la methode preferee du guide."""
    return pression_vapeur_saturante(tdew)


def eto_hargreaves(tmax, tmin, ra):
    """ETo journaliere de Hargreaves (mm/jour), FAO-56 equation 52.

    ETo = 0,0023 (T + 17,8) racine(Tmax - Tmin) * 0,408 Ra

    N'a besoin que de la temperature (Ra se calcule avec la date) : c'est la
    formule utilisee pour les mois futurs, ou le rayonnement n'est pas connu.
    Le facteur 0,408 convertit Ra de MJ/m2/jour en mm/jour d'eau evaporee.
    """
    tmax = np.asarray(tmax, dtype=float)
    tmin = np.asarray(tmin, dtype=float)
    t = (tmax + tmin) / 2
    return 0.0023 * (t + 17.8) * np.sqrt(tmax - tmin) * 0.408 * ra
