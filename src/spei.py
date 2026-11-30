"""
Calcul du SPEI (indice standardise pluie - evapotranspiration).

References :
- Vicente-Serrano, Begueria et Lopez-Moreno (2010), "A multiscalar drought
  index sensitive to global warming: the SPEI", Journal of Climate 23.
- Begueria, Vicente-Serrano, Reig et Latorre (2014), International Journal of
  Climatology 34 : recommandent la loi log-logistique generalisee ajustee par
  L-moments sans biais (methode du package R officiel "SPEI").
- Hosking et Wallis (1997), Regional Frequency Analysis : formules des
  L-moments et de la loi logistique generalisee (GLO).

L'idee en 3 temps
-----------------
1. Bilan d'eau du mois : D = pluie - ETo (mm).
   Negatif = l'air a pris plus d'eau qu'il n'en est tombe.
2. Cumul sur k mois (k = 3 pour le SPEI 3) : D3 = D(mois) + D(mois-1) + D(mois-2).
   On ne regarde que le passe : aucune fuite d'information.
3. Standardisation : pour chaque mois du calendrier separement (tous les
   janviers ensemble, tous les fevriers ensemble...), on ajuste une loi
   log-logistique sur la periode de CALIBRATION, puis on transforme chaque
   valeur en score : 0 = normal, -1 = sec, -2 = tres sec, +1 = humide.
   On separe les mois parce qu'un deficit de 100 mm est banal en juillet
   mais exceptionnel en janvier.

Pourquoi la forme "generalisee" (GLO) ?
---------------------------------------
La log-logistique a 3 parametres de l'article de 2010, ajustee sur ~30 ans,
echoue dans environ 4 % des cas (quand l'echantillon penche du "mauvais"
cote). La GLO est la meme loi, ecrite pour accepter les deux cotes : elle
s'ajuste toujours. C'est ce que fait le package R officiel depuis 2014.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

# Probabilite minimale : le SPEI est borne a -3 / +3 (au-dela, l'ajustement
# sur ~30 annees n'a plus de sens).
P_MIN = norm.cdf(-3.0)

# Seuils des classes (bornes hautes incluses), classiques pour SPI/SPEI.
CLASSES = [
    (-np.inf, -2.0, "secheresse extreme"),
    (-2.0, -1.5, "secheresse severe"),
    (-1.5, -1.0, "secheresse moderee"),
    (-1.0, 1.0, "normal"),
    (1.0, np.inf, "humide"),
]


def bilan_cumule(bilan: pd.Series, k: int) -> pd.Series:
    """Somme du bilan sur les k derniers mois (le mois en cours compris).
    Les k-1 premiers mois de la serie sont vides."""
    return bilan.rolling(k, min_periods=k).sum()


def l_moments(x) -> tuple:
    """L-moments sans biais : (lambda1, lambda2, tau3).

    lambda1 = moyenne, lambda2 = dispersion, tau3 = asymetrie (de -1 a 1).
    Calcules a partir des moments ponderes sans biais b0, b1, b2
    (Hosking et Wallis 1997, equations 2.4 et 2.5).
    """
    x = np.sort(np.asarray(x, dtype=float))
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 3:
        raise ValueError("il faut au moins 3 valeurs pour ajuster la loi")
    j = np.arange(1, n + 1)
    b0 = x.mean()
    b1 = np.sum((j - 1) / (n - 1) * x) / n
    b2 = np.sum((j - 1) * (j - 2) / ((n - 1) * (n - 2)) * x) / n
    lambda1 = b0
    lambda2 = 2 * b1 - b0
    lambda3 = 6 * b2 - 6 * b1 + b0
    return lambda1, lambda2, lambda3 / lambda2


def ajuster_glo(x) -> tuple:
    """Parametres (xi, alpha, k) de la loi logistique generalisee (GLO).

    xi = position (la mediane), alpha = echelle, k = forme (k = -tau3).
    k < 0 : la loi a un minimum, c'est la log-logistique de l'article de 2010.
    (Hosking et Wallis 1997, annexe A.7.)
    """
    lambda1, lambda2, tau3 = l_moments(x)
    k = -tau3
    if abs(k) < 1e-6:                     # cas symetrique : loi logistique
        return lambda1, lambda2, 0.0
    alpha = lambda2 * np.sin(k * np.pi) / (k * np.pi)
    xi = lambda1 - alpha * (1 / k - np.pi / np.sin(k * np.pi))
    return xi, alpha, k


def cdf_glo(x, xi: float, alpha: float, k: float):
    """Probabilite d'avoir une valeur <= x sous la loi GLO.

    F(x) = 1 / (1 + exp(-y)), avec y = -log(1 - k (x - xi) / alpha) / k.
    Hors des bornes de la loi, F vaut 0 (trop bas) ou 1 (trop haut).
    Les cases vides restent vides.
    """
    x = np.asarray(x, dtype=float)
    if k == 0:
        y = (x - xi) / alpha
    else:
        argument = 1 - k * (x - xi) / alpha
        with np.errstate(divide="ignore", invalid="ignore"):
            y = np.where(argument > 0, -np.log(argument) / k, np.inf if k > 0 else -np.inf)
    with np.errstate(over="ignore"):
        f = 1 / (1 + np.exp(-y))
    return np.where(np.isnan(x), np.nan, f)


def spei(bilan_k: pd.Series, calibration) -> pd.Series:
    """SPEI a partir du bilan cumule.

    Parameters
    ----------
    bilan_k : pandas.Series
        Bilan cumule sur k mois, indexe par la date (1er du mois).
    calibration : tableau de booleens
        True pour les mois qui servent a ajuster la loi (periode
        d'entrainement seulement, pour ne pas utiliser le futur).

    Returns
    -------
    pandas.Series
        SPEI, entre -3 et +3, meme index que bilan_k.
    """
    return spei_avec_reference(bilan_k, bilan_k, calibration)


def spei_avec_reference(bilan_k: pd.Series, reference_k: pd.Series, calibration) -> pd.Series:
    """Note `bilan_k` avec les lois ajustees sur `reference_k`.

    Sert aux experiences "et si" : on note un bilan modifie (par exemple avec
    un rayonnement normal) avec la MEME regle que le vrai bilan. La difference
    des deux SPEI vient alors seulement de la modification.
    Les deux series doivent avoir le meme index.
    """
    calibration = np.asarray(calibration, dtype=bool)
    mois = bilan_k.index.month
    resultat = pd.Series(np.nan, index=bilan_k.index, name="spei")
    for m in range(1, 13):
        du_mois = np.asarray(mois == m)
        reference = reference_k[du_mois & calibration].dropna()
        xi, alpha, k = ajuster_glo(reference)
        f = cdf_glo(bilan_k[du_mois], xi, alpha, k)
        f = np.clip(f, P_MIN, 1 - P_MIN)
        # Le second bornage enleve les erreurs d'arrondi (-3,0000000000000004).
        resultat[du_mois] = np.clip(norm.ppf(f), -3.0, 3.0)
    return resultat


def classe_secheresse(valeurs: pd.Series) -> pd.Series:
    """Classe de chaque valeur de SPEI (texte). Les cases vides restent vides."""
    bornes = [CLASSES[0][0]] + [haut for _, haut, _ in CLASSES]
    noms = [nom for _, _, nom in CLASSES]
    return pd.cut(valeurs, bins=bornes, labels=noms, right=True).astype("object")
