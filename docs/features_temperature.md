# Features de température — plaine du Haouz (mensuel, 1981-2025)

**Script :** `scripts/features/temperature/haouz_mensuel/features_temperature_haouz_mensuel.py`
**Entrée :** `data/processed/era5land_haouz_pixels_monthly_1981_2025_clean.csv` (ERA5-Land, 64 pixels de 0,1°)
**Sortie :** `data/processed/features/features_temperature_haouz_mensuel.csv`
**Tests :** `python -m pytest tests/test_features_temperature.py`

Une ligne = un mois (540 lignes, 1981-01 à 2025-12). Clé de jointure : `DATE` (AAAA-MM-01).
Valeurs = **moyenne des 64 pixels** du mois. L'ancien fichier `era5land_haouz_monthly_clean.csv` n'est plus utilisé (sa pluie est fausse de 13 %).

## Colonnes

| Colonne | Unité | Calcul | Rôle |
|---|---|---|---|
| `T2M_C`, `T2M_MAX_C`, `T2M_MIN_C` | °C | Température moyenne, max et min du mois | Contexte (ETo de Hargreaves) ; très corrélées entre elles, ne pas les mettre toutes dans le modèle |
| `T_AMPLITUDE_C` | °C | Tmax − Tmin | Ciel clair et air sec |
| `T_ANOM_C` | °C | T du mois − normale du même mois (1981-2010) | **Feature principale** : mois plus chaud que d'habitude |
| `TMAX_ANOM_C` | °C | Tmax du mois − normale (1981-2010) | Chaleur de jour ; r = +0,96 avec `T_ANOM_C`, garder l'une des deux |
| `T_ANOM_ROLL3_C` | °C | Moyenne de `T_ANOM_C` sur t, t-1, t-2 | Même échelle que le SPEI-3 |
| `T_ANOM_ROLL12_C` | °C | Moyenne de `T_ANOM_C` sur les 12 derniers mois | Réchauffement récent (remplace `T_ANNUAL_MEAN`) |
| `T_HOT_MONTH` | 0/1 | 1 si `TMAX_ANOM_C` dépasse son 90e percentile de 1981-2015 | Mois anormalement chaud |
| `T_HOT_CONSEC` | mois | Nombre de mois chauds d'affilée jusqu'à t | Durée des épisodes chauds |

**Noyau conseillé pour le modèle :** `T_ANOM_C`, `T_ANOM_ROLL3_C`, `T_ANOM_ROLL12_C`, `T_AMPLITUDE_C`.

## Règles respectées
- **Pas de futur :** chaque valeur du mois t n'utilise que t et les mois d'avant (test automatique : couper la série au mois t ne change aucune valeur passée).
- **Normales sur 1981-2010** seulement ; **seuil des mois chauds sur 1981-2015** (entraînement) seulement.
- **Cases vides** uniquement au début des moyennes glissantes : 2 mois pour `T_ANOM_ROLL3_C`, 11 pour `T_ANOM_ROLL12_C`.

## Ce qui a changé par rapport aux anciens fichiers
| Ancien | Problème | Nouveau |
|---|---|---|
| `T_ANNUAL_MEAN` (moyenne de l'année civile) | janvier contenait la chaleur de décembre (futur) | `T_ANOM_ROLL12_C` |
| `T_HEAT_CUMUL` (somme de l'année) | même problème | supprimé |
| `T_HOT_MONTH` (quantile de Tmax sur 1981-2025) | seuil calculé avec le test ; marquait surtout l'été | anomalie de Tmax, seuil sur 1981-2015 |
| `T_CLIM` sur la moyenne fausse | pluie et températures de l'ancien fichier | moyenne des 64 pixels |
| `T_ROLL3`, `T_ROLL12` en valeurs brutes, `min_periods=1` | surtout le cycle des saisons ; valeurs partielles au début | moyennes glissantes des **anomalies**, vides tant que la fenêtre est incomplète |

## Tableau master
`scripts/master/construire_master.py` joint tous les fichiers `data/processed/features/features_*_haouz_mensuel.csv` et crée `data/processed/master_haouz_mensuel.csv` (+ un rapport). Il ajoute `MONTH`, `MONTH_SIN`, `MONTH_COS`, `SPLIT` (train ≤ 2015, val 2016-2020, test ≥ 2021) et, quand le fichier `eto_spei` est livré, la persistance (`SPEI3_T`, `SPEI3_TM1`) et la cible `Y` = SPEI-3 du mois suivant. Il refuse un fichier avec des dates en double, des colonnes `LAT`/`LON` ou une colonne déjà fournie par un autre membre.
