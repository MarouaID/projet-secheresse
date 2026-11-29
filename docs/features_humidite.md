# Features d'humidité — plaine du Haouz

Ce document décrit les features d'humidité produites par `notebooks/features_humidite.ipynb` : ce que mesure chacune, pourquoi elle est utile pour prévoir la sécheresse, et lesquelles garder en priorité.

## 1. Données de départ

- **Source** : ERA5-Land journalier (`ECMWF/ERA5_LAND/DAILY_AGGR`), extrait par `scripts/era5/extract_era5.py`.
- **Zone** : plaine du Haouz, cases ERA5-Land d'environ 9 km (64 cases).
- **Variables brutes utilisées** : point de rosée (`T2M_DEW_K`), température moyenne, maximale et minimale (`T2M_K`, `T2M_MAX_K`, `T2M_MIN_K`), pression au sol (`PS_PA`).
- **Sortie** : deux versions dans `data/processed/features/` :
  - `humidite_mensuel_cases.csv` : une ligne = une case × un mois (clé `DATE`, `LAT`, `LON`) ;
  - `humidite_mensuel_haouz.csv` : une ligne = un mois, moyenne de toute la plaine (clé `DATE`, `YEAR`, `MONTH`), au même format que le fichier mensuel ERA5-Land de l'équipe.
- **Clé de jointure** : `DATE` (premier jour du mois, AAAA-MM-01), `LAT`, `LON`.

L'humidité est calculée **jour par jour**, puis résumée par mois. Les formules ne sont pas linéaires : les appliquer à des moyennes mensuelles fausserait le résultat.

## 2. Formules (FAO, Irrigation and Drainage Paper 56)

Températures en °C, pressions en kPa.

| Grandeur | Formule |
| --- | --- |
| Pression de vapeur à saturation | e_s(T) = 0,6108 × exp(17,27 T / (T + 237,3)) |
| Pression de vapeur réelle | e_a = e_s(point de rosée) |
| Humidité relative (%) | 100 × e_a / e_s(T moyenne) |
| VPD (kPa) | (e_s(T max) + e_s(T min)) / 2 − e_a |
| Humidité spécifique (g/kg) | 1000 × 0,622 e_a / (P − 0,378 e_a) |

## 3. Les features et leur rôle

### 3.1 Valeurs du mois : l'état de l'air

| Feature | Unité | Ce qu'elle mesure | Pourquoi elle est utile |
| --- | --- | --- | --- |
| `Q_MEAN_GKG` | g/kg | La quantité réelle de vapeur d'eau dans l'air | Sécheresse météorologique : sans eau dans l'air, il ne pleut pas |
| `TD_MEAN_C` | °C | La même information, exprimée en température | Très utilisée en météo ; presque redondante avec `Q_MEAN_GKG` |
| `HR_MEAN_PCT` | % | À quel point l'air est proche de la saturation | Joue à la fois sur la pluie et sur l'évaporation |
| `VPD_MEAN_KPA` | kPa | La « soif de l'air » : combien d'eau il peut encore absorber | Sécheresse agricole : la variable la plus liée au stress des plantes et au dessèchement des sols |

### 3.2 Extrêmes et durée : au-delà de la moyenne

| Feature | Unité | Ce qu'elle mesure | Pourquoi elle est utile |
| --- | --- | --- | --- |
| `HR_MIN_PCT` | % | L'humidité relative du jour le plus sec du mois | Les jours extrêmes font plus de dégâts que la moyenne |
| `VPD_MAX_KPA` | kPa | Le VPD du jour le plus « assoiffé » | Repère les vagues de chaleur sèche |
| `DRY_AIR_DAYS` | jours | Le nombre de jours où l'humidité relative est sous 30 % | Mesure la durée des épisodes secs, pas seulement leur intensité |

### 3.3 Features dans le temps : tendance et anomalie

| Feature | Unité | Ce qu'elle mesure | Pourquoi elle est utile |
| --- | --- | --- | --- |
| `HR_ROLL3_PCT`, `VPD_ROLL3_KPA`, `Q_ROLL3_GKG` | %, kPa, g/kg | La moyenne sur 3 mois glissants (mois en cours + 2 précédents) | Une sécheresse s'installe lentement ; même échelle de temps que le SPI 3 |
| `HR_ANOM_PCT`, `VPD_ANOM_KPA`, `Q_ANOM_GKG` | %, kPa, g/kg | L'écart à la normale de ce mois, pour cette case | Le plus important : ce qui signale une sécheresse, c'est un mois plus sec que d'habitude, pas simplement un été sec. C'est la logique du SPI |

### 3.4 Colonnes de contrôle (pas des features)

| Colonne | Rôle |
| --- | --- |
| `N_DAYS` | Nombre de jours de données dans le mois |
| `MONTH_COMPLETE` | Signale un mois incomplet ; à exclure de l'entraînement, jamais donnée au modèle |

## 4. Combien de features garder ?

Le notebook propose **13 features d'humidité**. Ce n'est pas trop pour les modèles prévus (XGBoost, LightGBM), avec environ 35 000 lignes (64 cases × environ 540 mois). Mais plusieurs features se recoupent, et l'ensemble de l'équipe risque d'atteindre 50 features ou plus.

**Démarche proposée** : proposer un ensemble large, puis garder les plus utiles après la fusion, en regardant les corrélations entre variables et l'importance de chacune dans le modèle.

**Noyau prioritaire (6 features)** :

| Feature | Raison |
| --- | --- |
| `Q_MEAN_GKG` | Quantité d'eau dans l'air : lien direct avec la pluie |
| `HR_MEAN_PCT` | Sécheresse de l'air, utile pour la pluie et l'évaporation |
| `VPD_MEAN_KPA` | Stress des plantes, pour la sécheresse agricole |
| `DRY_AIR_DAYS` | Durée des épisodes secs |
| `Q_ANOM_GKG` | Mois plus sec que d'habitude en eau dans l'air |
| `VPD_ANOM_KPA` | Mois plus « assoiffé » que d'habitude |

**En option**, à tester et à retirer si elles n'apportent rien : `TD_MEAN_C` (redondante avec `Q_MEAN_GKG`), `HR_MIN_PCT`, `VPD_MAX_KPA`, les moyennes sur 3 mois, `HR_ANOM_PCT`.

## 5. Règle sur le temps

Toutes les features n'utilisent que le mois en cours et les mois passés, jamais le futur. La « normale » des écarts est calculée uniquement sur la période d'entraînement (1981-2010, la même que pour les features de température), pour que le modèle ne voie pas les années de test.

## 6. Pistes pour plus tard

- **Vapeur d'eau totale dans l'atmosphère** (ERA5, version atmosphère) : plus liée à la pluie que l'humidité au sol, mais absente d'ERA5-Land.
- **Point de rosée minimum et maximum** (`dewpoint_temperature_2m_min` et `_max`, disponibles dans ERA5-Land) : pour calculer l'humidité minimale et maximale de chaque jour.
- **Humidité du sol** (`SWVL1` à `SWVL4`, déjà dans le fichier ERA5-Land) : à confirmer avec l'équipe si elle fait partie du paramètre « humidité ».

## Sources

- FAO, Irrigation and Drainage Paper 56, *Crop evapotranspiration* : https://www.fao.org/4/X0490E/X0490E00.htm
- ERA5-Land journalier, catalogue Google Earth Engine : https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_LAND_DAILY_AGGR
