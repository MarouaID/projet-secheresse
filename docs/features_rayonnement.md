# Features du rayonnement — plaine du Haouz

Ce document décrit les features du rayonnement produites par `src/construire_livrable_rayonnement.py` : ce que mesure chacune, comment s'en servir, et ce que les résultats recommandent pour le modèle et pour l'irrigation.

**En une phrase :** le soleil fixe le **niveau** de la demande en eau (57 % de l'ETo), mais ce sont surtout les **variations de pluie** qui font les sécheresses du Haouz. Le soleil reste un bon **signal** : un trimestre plus ensoleillé que d'habitude annonce souvent un mois sec.

---

## 1. Données de départ

- **Source** : ERA5-Land journalier (`ECMWF/ERA5_LAND/DAILY_AGGR`), extrait par `scripts/era5/extract_era5.py` (branche `temperature`) et récupéré depuis le Drive de l'équipe par `src/telecharger_era5_drive.py`.
- **Zone** : plaine du Haouz, 64 cases ERA5-Land d'environ 9 km.
- **Période** : 1981-2025, au pas mensuel.
- **Variables brutes utilisées** : rayonnement solaire (`SSRD_J_M2`), températures (`T2M_K`, `T2M_MAX_K`, `T2M_MIN_K`), point de rosée (`T2M_DEW_K`), pression (`PS_PA`).
- **Calcul** : l'ETo est calculée **jour par jour** pour chaque case (formule FAO-56), puis additionnée par mois.

**Sorties**, dans `data/processed/features/` :

| Fichier | Une ligne = | Clé de jointure |
| --- | --- | --- |
| `rayonnement_mensuel_cases.csv` | une case × un mois (34 560 lignes) | `DATE`, `LAT`, `LON` |
| `rayonnement_mensuel_haouz.csv` | un mois, moyenne des 64 cases (540 lignes) | `DATE` (+ `YEAR`, `MONTH`) |
| `rayonnement_sensibilite_par_mois.csv` | un mois du calendrier (12 lignes) | `MONTH` |

`DATE` est le premier jour du mois (`AAAA-MM-01`). `LAT` et `LON` sont **arrondis à 2 décimales** (31.8 et non 31.799999999999997). Si un autre fichier garde les valeurs brutes, il faut les arrondir avant la jointure, sinon les lignes ne se retrouvent pas.

---

## 2. Formules (FAO, Irrigation and Drainage Paper 56)

| Grandeur | Formule |
| --- | --- |
| Soleil maximum possible, Ra | équation 21 de FAO-56 (dépend seulement de la latitude et de la date) |
| ETo de Penman-Monteith | équation 6 de FAO-56, séparée en **terme soleil** + **terme air** |
| ETo de Hargreaves | équation 52 de FAO-56 (température seulement) |
| Anomalie du soleil (%) | 100 × (soleil du mois ÷ soleil normal du même mois − 1) |
| Anomalie de l'ETo (%) | 100 × (ETo du mois ÷ ETo normale du même mois − 1) |
| Indice de clarté | soleil reçu ÷ soleil maximum possible (Rs ÷ Ra) |
| Jour nuageux | un jour où l'indice de clarté est **sous 0,5** : moins de la moitié du soleil maximum arrive au sol |

---

## 3. Les features et leur rôle

### 3.1 Le soleil du mois

| Feature | Unité | Ce qu'elle mesure | Pourquoi elle est utile |
| --- | --- | --- | --- |
| `RS_MEAN_MJM2` | MJ/m²/jour | le soleil reçu au sol, en moyenne par jour | l'énergie qui évapore l'eau |
| `RS_NORMAL_MJM2` | MJ/m²/jour | le soleil **normal** de ce mois (moyenne 1981-2010) | la référence de comparaison |
| `CLEARNESS_INDEX` | 0 à 1 | la part du soleil maximum qui arrive au sol. 0,7 = ciel dégagé ; 0,4 = nuageux | **indique les nuages**, donc les chances de pluie |
| `CLOUDY_DAYS` | jours | le nombre de jours nuageux du mois (clarté sous 0,5). En moyenne 0,8 en juillet, 4,7 en décembre | mesure la **durée** des épisodes nuageux, comme `DRY_AIR_DAYS` pour l'humidité. Surtout utile en hiver |

### 3.2 Anomalie : le plus important

| Feature | Unité | Ce qu'elle mesure | Pourquoi elle est utile |
| --- | --- | --- | --- |
| `RS_ANOM_PCT` | % | l'écart du soleil à la normale. +10 = 10 % de soleil en plus que d'habitude | ce qui signale un mois anormal, pas simplement un été ensoleillé |
| `RS_ANOM_ROLL3_PCT` | % | la même chose, en moyenne sur le mois en cours et les 2 précédents | même échelle de temps que le SPEI 3. **Corrélation de −0,48 avec le SPEI 3 du mois suivant** |

### 3.3 La demande en eau (ETo)

| Feature | Unité | Ce qu'elle mesure | Pourquoi elle est utile |
| --- | --- | --- | --- |
| `ETO_MM` | mm/mois | l'eau que l'air pompe au sol et aux plantes (Penman-Monteith). C'est la colonne `eto` du README | pour le SPEI et le module Cultures |
| `ETO_ANOM_PCT` | % | l'écart de la demande en eau à la normale (1981-2010). +15 = l'air a pompé 15 % de plus que d'habitude | **le meilleur signal de cette partie : −0,65 avec le SPEI 3 du mois suivant**. C'est le côté « sortie d'eau » de la sécheresse agricole |
| `ETO_ANOM_ROLL3_PCT` | % | la même chose, en moyenne sur le mois en cours et les 2 précédents | même échelle de temps que le SPEI 3 (−0,60) |
| `ETO_RAD_MM` | mm/mois | la partie de l'ETo due au soleil | analyse |
| `RAD_SHARE_ETO` | 0 à 1 | la part du soleil dans l'ETo | analyse |
| `ETO_HG_MM` | mm/mois | l'ETo avec la température seulement (Hargreaves) | pour les **mois futurs**, quand le soleil n'est pas connu |

### 3.4 Analyse seulement (fichier Haouz uniquement)

| Colonne | Ce qu'elle mesure |
| --- | --- |
| `CONTRIB_RS_SPEI3` | ce que l'écart de soleil a ajouté au SPEI 3. Négatif = le soleil a rendu le mois plus sec. **Ne pas la donner au modèle** : elle est calculée à partir du SPEI du même mois |

### 3.5 Colonnes de contrôle (pas des features)

| Colonne | Rôle |
| --- | --- |
| `N_DAYS` | nombre de jours de données dans le mois |
| `MONTH_COMPLETE` | signale un mois incomplet ; à exclure de l'entraînement. Il n'y en a **aucun** |
| `N_CASES` | (fichier Haouz) nombre de cases utilisées pour la moyenne : 64 partout |

---

## 4. Valeurs manquantes

Elles sont marquées par une **case vide**, jamais par `-999` ni `0` (règle n°8 de l'équipe).

| Fichier | Cases vides | Pourquoi |
| --- | --- | --- |
| cases | `RS_ANOM_ROLL3_PCT` et `ETO_ANOM_ROLL3_PCT` : 128 chacune (64 cases × 2 mois) | janvier et février 1981 n'ont pas 2 mois avant eux |
| Haouz | `RS_ANOM_ROLL3_PCT`, `ETO_ANOM_ROLL3_PCT` et `CONTRIB_RS_SPEI3` : 2 chacune | même raison (calcul sur 3 mois) |

**Traitement conseillé** : commencer l'entraînement en **mars 1981**. Ne pas remplir ces cases : ce serait inventer des données.

---

## 5. Combien de features garder ?

Lien de chaque feature avec le SPEI 3 du **mois suivant** (corrélation, plaine du Haouz) :

| Feature | Lien |
| --- | --- |
| `ETO_ANOM_PCT` | **−0,65** |
| `ETO_ANOM_ROLL3_PCT` | −0,60 |
| `RS_ANOM_ROLL3_PCT` | −0,48 |
| `CLEARNESS_INDEX` | −0,43 (sans l'effet des saisons) |
| `CLOUDY_DAYS` | +0,38 |

**Noyau prioritaire (3 features) :**

| Feature | Raison |
| --- | --- |
| `ETO_ANOM_PCT` | le signal le plus fort : une demande en eau anormale |
| `RS_ANOM_ROLL3_PCT` | le meilleur signal du soleil seul |
| `CLEARNESS_INDEX` | les nuages, liés à la pluie |

**En option**, à tester et à retirer si elles n'apportent rien : `ETO_ANOM_ROLL3_PCT`, `CLOUDY_DAYS`, `RS_ANOM_PCT`. `ETO_MM` sert surtout au SPEI et aux cultures : sa valeur brute dépend beaucoup de la saison, son anomalie est plus utile au modèle.

**Attention aux doublons avec les autres parties** (corrélations sans l'effet des saisons) :

| Paire | Lien | Lecture |
| --- | --- | --- |
| `ETO_ANOM_PCT` ~ `VPD_ANOM_KPA` (humidité) | +0,81 | très liées : l'ETo contient la soif de l'air |
| `ETO_ANOM_PCT` ~ `T_ANOMALY` (température) | +0,77 | très liées : l'ETo contient la chaleur |
| `RS_ANOM_PCT` ~ `HR_ANOM_PCT` (humidité) | −0,55 | en partie liées : soleil = peu de nuages = air sec |
| `RS_ANOM_PCT` ~ `T_ANOMALY` (température) | +0,15 | presque indépendantes : le soleil apporte une information à lui |

**Démarche** : entraîner le modèle **avec et sans** ces features et comparer les erreurs (MAE) et le F1. Ne garder que celles qui améliorent vraiment le résultat.

---

## 6. Règle sur le temps

- Toutes les features n'utilisent que le mois en cours et les mois passés, jamais le futur.
- La « normale » est calculée sur **1981-2010 seulement**, comme pour la température et l'humidité.
- La moyenne sur 3 mois n'est calculée que si les 3 mois se suivent vraiment.
- **Pour prévoir le mois M+1, on décale la cible, pas les features :**

```python
import pandas as pd

base = pd.read_csv("tableau_equipe.csv", parse_dates=["DATE"])
soleil = pd.read_csv("data/processed/features/rayonnement_mensuel_haouz.csv", parse_dates=["DATE"])

colonnes = ["DATE", "ETO_ANOM_PCT", "RS_ANOM_ROLL3_PCT", "CLEARNESS_INDEX", "ETO_MM"]
base = base.merge(soleil[colonnes], on="DATE", how="left")      # left join : la base reste intacte
base["SPEI3_MOIS_SUIVANT"] = base["SPEI3"].shift(-1)            # la cible = le SPEI 3 du mois d'après
base = base[base["DATE"] >= "1981-03-01"]                       # sans les 2 premiers mois
```

Pour la version par case, on fait la jointure sur `["DATE", "LAT", "LON"]` et on décale la cible **case par case**.

---

## 7. Le tableau pratique pour l'irrigation

Le fichier `rayonnement_sensibilite_par_mois.csv` n'a **pas d'années** : chaque ligne est la **moyenne de 1981 à 2010** pour un mois du calendrier. C'est la référence « normale ».

| Mois | Soleil normal | ETo normale | Part du soleil | ETo si +10 % de soleil | Correction Hargreaves |
| --- | --- | --- | --- | --- | --- |
| janvier | 12,9 | 59 mm | 44 % | +3,9 % | × 1,03 |
| février | 16,0 | 71 mm | 53 % | +5,7 % | × 1,04 |
| mars | 20,3 | 110 mm | 58 % | +6,5 % | × 1,04 |
| **avril** | 23,7 | 128 mm | **64 %** | **+6,7 %** | × 1,04 |
| **mai** | 25,9 | 158 mm | **65 %** | +6,4 % | × 1,03 |
| **juin** | 27,6 | 181 mm | **65 %** | +6,4 % | × 1,03 |
| juillet | 27,0 | 208 mm | 61 % | +5,7 % | × 1,02 |
| août | 25,0 | 193 mm | 59 % | +5,6 % | × 1,05 |
| septembre | 21,4 | 148 mm | 57 % | +5,6 % | × 1,08 |
| octobre | 17,2 | 109 mm | 52 % | +5,3 % | × 1,10 |
| novembre | 13,7 | 73 mm | 44 % | +4,7 % | × 1,10 |
| décembre | 11,8 | 57 mm | 41 % | +3,1 % | × 1,04 |

Colonnes : `MONTH`, `MONTH_NAME`, `REFERENCE_PERIOD` (1981-2010), `RS_NORMAL_MJM2`, `ETO_NORMAL_MM`, `RAD_SHARE_PCT`, `ETO_INCREASE_PCT_IF_RS_PLUS10`, `HARGREAVES_CORRECTION`.

**Exemple 1 : ajuster l'irrigation (module Cultures)**

> En avril, le soleil est **5 %** au-dessus de la normale.
> Hausse de l'ETo = 6,7 % × (5 ÷ 10) ≈ **+3,3 %**
> ETo ajustée = 128 mm × 1,033 ≈ **133 mm**
> Besoin d'une culture = Kc × ETo. Avec un Kc de 0,7 : 0,7 × 133 ≈ **93 mm** au lieu de 90.

**Exemple 2 : ETo d'un mois futur**

> On ne connaît pas encore le soleil d'octobre, mais on peut prévoir sa température.
> ETo prévue = ETo de Hargreaves × **1,10**

---

## 8. Ce que disent les résultats

| Constat | Chiffre |
| --- | --- |
| Part du soleil dans l'ETo, sur l'année | **57 %** |
| Mois où le soleil pèse le plus | **avril à juin : 64-65 %** |
| Effet de +10 % de soleil sur l'ETo | **+5,6 %** sur l'année (de +3 % en décembre à +6,7 % en avril) |
| Variation du soleil d'un mois à l'autre par rapport à la normale | faible : **±5 %** en général (de −18 % à +14 % au plus) |
| Poids du soleil dans les variations du SPEI 3 | **0,12** point, contre **0,66** pour la pluie |
| Mois de sécheresse dus au soleil | **15 sur 125** |
| Lien entre un trimestre ensoleillé et le SPEI 3 | corrélation **−0,65** (−0,48 avec le mois suivant) |
| Lien entre une demande en eau anormale (`ETO_ANOM_PCT`) et le SPEI 3 du mois suivant | **−0,65** |
| Variation de la demande en eau par rapport à la normale | ±12 % en général (de −35 % à +62 % au plus) |
| Accord entre ERA5 et NASA sur le soleil | **0,4 %** d'écart, corrélation **0,99** |

**Comment lire ces deux résultats :**
- le soleil **cause** peu de sécheresse, car il varie peu d'une année à l'autre ;
- mais il **accompagne** fortement la sécheresse : soleil fort = pas de nuages = pas de pluie.

Il faut donc le voir comme un **témoin de la sécheresse**, pas comme son moteur.

---

## 9. Recommandations

**Pour le modèle de prévision**
1. Utiliser `ETO_MM` (Penman-Monteith) pour le SPEI et les cultures, **jamais** la colonne `PET` d'ERA5, qui est irréaliste (environ 9 mm/jour).
2. Ajouter le noyau `ETO_ANOM_PCT`, `RS_ANOM_ROLL3_PCT` et `CLEARNESS_INDEX`, puis vérifier qu'ils apportent quelque chose (MAE, F1), surtout `ETO_ANOM_PCT`, très lié au VPD et à la température.
3. Pour les mois futurs : ETo = `ETO_HG_MM` × `HARGREAVES_CORRECTION` du mois.

**Pour le module Cultures et l'application**

4. Besoin en eau = Kc × ETo : le soleil en représente plus de la moitié.
5. Ajuster l'irrigation selon le soleil, surtout **d'avril à juin** : +6 à +7 % d'eau pour 10 % de soleil en plus au printemps, +3 à +4 % en hiver.
6. En juillet, la demande est la plus forte (environ 208 mm), même avec un soleil normal.

**Pour les alertes de sécheresse**

7. Ne pas déclencher d'alerte sur le soleil seul : il ne fait basculer en sécheresse que 15 mois sur 125.
8. L'utiliser comme **amplificateur** : SPEI 3 proche de −1 + trimestre plus ensoleillé que la normale = **risque accru**.

---

## 10. Limites

| Limite | Conséquence | Qui la règle |
| --- | --- | --- |
| **Pluie provisoire** (ERA5-Land, en attendant CHIRPS) | `CONTRIB_RS_SPEI3` et le SPEI changeront un peu | Maroua (pluie) |
| **Vent fixé à 2 m/s** (valeur par défaut FAO), car le vent ERA5 est trop faible au Haouz | `ETO_MM`, `ETO_ANOM_PCT` et `ETO_RAD_MM` pourraient changer de quelques % | Soufiane (vent) |
| ERA5-Land un peu plus frais et plus humide que les stations | ETo peut-être légèrement sous-estimée (1 531 mm/an contre environ 1 600) | — |

Les colonnes du **soleil** (`RS_MEAN_MJM2`, `RS_NORMAL_MJM2`, `RS_ANOM_PCT`, `RS_ANOM_ROLL3_PCT`, `CLEARNESS_INDEX`, `CLOUDY_DAYS`) ne dépendent ni de la pluie ni du vent : **elles sont définitives**.

**Quand la pluie ou le vent arrivent**, relancer dans l'ordre :

```
python -m src.calculer_eto_era5
python -m src.calculer_spei
python -m src.effet_rayonnement
python -m src.construire_livrable_rayonnement
```

---

## 11. Petit dictionnaire

| Abréviation | Signification |
| --- | --- |
| **Rs** | soleil reçu au sol |
| **Ra** | soleil maximum possible (en haut de l'atmosphère) |
| **MJ/m²** | unité d'énergie solaire (mégajoule par mètre carré) |
| **ETo** | évapotranspiration de référence : l'eau que l'air pompe au sol et aux plantes |
| **Penman-Monteith** | la formule officielle de l'ETo (guide FAO-56) |
| **Hargreaves** | une formule plus simple de l'ETo, avec la température seulement |
| **FAO-56** | le guide de l'ONU pour l'agriculture qui définit ces calculs |
| **Kc** | coefficient de culture : besoin d'une culture = Kc × ETo |
| **SPEI 3** | note de sécheresse sur 3 mois (pluie − ETo). 0 = normal, −1 = sec, −2 = très sec |
| **Anomalie** | écart à la normale |
| **Corrélation** | de −1 à +1 : indique si deux séries varient ensemble (−1 = en sens inverse) |
| **ROLL3** | moyenne glissante sur 3 mois (le mois en cours + les 2 précédents) |
| **Indice de clarté** | soleil reçu ÷ soleil maximum possible. Proche de 0,7 = ciel dégagé |
| **Jour nuageux** | jour où moins de la moitié du soleil maximum arrive au sol (clarté sous 0,5) |
| **VPD** | « soif de l'air » : combien d'eau l'air peut encore absorber (partie humidité) |
| **ERA5-Land** | données météo européennes, en cases d'environ 9 km |
| **MAE / F1** | des notes pour juger un modèle : l'erreur moyenne, et la capacité à bien repérer les sécheresses |

## Sources

- FAO, Irrigation and Drainage Paper 56, *Crop evapotranspiration* : https://www.fao.org/4/X0490E/X0490E00.htm
- ERA5-Land journalier, catalogue Google Earth Engine : https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_LAND_DAILY_AGGR
- Vicente-Serrano et al. (2010), Journal of Climate 23 : définition du SPEI
