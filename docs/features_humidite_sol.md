# Features d'humidité du sol — plaine du Haouz

**Notebook :** `notebooks/features_humidite_sol.ipynb`
**Source :** ERA5-Land journalier par case (`SWVL1` à `SWVL4`), 1981-2025.
**Sorties** (dans `features/` sur le Drive) :

| Fichier | Une ligne = | Clé de jointure |
|---|---|---|
| `humidite_sol_mensuel_cases.csv` | une case × un mois | `DATE`, `LAT`, `LON` (arrondis à 2 décimales) |
| `humidite_sol_mensuel_haouz.csv` | un mois, moyenne de la plaine | `DATE`, `YEAR`, `MONTH` |

## Calculs

- Surface (0-7 cm) = `SWVL1`
- Zone des racines (0-100 cm) = (7 × SWVL1 + 21 × SWVL2 + 72 × SWVL3) / 100
- Profondeur (100-289 cm) = `SWVL4`
- En mm d'eau sur le premier mètre : m³/m³ × 1000
- Calcul jour par jour, puis résumé par mois. Normale : 1981-2010.

## Colonnes

| Colonne | Description | Unité |
|---|---|---|
| SM_SURF_MEAN_M3M3 / SM_SURF_MIN_M3M3 | Surface : moyenne / minimum du mois | m³/m³ |
| SM_ROOT_MEAN_M3M3 | Zone des racines : moyenne du mois | m³/m³ |
| SM_ROOT_END_M3M3 | Zone des racines : dernier jour du mois | m³/m³ |
| SM_DEEP_MEAN_M3M3 | Profondeur : moyenne du mois | m³/m³ |
| SM_ROOT_MEAN_MM / SM_ROOT_END_MM | Eau dans le premier mètre (moyenne / dernier jour) | mm |
| SM_SURF_ROLL3_M3M3, SM_ROOT_ROLL3_M3M3 | Moyennes sur 3 mois glissants | m³/m³ |
| SM_ROOT_TREND_M3M3 | Variation par rapport au mois précédent | m³/m³ |
| SM_SURF_ANOM_M3M3, SM_ROOT_ANOM_M3M3 | Écart à la normale du même mois | m³/m³ |
| SM_ROOT_ZSCORE | Écart standardisé (0 = normal, −1 = sec, −2 = très sec) | — |
| N_DAYS, MONTH_COMPLETE | Contrôle | jours, booléen |

## Utilisation

- **Modèles** : `SM_ROOT_ZSCORE`, `SM_ROOT_ANOM_M3M3`, `SM_ROOT_ROLL3_M3M3`, `SM_ROOT_TREND_M3M3` sont les plus utiles, surtout pour la sécheresse agricole.
- **Module eau** : `SM_ROOT_END_MM` = l'eau déjà dans le sol au début du mois prévu.
- **Indice agricole** : `SM_ROOT_ZSCORE` est une proposition de base ; la définition finale de la cible est à décider en équipe.
- Toutes les features n'utilisent que le mois en cours et les mois passés. Les 2 premiers mois de 1981 n'ont pas de moyenne sur 3 mois (normal).
