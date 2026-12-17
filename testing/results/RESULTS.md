# Résultats des expériences — Prévision sécheresse Haouz
**Auteur** : Mariam  
**Objectif** : Prédire SPEI_3(t+1) — sécheresse météorologique 1 mois à l'avance  
**Datasets** : ERA5-Land 1950-2025 (ERA5) et ERA5-Land+CHIRPS 1981-2025  
**Référence** : NASA POWER (RESEARCH_LOG.md)  
**Splits** : Train ≤2015 | Val 2016-2020 | Test 2021-2025

---

## 1. Contexte et données

| Dataset | Source précip | Période | Rows |
|---|---|---|---|
| ERA5_1950 | ERA5 TP_M | 1950-2025 | 912 |
| ERA5_CHIRPS_1981 | CHIRPS | 1981-2025 | 540 |
| NASA POWER (référence) | PRECTOTCORR | 1981-2025 | 540 |

Variables ERA5 supplémentaires vs NASA POWER : SWVL1-4, U10, V10, PS_HPA, SSRD_MJ_M2

---

## 2. Phase 1 — Autocorrélation (choix de la cible)

| Variable | lag1 | lag2 | lag3 |
|---|---|---|---|
| TP_MM (ERA5_1950) | 0.315 | 0.080 | -0.061 |
| SPEI_1 | 0.391 | 0.217 | 0.153 |
| **SPEI_3** | **0.817** | **0.569** | **0.337** |
| SPEI_6 | 0.926 | 0.808 | 0.686 |

**Conclusion** : SPEI_3 confirmé comme meilleure cible (même résultat que NASA POWER lag1=0.734)

---

## 3. Phase 2 — Distribution shift

| Split | ERA5_1950 drought% | ERA5_CHIRPS_1981 drought% | NASA POWER drought% |
|---|---|---|---|
| Train | 16.1% | 14.8% | 11.8% |
| Val | 48.3% | 51.7% | 18.3% |
| **Test** | **68.3%** | **73.3%** | **35.0%** |

**Conclusion** : Distribution shift encore plus sévère qu'avec NASA POWER. La période 2021-2025 est extrêmement sèche dans le Haouz.

---

## 4. Phase 3 — Comparaison horizons H2 vs H3 (TEST)

| Dataset | Horizon | Modèle | MAE | R2 | F1 |
|---|---|---|---|---|---|
| ERA5_1950 | H2 (1 mois) | Ridge | 0.595 | 0.018 | 0.667 |
| ERA5_1950 | H3 (2 mois) | Ridge | 0.689 | -0.387 | 0.545 |
| ERA5_CHIRPS_1981 | H2 (1 mois) | Ridge | 0.636 | -0.016 | 0.786 |
| ERA5_CHIRPS_1981 | H3 (2 mois) | Ridge | 0.779 | -0.621 | 0.600 |
| NASA POWER (réf) | H2 | Ridge | 0.730 | 0.104 | 0.167 |

**Conclusion** : H2 (1 mois) toujours meilleur que H3 (2 mois) — même conclusion que RESEARCH_LOG

---

## 5. Phase 4 — Expériences A/B/C (TEST)

| Dataset | Exp | MAE | R2 | F1 | Recall |
|---|---|---|---|---|---|
| ERA5_1950 | A Static | 0.617 | -0.045 | 0.597 | 0.488 |
| ERA5_1950 | B Walk-forward | 0.595 | 0.018 | 0.667 | 0.585 |
| ERA5_1950 | **C WF+climate** | **0.567** | **0.079** | **0.711** | **0.659** |
| ERA5_CHIRPS_1981 | A Static | 0.791 | -0.541 | 0.657 | 0.523 |
| ERA5_CHIRPS_1981 | B Walk-forward | 0.636 | -0.016 | 0.786 | 0.750 |
| ERA5_CHIRPS_1981 | **C WF+climate** | **0.584** | **0.122** | **0.822** | **0.841** |
| NASA POWER (réf) | C WF+climate | 0.623 | 0.378 | 0.444 | 0.286 |

**Conclusion** : Walk-forward + features climatiques améliore sur les deux datasets. ERA5_CHIRPS_1981 donne le meilleur F1 (0.822 vs 0.444 NASA POWER).

---

## 6. Phase 5 — Configurations C1-C6 (TEST)

| Dataset | Config | MAE | R2 | F1 | Recall |
|---|---|---|---|---|---|
| ERA5_1950 | C6 Persistence | 0.741 | -0.537 | 0.741 | 0.732 |
| ERA5_1950 | C1 Ridge base | 0.595 | 0.018 | 0.667 | 0.585 |
| ERA5_1950 | **C2 Ridge+clim** | **0.567** | **0.079** | **0.711** | **0.659** |
| ERA5_CHIRPS_1981 | C6 Persistence | 0.734 | -0.390 | 0.805 | 0.795 |
| ERA5_CHIRPS_1981 | C1 Ridge base | 0.636 | -0.016 | 0.786 | 0.750 |
| ERA5_CHIRPS_1981 | **C2 Ridge+clim** | **0.584** | **0.122** | **0.822** | **0.841** |
| NASA POWER (réf) | C2 Ridge+clim | 0.717 | 0.126 | 0.320 | 0.190 |

---

## 7. Phase 6 — Ablation température (TEST, meilleur modèle)

| Dataset | Config | MAE | R2 | F1 |
|---|---|---|---|---|
| ERA5_1950 | A P seul | 0.595 | 0.018 | 0.667 |
| ERA5_1950 | B P+PET | 0.595 | 0.018 | 0.667 |
| ERA5_1950 | D P+PET+T2M_MAX | 0.599 | -0.004 | 0.648 |
| ERA5_1950 | **G F+anomalies** | **0.578** | **0.058** | **0.720** |
| ERA5_CHIRPS_1981 | B P+PET | 0.636 | -0.016 | 0.786 |
| ERA5_CHIRPS_1981 | D P+PET+T2M_MAX | 0.635 | -0.044 | 0.795 |
| ERA5_CHIRPS_1981 | **G F+anomalies** | **0.585** | **0.092** | **0.814** |
| NASA POWER (réf) | D P+PET+T2M_MAX | 0.726 | 0.122 | 0.174 |

**Conclusion** : Contrairement à NASA POWER où T2M_MAX aidait seul, ici les anomalies complètes (G) sont nécessaires.

---

## 8. Phase 7 — Variables ERA5 extra (nouveau vs RESEARCH_LOG)

| Dataset | Config | MAE | R2 | F1 |
|---|---|---|---|---|
| ERA5_1950 | Base 57f | 0.595 | 0.018 | 0.667 |
| ERA5_1950 | + SWVL | 0.599 | -0.041 | 0.685 |
| ERA5_1950 | **+ Wind** | **0.573** | **0.100** | **0.703** |
| ERA5_1950 | + All ERA5 | 0.577 | 0.026 | 0.730 |
| ERA5_1950 | + All ERA5+clim | 0.568 | 0.054 | 0.730 |
| ERA5_CHIRPS_1981 | Base 57f | 0.636 | -0.016 | 0.786 |
| ERA5_CHIRPS_1981 | + SWVL | 0.628 | 0.008 | 0.791 |
| ERA5_CHIRPS_1981 | + Wind | 0.619 | 0.024 | 0.833 |
| ERA5_CHIRPS_1981 | + All ERA5 | 0.604 | 0.056 | 0.828 |
| ERA5_CHIRPS_1981 | **+ All ERA5+clim** | **0.560** | **0.188** | **0.822** |

**Conclusion** : Le vent (U10, V10) est la variable ERA5 la plus utile. All ERA5+clim donne le meilleur R2 (0.188).

---

## 9. Tableau de référence final (TEST 2021-2025)

| Dataset | Config | MAE | R2 | F1 | Recall | Bias_D |
|---|---|---|---|---|---|---|
| NASA POWER | Persistence | 0.605 | 0.262 | 0.619 | 0.619 | 0.295 |
| NASA POWER | C2 Ridge+clim WF | 0.717 | 0.126 | 0.320 | 0.190 | 0.835 |
| ERA5_1950 | C2 Ridge+clim | 0.567 | 0.079 | 0.711 | 0.659 | — |
| ERA5_1950 | All ERA5+clim | 0.568 | 0.054 | 0.730 | — | — |
| ERA5_1950 | Wind+base | 0.573 | 0.100 | 0.703 | — | — |
| ERA5_CHIRPS_1981 | C2 Ridge+clim | 0.584 | 0.122 | 0.822 | 0.841 | — |
| **ERA5_CHIRPS_1981** | **All ERA5+clim** | **0.560** | **0.188** | **0.822** | — | — |

---

## 10. Conclusions

### Ce qui confirme RESEARCH_LOG
- SPEI_3 est la meilleure cible (autocorr lag1 > 0.80)
- H2 (1 mois) meilleur que H3 (2 mois)
- Walk-forward + features climatiques = amélioration significative
- Distribution shift 2021-2025 = cause principale de dégradation

### Ce que ERA5 apporte de nouveau
- **Vent (U10, V10)** : variable ERA5 la plus utile (+R2, +F1)
- **CHIRPS** : améliore fortement la détection (F1 0.822 vs 0.444 NASA POWER)
- **ERA5_1950** : meilleur MAE (0.567) grâce à plus de données d'entraînement
- **ERA5_CHIRPS_1981 + All ERA5 + clim** : meilleur R2 (0.188) et F1 (0.822)

### Objectif R2 ≥ 0.5
R2 actuel max = 0.188 — encore loin de 0.5. Pistes :
- Bias correction post-prédiction
- Features rolling anomalies (3-6 mois)
- Lags étendus (lag9 ajouté)
- GBM / XGBoost avec hyperparamètres optimisés

---

## 11. Prochaines étapes
1. Optimisation R2 avec bias correction et lags étendus
2. Tester SPEI_6 comme cible (autocorr=0.93 → signal plus fort)
3. Ajouter NAO comme feature externe
4. Tester SARIMA comme baseline temporelle
