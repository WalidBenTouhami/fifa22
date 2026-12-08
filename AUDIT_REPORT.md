# Rapport d'Audit Approfondi — P4 : FIFA 22 Player Segmentation

**Date :** 2026-12-08 · **Sous-projet :** `P4` (`fifa22`)  
**Périmètre :** [`TP-Segmentation-Etudiants_v2.ipynb`](TP-Segmentation-Etudiants_v2.ipynb), [`data/players_22_modified.csv`](data/players_22_modified.csv), [`models/fifa22_segmentation.joblib`](models/fifa22_segmentation.joblib), [`docs/fifa22/README.md`](README.md), [`presentation_fifa22_segmentation.pptx`](presentation_fifa22_segmentation.pptx).

---

## 1. Synthèse exécutive

| Dimension | Note | État | Constat principal |
|---|---|---|---|
| **Qualité des données** | 14 / 15 | ✅ Sain | `19 165 × 11`, 0 valeur manquante sur les 5 variables (`overall`, `potential`, `wage_eur`, `value_eur`, `age`). Forte asymétrie `wage_eur` (`6,47`) et `value_eur` (`8,19`). |
| **Qualité du code** | 5 / 5 | ✅ Harmonisé | Suppression `warnings.filterwarnings("ignore")` global, remplacement `np.random.seed`/`RandomState` par `default_rng(SEED)`, docstrings ajoutées, rapport final BO/DSO harmonisé, 0 erreur. |
| **Pertinence métier** | 9 / 10 | ✅ Validé | 3 packs commerciaux EA Sports bien distincts (`40,3 %` Jeunes Espoirs, `25,2 %` Cadres & Stars, `34,5 %` Joueurs Expérimentés). |
| **Sécurité & Gouvernance** | 4,5 / 5 | ✅ Renforcé | Politique **Fail-Fast** (`read_source_csv`), export `MinMaxScaler + KMeans(3)` + `label_mapping` avec contrôle SHA-256 tracé dans `manifests/data_and_models_manifest.json`. |
| **Performance ML** | 9 / 10 | ✅ Mesuré | `K-means (k=3)` : Silh. `0,363`, DB `0,971`, CH `12 069`, `ARI scratch = 0,9864`, `ARI vs CAH = 0,537` ; DBSCAN isole `3,0 %` d’outliers (`567` joueurs). |
| **Conformité CRISP-DM** | 100 % | ✅ Conforme | 1 seul objectif (`BO1 / DSO 1`), 6 phases CRISP-DM explicites, 11/11 points du cahier des charges PDF couverts ; exécution séquentielle vérifiée par `scripts/release.py --verify`. |

## 2. Recommandations
- Tester une transformation `log1p` sur `wage_eur` et `value_eur` en perspective d’amélioration.
- Confirmer la filiation et les droits de redistribution du snapshot `players_22_modified.csv` avant toute diffusion publique.
