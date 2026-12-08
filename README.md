# P4 — FIFA 22 Player Segmentation

Étude CRISP-DM complète de segmentation non supervisée (`BO1 / DSO 1` — objectif unique) sur les joueurs du mode *Career Mode* de FIFA 22 pour la conception de packs commerciaux EA Sports.

[Notebook](../../TP-Segmentation-Etudiants_v2.ipynb) · [Présentation](../../presentations/presentation_fifa22_segmentation.pptx) · [Cahier des charges](TP_Segmentation_v2.pdf) · [Rapport final](../../reports/final/RAPPORT_FIFA22.md) · [Audit](../../reports/audit/FIFA22_AUDIT_REPORT.md) · [Modèle](../../models/fifa22_segmentation.joblib) · [Installation verrouillée](../../README.md)

## Contexte et données

- **Domaine :** Jeux vidéo / EA Sports Career Mode.
- **Source :** `data/players_22_modified.csv` vérifié par SHA-256 avant lecture via `src.ds_lab.io.read_source_csv` ([registre des sources](data_sources.json)).
- **Volume :** `19 165` joueurs × `11` colonnes (`5` variables quantitatives : `overall`, `potential`, `wage_eur`, `value_eur`, `age`), `0` valeur manquante ; forte asymétrie sur `wage_eur` (`6,47`) et `value_eur` (`8,19`).

## Méthode CRISP-DM et résultats clés

- **Préparation :** Normalisation `MinMaxScaler` dans `[0, 1]` ; projection ACP 2D (`94,3 %` de variance expliquée).
- **Choix de $k$ :** $k = 3$ retenu (coude d’inertie `637,822`, Silhouette `0,363`, Davies-Bouldin `0,971`, Calinski-Harabasz `12 068,5`).
- **Cycle 1 — DSO 1 (Clustering) :** `K-means (k=3)` devant `CAH Ward` (Silh. `0,340`, DB `0,968`, CH `9 873`, `ARI = 0,537`) et `DBSCAN` (`4` clusters + `3,0 %` d’outliers / stars). `K-means from scratch` converge en `23` itérations (`ARI = 0,9864`). Produit 3 packs équilibrés : Jeunes Espoirs (`40,3 %`), Cadres & Stars (`25,2 %`), Joueurs Expérimentés (`34,5 %`).

## Traçabilité et gouvernance

- **Artefact vérifié :** `models/fifa22_segmentation.joblib` (`MinMaxScaler + KMeans(3)` + table de correspondance des profils ordonnés par âge moyen), exporté et vérifié par empreinte SHA-256.
- **Limites d’usage :** Segmentation exploratoire ; vérifier la stabilité inter-éditions, tester une transformation `log1p` sur salaires/valeurs et confirmer les droits de redistribution du fichier modifié avant diffusion ([gouvernance](AUDIT_REPORT.md)).
