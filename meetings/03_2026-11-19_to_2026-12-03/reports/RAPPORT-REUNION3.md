# SIA · Réunion 3 · résultats mesurés (20 novembre 2026)

Cohortes communes : test 100 k (112 fraudes, id_sha `6f4c13c9765df4b3`) et test complet 2 442 795 (2 724 fraudes, id_sha `aaa9fb34a6a63301`, contient les 100 k). Ces deux tests ont déjà servi à l'exploration : aucun chiffre ci-dessous ne prouve la généralisation. IBM ne contient aucune période encore intacte ; la seule réserve indépendante disponible est un autre jeu (tchèque, sans fraude).
Deux protocoles : **arbres** = 1 M d'entraînement, validation 500 k (100 k d'origine + 400 k tirés de la même période, 415 fraudes) ; **pilote** = têtes fixes entraînées sur 35 k, validation 25 k (22 fraudes), test 100 k. Bruit mesuré : une réextraction fp16 MPS identique déplace l'AP pilote de +0,004 (XGB) à +0,010 (Cat). Les IC95 bootstrap sur 100 k ont environ ±0,08 de large. Seed 42 partout (graine 43 pour `gru_s1`).
« XGB / Cat » = tête XGBoost RAW_PARAMS / tête CatBoost (profondeur 5, taux 0,05, 100 itérations) du pilote. top100 = fraudes dans les 100 premières alertes (test 100 k) ; top2442 = dans les 2 442 premières (test 2,44 M).

## 1. Pistes du CV
- **Objectif demandé** : comparer préentraînement par jeton suivant et par masquage, puis plusieurs têtes et adaptations, et mesurer le transfert vers quatre tâches.
- **Réponse** (référence : petit décodeur causal, 6,2 M de paramètres, 1 200 pas) :
  - masquage d'événements : améliore ;
  - masquage de champs : non concluant ;
  - LoRA et ajustement complet : améliorent ;
  - SVM : non concluant ;
  - catégorisation et recommandation : améliorent les références ;
  - segmentation : dégrade face à RFM.
- **Scores fraude** (pilote, test 100 k ; test 2,44 M non mesuré, car l'extraction des décodeurs plats prend environ 2 h 30 par modèle) :

| Variante | AP 100 k XGB / Cat | Δ vs causal | top100 XGB / Cat |
|---|---|---|---|
| causal (jeton suivant) | 0,0731 / 0,1614 | — | 9 / 29 |
| masquage de champs 15 % | 0,2490 / 0,1092 | +0,176 / −0,052 | 36 / 8 |
| masquage d'événements 10 % | 0,2873 / 0,1894 | +0,214 / +0,028 | 39 / 22 |

- **Scores adaptation** (même checkpoint, embedding seul, AP 100 k / top100) :

| Méthode | causal | masqué PRAGMA |
|---|---|---|
| tête logistique gelée | 0,0269 / 9 | 0,0505 / 9 |
| SVM linéaire | 0,0315 / 8 | 0,1140 / 13 |
| SVM RBF (Nyström) | 0,0063 / 0 | 0,1392 / 23 |
| LoRA r8 (Q/K/V/O + MLP, 150 k params) | 0,1441 / 22 | 0,2131 / 30 |
| ajustement complet (6,2 M params) | 0,2517 / 38 | non mesuré (coupé pour l'échéance) |

- **Autres tâches**, à partir des mêmes embeddings gelés (tête apprise sur 35 k, évaluation sur 100 k) :
  - **Catégorisation** (cible : MCC, 109 classes ; métriques : exactitude et macro-F1) :
    - l'identifiant marchand suffit : 99 689 marchands sur 100 343 n'ont qu'un MCC, et la table marchand → MCC apprise avant 2017-05 atteint 99,96 % d'exactitude avec 99,5 % de couverture ;
    - sans MCC mais avec le marchand, le modèle masqué PRAGMA atteint 0,718 / 0,300, contre l'habitude client 0,224 / 0,036 et la classe majoritaire 0,120 / 0,002 ;
    - sans MCC ni marchand : 0,308 / 0,073 ;
    - NVIDIA (MCC remplacé par un jeton inconnu) : 0,224 / 0,027 ;
    - petit causal : 0,254 / 0,057.
  - **Recommandation** (cible : MCC du prochain achat à partir de l'historique seul) :

| Méthode | HR@1 | HR@10 | NDCG@10 |
|---|---|---|---|
| popularité | 0,120 | 0,684 | 0,364 |
| habitude client | 0,224 | 0,735 | 0,452 |
| historique NVIDIA | 0,205 | 0,728 | 0,439 |
| masqué PRAGMA | 0,247 | 0,753 | 0,475 |
| masqué PRAGMA + habitude | 0,250 | 0,767 | 0,485 |

  - **Segmentation** (k-means 8 ; deux moitiés du test, coupe au 2019-06-27 ; 1 523 clients) :

| Représentation | ARI A→B (stabilité) | η² dépense suivante |
|---|---|---|
| RFM | 0,585 | 0,589 |
| NVIDIA | 0,186 | 0,030 |
| causal | 0,427 | 0,063 |
| masqué champs | 0,673 | 0,034 |
| masqué PRAGMA | 0,609 | 0,054 |

  - **Ce qu'il manque pour la segmentation** : un label client. Le fichier `sd254_users.csv` (âge, revenu, FICO) de la version Kaggle ealtman2019 le fournirait.
- **Interprétation** : le masquage d'événements est le seul objectif meilleur que le causal avec les deux têtes. L'adaptation supervisée large récupère presque tout le signal : l'ajustement complet sans champs atteint le niveau du pilote NVIDIA avec champs. Pour la segmentation, les embeddings donnent des segments stables mais peu liés à la dépense.
- **Reproduction** :
  - préentraînement : `scripts/r3_fm.py pretrain <variante> --steps 1200 --batch 64`, puis `extract <variante> --cohort pilot` ;
  - évaluation fraude : `scripts/r3_seq_eval.py --only fm_<variante>` ;
  - adaptation : `scripts/r3_adapt.py <variante>` ;
  - tâches de transfert : `scripts/r3_tasks.py` ;
  - résultats : `results/r3/{fm,sequences,adapt,tasks}/`.

## 2. Nouvelles données et méthodes publiées
- **Objectif demandé** : trouver des jeux bancaires avec sources primaires, qualifier le jeu tchèque et reproduire les méthodes publiées sur IBM puis sur un jeu externe.
- **Réponse** :
  - **Jeu tchèque** : qualifié pour le risque de crédit.
  - **CoLES** :
    - IBM : dégrade face au pilote NVIDIA (référence : NVIDIA L=16, même extraction, 0,2610 / 0,2832) ;
    - crédit tchèque : résultat similaire aux agrégats faits main.
  - **TabBERT/PRAGMA hiérarchique** :
    - IBM : non concluant ;
    - crédit tchèque : dégrade.
  - **Recette NVIDIA** : la reproduction locale existante reste 0,1223 / 0,1547.
  - **Jeu réel avec identifiants stables et fraudes confirmées** : aucun n'est accessible publiquement sans compte.
- **Jeux de données** (synthèse de recherche ; les mentions « non vérifié » viennent de mémoire et sont à confirmer) :

| Jeu | Nature | Licence | Accès | Dates | Identifiants | Labels | Tâches possibles |
|---|---|---|---|---|---|---|---|
| IBM TabFormer | synthétique | code Apache-2.0, données non précisée | téléchargement direct | 1991–2020 | client, carte, marchand | fraude | fraude, MCC, recommandation |
| Berka PKDD'99 | réel anonymisé | non précisée (usage recherche) | zip, copie archive.org de la page d'origine | 1993-01 → 1998-12 | compte, client, carte | statut de prêt | crédit |
| IEEE-CIS (Vesta) | réel masqué | règles de compétition | Kaggle | non vérifié | pas d'ID client stable | fraude confirmée | fraude |
| ULB 2013 | réel, composantes ACP | — | Kaggle | 2 jours | aucun | fraude | fraude |
| Sparkov | simulé | — | Kaggle | non vérifié | carte, marchand | fraude | fraude |
| PaySim, BankSim | simulés | — | Kaggle | — | — | fraude | fraude |
| Sber MBD (2024) | réel | non confirmée | — | — | 1,5 M clients | pas de fraude | multi-tâches (~950 M transactions) |
| Alfa `alfa_ct` | — | CC-BY-4.0 | Hugging Face | — | — | — | crédit |
| ptls Age / Gender / Rosbank | — | — | — | — | — | — | âge, genre, attrition |
| PersonaLedger | synthétique | — | code non trouvé | — | 23 k utilisateurs | — | ~30 M transactions |

- **Fiche Berka** :
  - 1 056 320 transactions, 4 500 comptes, 682 prêts (A 203, B 31, C 403, D 45 ; défaut = B ou D, 76) ;
  - prêts octroyés du 1993-07-05 au 1998-12-08 ;
  - pas de marchand ni de fraude ;
  - fichier `data_berka.zip`, 18 Mo, sha256 `affa4477…`.
- **Protocole Berka** :
  - variables : uniquement les transactions strictement antérieures à la date du prêt ;
  - préentraînement : 919 458 événements, comptes sans prêt plus l'avant-prêt des autres ;
  - découpe chronologique inutilisable : 3 défauts seulement dans les 20 % de prêts les plus récents (les prêts récents n'ont pas eu le temps de faire défaut) ;
  - évaluation retenue : validation croisée stratifiée répétée 5×5.
- **Scores IBM** (pilote, test 100 k ; 2,44 M seulement pour l'encodeur GRU, rapide) :

| Méthode | AP 100 k XGB / Cat | Δ vs 0,2610 / 0,2832 | AP 2,44 M XGB / Cat | top100 | top2442 |
|---|---|---|---|---|---|
| CoLES (GRU contrastif) | 0,1341 / 0,1766 | −0,127 / −0,107 | 0,1536 / 0,1909 | 23 / 27 | 615 / 688 |
| hiérarchique type TabBERT/PRAGMA | 0,1749 / 0,0027 | −0,086 / −0,281 | non mesuré | 21 / 1 | non mesuré |

- **Scores Berka** (AP en validation croisée, moyenne ± écart-type ; taux de base 0,111) :

| Méthode | AP | ROC AUC |
|---|---|---|
| agrégats faits main | 0,654 ± 0,102 | 0,870 |
| embedding causal seul | 0,592 | — |
| agrégats + causal | 0,652 | — |
| embedding hiérarchique seul | 0,500 | — |
| agrégats + hiérarchique | 0,622 | — |
| embedding CoLES seul | 0,579 | — |
| agrégats + CoLES | 0,663 ± 0,102 | 0,887 |

- **Interprétation** : sur un jeu réel de petite taille, aucun embedding ne dépasse les agrégats au-delà du bruit. Le F1 de 0,86 publié par TabBERT est un F1 par fenêtre de 10 transactions avec suréchantillonnage, donc non comparable à notre AP par transaction.
- **Reproduction** :
  - crédit tchèque : `scripts/r3_berka.py`, résultats dans `results/r3/berka/credit_risk.json` ;
  - CoLES : `scripts/r3_fm.py pretrain coles`.

## 3. CatBoost et le ≈0,35 du superviseur SIA
- **Objectif demandé** : rejouer CatBoost face à XGBoost à lignes et budget égaux, puis expliquer le 0,35.
- **Ce qui manque du protocole du superviseur SIA** : aucun fichier n'a été trouvé (Downloads, Documents, Desktop, Coding, liste iCloud, cache Teams). Il faut obtenir son notebook, la liste de ses variables, son découpage (aléatoire ou chronologique), la prévalence de son test, sa préparation des catégories, ses réglages, sa métrique et ses identifiants de test.
- **Réponse** (référence : XGBoost champs encodés + embedding, 0,2433 / 0,2451) :
  - CatBoost natif sur les 12 champs encodés : améliore sur 2,44 M, dégrade sur 100 k ;
  - CatBoost natif sur identifiants bruts : dégrade ;
  - l'embedding courant : résultat similaire ou dégrade ;
  - les taux historiques : dégradent ;
  - la nouveauté (premier achat chez ce commerçant) : améliore ;
  - le 0,35 : non reproduit sur le protocole chronologique ; plausible avec un découpage aléatoire ou un test enrichi.
- **Scores** (8 configurations par modèle, de 3 à 300 arbres, choix sur la validation de 500 k) :

| Variante | AP 100 k | AP 2,44 M | Δ 100 k / Δ 2,44 M | top100 / top2442 |
|---|---|---|---|---|
| XGB champs bruts (entiers) | 0,1081 | 0,1238 | −0,135 / −0,121 | 21 / 617 |
| Cat champs bruts natifs | 0,0110 | 0,0444 | −0,232 / −0,201 | 1 / 135 |
| XGB bruts natifs / Cat bruts en entiers | 0,0178 / 0,0222 | 0,0561 / 0,0529 | — | 4 / 173 · 8 / 273 |
| XGB bruts sans ID client ni marchand | 0,0978 | 0,1096 | −0,146 / −0,136 | 15 / 479 |
| XGB 12 champs encodés | 0,1528 | 0,1247 | −0,091 / −0,120 | 17 / 429 |
| **Cat 12 champs encodés natifs** | 0,2112 | **0,3053** | −0,032 / **+0,060** | 34 / 936 |
| Cat 12 champs encodés en entiers | 0,1308 | 0,1007 | −0,113 / −0,144 | 18 / 354 |
| XGB encodés + embedding | 0,1200 | 0,1334 | −0,123 / −0,112 | 21 / 550 |
| Cat encodés natifs + embedding | 0,1903 | 0,2826 | −0,053 / +0,038 | 33 / 933 |
| XGB encodés + embedding + tout l'historique | 0,1019 | 0,1315 | −0,141 / −0,114 | 13 / 477 |
| Cat idem | 0,1306 | 0,1953 | −0,113 / −0,050 | 26 / 669 |
| XGB idem sans les taux | 0,2830 | 0,2291 | +0,040 / −0,016 | 34 / 733 |
| XGB idem sans la nouveauté | 0,0702 | 0,0916 | −0,173 / −0,154 | 10 / 389 |
| Moyenne de rangs XGB sans taux + Cat encodés natifs (choisie en validation) | 0,2519 | 0,3028 | +0,009 / +0,058 | 34 / **992** |
| XGB réglages NVIDIA sans arrêt précoce | 0,0635 | 0,1043 | −0,180 / −0,141 | 6 / 224 |
| Cat réglages par défaut (1 000 itérations) | 0,0300 | 0,0844 | −0,213 / −0,161 | 6 / 283 |

- **Hypothèses sur le 0,35** :
  - découpage aléatoire (2 M de lignes) : Cat 0,842 contre XGB 0,557 ;
  - test enrichi à 2,5 % de fraudes : AP de 0,14 à 0,75 (Cat encodés natifs 0,665) ;
  - F1 maximal chronologique : 0,02 à 0,34 ;
  - colonne `Errors?` : n'aide pas.
- **Lignes des tests** : celles du test publié par NVIDIA (0,1755) ne sont pas identifiables, aucun identifiant n'est publié. Le test local reconstruit correspond aux id_sha ci-dessus. Les références vérifiées sont 0,1223 / 0,1547, 0,2433 / 0,2451 et le pilote 0,25706 / 0,27314 (rejoué à l'identique).
- **Interprétation** :
  - Le traitement des catégories décide. Avec des identifiants à haute cardinalité, les statistiques natives de CatBoost (et trop d'arbres pour XGBoost) mémorisent les clients et commerçants fraudés de la période d'entraînement. Une fois les champs grossis (marchand haché, code postal à 3 chiffres), CatBoost natif devient le meilleur modèle unique sur 2,44 M.
  - Les bons modèles ont une faible capacité : 100 arbres environ, contre une chute nette à 1 000.
  - Les taux historiques nuisent, car ils sont figés à la date de coupure.
  - L'avantage de CatBoost vu par le superviseur SIA et son 0,35 sont cohérents avec un découpage aléatoire ou un test enrichi.
- **Reproduction** :
  - `scripts/r3_trees.py {A,B,D,E,F,G,H} --budget 8` ;
  - `scripts/r3_catboost_hypotheses.py` ;
  - résultats : `results/r3/trees/*.json|npz`, `catboost_hypotheses*.json`, `trees_rank_blend.json` ;
  - protocoles écartés gardés dans `trees_discarded_*`.

## 4. Quel historique aide
- **Objectif demandé** : comparer achat seul, carte, client et commerçant, les longueurs 0 à 32, les fenêtres temporelles, et une séquence unique contre deux embeddings séparés.
- **Réponse** (référence : pilote NVIDIA L=16, 0,25706) :
  - le contexte commerçant améliore ;
  - les contextes carte et client seuls dégradent ;
  - avec le GRU, L=8 améliore face à L=16 sur la tête XGBoost (similaire avec la tête CatBoost) ;
  - les fenêtres de 24 h, 7 j et 30 j : résultat similaire ou dégradent ;
  - les deux embeddings séparés : dégradent face à la séquence unique ;
  - le cosinus seul : dégrade ;
  - l'historique explicite seul : non concluant.
- **Scores avec le décodeur NVIDIA** (100 k seulement ; 2,44 M non mesuré, environ 7 h d'extraction sur M1) :

| Variante | AP XGB / Cat | top100 |
|---|---|---|
| champs seuls | 0,1703 / 0,0738 | 23 / 19 |
| achat courant seul | 0,1454 / 0,0896 | 15 / 17 |
| carte 16 | 0,0965 / 0,1307 | 19 / 16 |
| client 16 | 0,1335 / 0,1687 | 14 / 22 |
| commerçant 16 | 0,1224 / 0,2666 | 4 / 35 |
| client + commerçant, L=4 | 0,2929 / 0,1921 | 33 / 24 |
| client + commerçant, L=8 | 0,3123 / 0,2318 | 38 / 33 |
| client + commerçant, L=16 | 0,2610 / 0,2832 | 34 / 40 |
| carte + commerçant 16 | 0,2501 / 0,2947 | 37 / 40 |
| carte + client + commerçant | 0,1366 / 0,2798 | 9 / 39 |
| deux embeddings, concaténation | 0,1299 / 0,2619 | 12 / 31 |
| deux embeddings, cosinus | 0,1155 / 0,0845 | 7 / 13 |
| deux embeddings, différence | 0,1472 / 0,1266 | 19 / 15 |
| historique explicite seul | 0,1585 / 0,1727 | 23 / 29 |
| L=16 + historique explicite | 0,2660 / 0,2760 | 35 / 41 |

- **Scores avec le GRU** (mesuré sur les deux tests ; AP 100 k XGB / Cat ; AP 2,44 M XGB / Cat ; top100 XGB ; top2442 XGB) :

| Variante | AP 100 k | AP 2,44 M | top100 | top2442 |
|---|---|---|---|---|
| L=0 | 0,0500 / 0,0017 | 0,0453 / 0,0015 | 1 | 127 |
| L=4 | 0,2690 / 0,2114 | 0,4136 / 0,3146 | 32 | 1 125 |
| **L=8** | 0,3249 / 0,2781 | **0,4597** / 0,3899 | 40 | **1 215** |
| L=16 | 0,2632 / 0,3438 | 0,3636 / 0,4178 | 35 | 1 132 |
| L=32 | 0,2712 / 0,3433 | 0,3441 / 0,4208 | 36 | 1 088 |
| carte 16 seule | 0,1450 / 0,1663 | 0,1143 / 0,1094 | 12 | 349 |
| client 16 seul | 0,1387 / 0,1448 | 0,1113 / 0,1129 | 23 | 448 |
| commerçant 16 seul | 0,2812 / 0,2990 | 0,3838 / 0,3599 | 36 | 1 145 |
| carte + commerçant 16 | 0,2657 / 0,3104 | 0,3663 / 0,4042 | 35 | 1 138 |
| 24 h (≤ 32 achats) | 0,2826 / 0,2539 | 0,3174 / 0,3146 | 33 | 1 050 |
| 7 j (≤ 32 achats) | 0,2426 / 0,2749 | 0,3410 / 0,3618 | 35 | 1 118 |
| 30 j (≤ 32 achats) | 0,2322 / 0,2316 | 0,3497 / 0,3267 | 38 | 1 199 |
| deux embeddings, concaténation | 0,2707 / 0,2449 | 0,3702 / 0,3200 | 35 | 1 132 |
| deux embeddings, cosinus | 0,1971 / 0,1640 | 0,2383 / 0,1989 | 25 | 765 |
| deux embeddings, différence | 0,2449 / 0,2514 | 0,3285 / 0,3256 | 32 | 1 003 |
| L=16 + historique explicite | 0,2448 / 0,3334 | 0,3366 / 0,4126 | 34 | 1 136 |

- **Interprétation** :
  - L'essentiel du gain vient des achats antérieurs chez le même commerçant, tous clients confondus. L'achat seul ne suffit jamais.
  - Au-delà de 8 achats, le gain se stabilise ou baisse selon la tête.
  - La validation (22 fraudes) choisit L=8 pour la tête XGBoost, mais elle est trop petite pour départager L=8, 16 et 32 en toute rigueur.
- **Reproduction** :
  - historiques : `scripts/r3_history.py` (32 achats strictement antérieurs à la minute près, alignement vérifié sur le pilote) ;
  - extractions : `scripts/r3_extract.py --context … --length … [--window|--mode history]` (NVIDIA) et `scripts/r3_fm.py extract gru --length … --cohort full` (GRU) ;
  - évaluation : `scripts/r3_seq_eval.py [--full]` ;
  - résultats : `results/r3/sequences/`, avec les versions à deux têtes dans `sequences_v1_two_heads/`.

## 5. Principes PRAGMA de Revolut
- **Objectif demandé** : reproduire par étapes les principes publics de PRAGMA sur IBM et comparer chaque ajout au modèle causal.
- **Ressources disponibles** : l'article seul (arXiv 2604.08649, CC BY 4.0). Aucun code, poids ni données n'ont été trouvés. Dynamiq Pragmatiq est un simulateur tiers indépendant, et il n'est pas utilisé ici.
- **Réponse** (référence : causal à budget, corpus, architecture et têtes fixes) :
  - jetons typés : non concluant ;
  - masquage 15 % jetons / 10 % événements / 10 % clés (taux de l'article) : améliore ;
  - temps relatif 8·ln(1+Δt/8) avec calendrier sinus/cosinus : dégrade face au masquage seul ;
  - agrégation hiérarchique [EVT]/[USR] : non concluant.
- **Scores** (pilote, test 100 k ; 2,44 M non mesuré pour la même raison de coût que plus haut) :

| Étape | AP XGB / Cat | Δ vs causal | top100 |
|---|---|---|---|
| causal | 0,0731 / 0,1614 | — | 9 / 29 |
| + jetons typés (causal) | 0,1837 / 0,0602 | +0,111 / −0,101 | 26 / 4 |
| masquage PRAGMA + jetons typés | 0,1930 / 0,1949 | +0,120 / +0,034 | 24 / 25 |
| + temps relatif | 0,1027 / 0,1749 | +0,030 / +0,014 | 10 / 20 |
| + hiérarchie | 0,1749 / 0,0027 | +0,102 / −0,159 | 21 / 1 |

- **Interprétation** :
  - Seul le masquage combiné améliore avec les deux têtes.
  - Le temps relatif ajoute une information absente des jetons NVIDIA, sans gain à 1 200 pas.
  - La hiérarchie fait chuter la tête CatBoost, qui s'est arrêtée à 1 arbre : il s'agit probablement d'instabilité de la tête plutôt que d'un signal.
  - Écarts au papier : 6 M de paramètres au lieu de 10 M à 1 B, 1 200 pas, aucun état de profil, vocabulaire NVIDIA et non BPE, pas de lissage d'étiquettes.
- **Reproduction** : `scripts/r3_fm.py pretrain {typed,pragma_mask,pragma_time,pragma_hier}` ; résultats dans `results/r3/fm/` et `sequences/`.

## 6. Llama face à une autre architecture
- **Objectif demandé** : mesurer face au Llama NVIDIA une architecture de taille comparable adaptée aux séquences de transactions.
- **Réponse** : le GRU au niveau événement (famille CoLES / pytorch-lifestream, prédiction de l'événement suivant) améliore.
  - Référence 1 : Llama à la recette NVIDIA (RMSNorm, RoPE 5e5, GQA, SwiGLU) réduit à la même taille et au même budget.
  - Référence 2 : checkpoint NVIDIA 29 M.
- **Scores** :

| Modèle | Params | AP 100 k XGB / Cat | AP 2,44 M XGB / Cat | top100 | top2442 | Inférence (séq/s) |
|---|---|---|---|---|---|---|
| Llama réduit, causal | 6,15 M | 0,0731 / 0,1614 | non mesuré | 9 / 29 | — | 531 |
| Llama NVIDIA officiel | 28,95 M | 0,2610 / 0,2832 | non mesuré | 34 / 40 | — | 195 |
| **GRU graine 42** | 6,09 M | 0,2632 / 0,3438 | 0,3636 / **0,4178** | 35 / 41 | 1 132 / 1 101 | **10 524** |
| **GRU graine 43** | 6,09 M | **0,3854** / 0,2390 | **0,4415** / 0,3760 | 33 / 37 | 1 152 / 1 276 | 10 524 |

  Le préentraînement est identique pour les deux petits modèles : 1 200 pas × 64 fenêtres de 17 événements. Sa durée a été de 262 s pour le GRU contre 1 704 s pour le Llama réduit, mais sous des contentions différentes, donc non comparable.
- **Interprétation** :
  - À budget égal, un encodeur récurrent au niveau événement représente mieux l'état récent du client et du commerçant qu'un décodeur sur 223 jetons à plat.
  - Il est aussi 20 fois plus rapide en inférence, ce qui a rendu possible le test complet.
  - Le gain tient sur deux graines de préentraînement. En validation, il ne se distingue pas du checkpoint NVIDIA : 0,375–0,527 contre 0,420 en XGBoost.
- **Reproduction** :
  - `scripts/r3_fm.py pretrain gru|gru_s1` ;
  - `scripts/r3_fm.py extract gru --cohort full` ;
  - `scripts/r3_seq_eval.py --only fm_gru --full` ;
  - `scripts/r3_speed.py`.

## 7. Idées de Gemma 4 et de Liquid AI
- **Objectif demandé** : transplanter une idée attribuable de chaque source et la mesurer à budget comparable.
- **Gemma 4** (arXiv 2607.02770, §2 : « 4-to-1 local attention blocks for E2B », RoPE 10k local / 1M global) :
  - **Ce qui change** : 3 couches sur 4 ne voient qu'une fenêtre glissante de 26 jetons, soit 2 transactions, avec une RoPE de 1e4 ; la dernière couche reste globale avec une RoPE de 1e6.
  - **Statut** : architecture inspirée de la source, pas de checkpoint officiel (classe Gemma 4 indisponible dans transformers 4.57).
  - **Verdict** : améliore.
- **Liquid AI LFM2** (arXiv 2511.23404, §2.2) :
  - **Ce qui change** : l'attention des blocs 1 et 2 est remplacée par la convolution courte à porte k=3 (B·h, convolution en profondeur, C·z), comme les 10 blocs conv / 6 attention de LFM2-350M.
  - **Statut** : architecture inspirée de la source, pas de checkpoint officiel.
  - **Verdict** : améliore sur la tête XGBoost, résultat similaire sur la tête CatBoost.
- **Scores** (référence : causal 0,0731 / 0,1614 ; 2,44 M non mesuré, inférence plate trop lente) :

| Variante | Params | AP 100 k XGB / Cat | Δ vs causal | top100 | Inférence (séq/s) |
|---|---|---|---|---|---|
| Gemma local/global | 6,15 M | 0,3158 / 0,3097 | +0,243 / +0,148 | 38 / 36 | 533 |
| LFM2 conv | 6,29 M | 0,2395 / 0,1696 | +0,166 / +0,008 | 32 / 19 | 548 |

- **Interprétation** : limiter la plupart des couches au voisinage de 1 à 2 transactions aide le décodeur à plat à structurer chaque événement avant l'agrégation globale. C'est la même intuition que la hiérarchie et le GRU, pour un coût identique.
- **Reproduction** : `scripts/r3_fm.py pretrain gemma_local|lfm_conv` ; résultats dans `results/r3/fm/` et `sequences/`.

## Synthèse
- **Meilleur sur 2,44 M** : GRU L=8 client + commerçant avec les champs, tête XGBoost entraînée sur 35 k, choisi en validation. AP 0,4597, 1 215 fraudes dans le top 2 442. Les records précédents étaient 0,3168 / 893 (`fraud_ensemble.json`, autre protocole) et 0,2611 / 789 (protocole apparié).
- **Meilleur sur 100 k** : GRU graine 43, AP 0,3854. Cela reste dans l'intervalle de confiance du record d'ensemble 0,3761 (cv_all_8) : résultat similaire, pas de nouveau record.
- **Meilleur CatBoost comparable** (1 M, budget égal) : 12 champs encodés natifs, 0,2112 / 0,3053 (34 / 936).
- **Meilleur gain du modèle de fondation lui-même** : GRU préentraîné contre Llama réduit, de 0,0731 à 0,2632–0,3854 sur 100 k. L'ajustement complet sur embedding seul atteint 0,2517.
- **Reste ouvert** : aucune réserve indépendante dans IBM ; test 2,44 M des décodeurs plats ; protocole du superviseur SIA ; label client pour la segmentation ; jeu réel avec fraudes confirmées et identifiants stables.
