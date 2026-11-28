# Dossier PDF présenté au point du 19 novembre 2026 (texte extrait)

Texte brut extrait (`pdftotext -layout`) des 9 PDF générés le 18–19 novembre 2026 pour la réunion 3 (originaux `output/pdf/*.pdf` de l'ancien dossier de travail, non versionnés : les PDF ne sont jamais commités). Les tableaux et chiffres sont conservés tels quels ; la mise en page ne l'est pas.

## 01_SIA_Compte_rendu

```text
COMPTE RENDU

Fraude carte sur TabFormer
Réunion du 28 octobre · Point de suivi du jeudi 19 novembre

  Vocabulaire
  Baseline (méthode de ré
érence). AP (précision moyenne, qualité du classement des
  
raudes à di

érents seuils). Un score plus haut est meilleur.

Ce que l’équipe a décidé
Commencer par IBM TabFormer et rejouer NVIDIA à taille comparable. Chercher
d’abord des gains en 
raude carte. Garder PRAGMA et PRAGMATIQ pour les
historiques bancaires plus riches, puis envisager la segmentation et la lutte contre le
blanchiment.

Actions et résultats
Rejouer NVIDIA. Le modèle o

iciel de 28,95 M de paramètres a servi à calculer les
vecteurs. AP locale de 0,0627 en brut et 0,1223 en combiné.
Égaliser les entrées. XGBoost obtient 0,2256 avec les 12 champs déjà préparés pour
NVIDIA, puis 0,2433 en ajoutant les vecteurs.
Tester le temps et le détecteur. L’ajout du temps seul donne 0,0409 d’AP. La variante
sélectionnée en validation obtient 0,0819 au test.
Tester le masquage et une architecture récente. Comparaison causale/masquée sur
IBM à taille et budget égaux. TabICLv2 et XGBoost ont reçu les mêmes 4 096 lignes
annotées.
Exécuter PRAGMATIQ. Entraînement masqué sur données arti
icielles. Évaluation du
dé
aut de crédit sur des clients réservés avant tout apprentissage.
Sources · Notes brutes du 28 octobre · Notes brutes du 16 octobre · Compte rendu du 16 octobre

SIA / Dossier du 18 novembre 2026                                                      Compte rendu / 1
COMPTE RENDU

Quoi dire jeudi
Résultats locaux · Fraude synthétique · 100 000 transactions de test

Précision moyenne au test (AP)

Brut du notebook                                                        0,0627 · 11 alertes justes

Brut + vecteurs                                                         0,1223 · 16 alertes justes

Mêmes champs que NVIDIA                                                 0,2256 · 31 alertes justes

Mêmes champs + vecteurs                                                 0,2433 · 28 alertes justes

                                0,00        0,07          0,14   0,21   0,28

Le test contient 112 
raudes. Le nombre d’alertes justes porte sur les 100 achats les
plus suspects. Donner les mêmes champs préparés à XGBoost change davantage l’AP
que lui ajouter les vecteurs.
Sur les 2,34 millions d’autres achats de la période, le vecteur augmente l’AP de 0,2121
à 0,2455. Au budget de 2 342 alertes, on repère 703 
raudes avec les champs seuls,
contre 689 avec le vecteur.

Deux décisions à prendre avec SIA
Fixer les entrées et le budget d’alertes. Obtenir les dates et identi
iants du test SIA,
la recette CatBoost et les versions. Comparer d’abord les deux modèles sur les mêmes
champs, avec un budget d’alertes décidé ensemble.
Réserver du calcul si nécessaire. La reproduction locale couvre le protocole et le
modèle publié. SIA ou CentraleSupélec peuvent apporter une carte NVIDIA pour lancer
le conteneur et les notebooks NeMo d’origine.

  Les deux sens de TFM
  Transaction Foundation Model désigne un modèle préentraîné sur des transactions ou
  historiques 
inanciers, comme NVIDIA et PRAGMA. Tabular Foundation Model désigne
  un modèle généraliste de tables, comme TabFM ou TabICL, qui prédit une colonne cible
  avec des lignes annotées en exemple. Masquer des valeurs est un objecti
 d’entraînement
  possible, pas la dé
inition de la 
amille.

Sources · Blueprint NVIDIA · Résultats publiés · PRAGMA

SIA / Dossier du 18 novembre 2026                                              Compte rendu / 2
```

## 02_NVIDIA_TabFormer

```text
NVIDIA ET IBM

Rejouer le blueprint NVIDIA
Détection de 
raude sur IBM TabFormer · Test chronologique

  Vocabulaire
  Vecteur (résumé numérique d’un achat). PCA (compression de 512 à 64 nombres).
  XGBoost (ensemble d’arbres qui note le risque de 
raude). ROC-AUC (probabilité qu’une
  
raude soit mieux classée qu’un achat normal pris au hasard).

 Entrée de XGBoost                                  AP Mac   ROC-AUC Mac       AP NVIDIA

 13 variables brutes                                0,0627   0,9855            0,1238

 64 composantes du vecteur                          0,0124   0,9192            0,0123

 Brut + vecteur (77)                                0,1223   0,9912            0,1755

Test local de 100 000 achats (112 
raudes, soit 0,112 %). Un classement aléatoire a
pour repère environ 0,00112 d’AP. Les étiquettes servent à entraîner XGBoost, après
calcul des vecteurs avec les poids NVIDIA o

iciels.
Exécution. 28 954 112 paramètres, calcul Apple Metal en précision 16 bits, 6,3 min
pour 1,2 million de vecteurs. La PCA est ajustée sur l’entraînement et conserve 82,5 %
de la variance.

  Incertitude sur l’écart d’AP
  L’écart combiné moins brut a un intervalle à 95 % de 0,0344 à 0,1075. Les 400 répétitions
  rééchantillonnent des clients entiers. Le test compte 86 clients avec au moins une 
raude.

En gardant exactement les réglages du XGBoost brut, l’ajout des vecteurs monte l’AP
de 0,0627 à 0,0897.
Sur les 2 342 795 autres achats de la même période (2 612 
raudes), le protocole
NVIDIA passe de 0,0952 à 0,1565 d’AP. Les deux échantillons partagent la période et
peuvent partager des clients.
Les AP publiées sont les points de comparaison. Le port utilise Apple Metal, XGBoost
sur processeur et une PCA ajustée localement. Le score combiné local reste sous celui
du billet NVIDIA sur le test de ré
érence.
Sources · Billet NVIDIA · Notebooks 01 à 05 · Jeu IBM

SIA / Dossier du 18 novembre 2026                                             NVIDIA et IBM / 1
NVIDIA ET IBM

À quoi ressemble IBM
24 386 900 transactions synthétiques · 29 757 
raudes

Schéma du 
ichier CSV
 Groupe                   Champs présents dans le 
ichier

 Carte et date            User, Card, Year, Month, Day, Time

 Paiement                 Amount, Use Chip, Merchant Name (identi
iant), Merchant City, Merchant
                          State, Zip, MCC (activité du commerçant)

 Signalement              Errors?, Is Fraud? (cible Oui/Non)

 Client/carte    Date                 Montant          Ville                  MCC        Fraude

 0/0             1/9/02 06:21         $134.09          La Verne               5300       No

 0/0             1/9/02 06:42         $38.48           Monterey Park          5411       No

 0/0             2/9/02 06:22         $120.34          Monterey Park          5411       No

 0/0             2/9/02 17:45         $128.95          Monterey Park          5651       No

 0/0             15/11/15 12:55       $287.13          ONLINE                 3001       Yes

Quatre achats normaux et une 
raude du 
ichier IBM. Le champ Errors? est exclu. Le
décodeur encode déjà l’heure, le jour de la semaine et le mois. Le délai entre achats
est une option désactivée dans le blueprint rejoué.

La comparaison de bout en bout
L’entraînement couvre les dates avant le 14 mai 2017, la validation va jusqu’au 11
octobre 2018 et le test commence le 12 octobre. Le même échantillon d’entraînement
contient 1 million d’achats dont 24 924 
raudes. Validation et test utilisent chacun 100
000 achats échantillonnés en conservant leur 
réquence de 
raude.
Le décodeur Llama à 8 couches prédit le prochain symbole sur des historiques de
cartes. NVIDIA indique environ 3 000 étapes sur huit cartes A100. Le notebook 04
donne ensuite une transaction à la 
ois au modèle. Le notebook 05 aligne les vecteurs
et les lignes brutes.
Sources · IBM TabFormer · Code d’extraction NVIDIA

SIA / Dossier du 18 novembre 2026                                                 NVIDIA et IBM / 2
NVIDIA ET IBM

Ce qui change le score
Essais sur les mêmes 100 000 lignes de test IBM

Préentraînement causal. La démo locale de 30 étapes repart de poids aléatoires avec
l’architecture NVIDIA. Sur 32 séquences de validation, l’erreur de prédiction du
prochain symbole passe de 8,83 à 6,08. Les séquences 
ont 248 symboles sur le Mac
et jusqu’à 4 096 dans la recette d’origine.

 Essai                                               AP test       Sur 100 alertes

 12 champs communs à XGBoost et NVIDIA               0,2256        31

 Mêmes 12 champs + vecteurs                          0,2433        28

 Brut + 8 variables temporelles                      0,0409        9

 CatBoost sur les 13 entrées encodées                0,0144        0

 Tête sélectionnée sur l’AP de validation            0,0819        10

 Brut + petit modèle causal (seed 0)                 0,0249        1

 Brut + petit modèle masqué (seed 0)                 0,0605        3

 XGBoost sur 4 096 lignes                            0,0127        1

 TabICLv2 sur les mêmes 4 096 lignes                 0,0095        0

Les deux premières lignes donnent les mêmes champs aux modèles, avec les mêmes
réglages XGBoost.
L’intervalle à 95 % du gain d’AP va de -0,0273 à 0,0759 sur 100 000 lignes, et de
0,0172 à 0,0486 sur les 2,34 millions restantes de la même période.
Le temps ajouté décrit les cycles de la journée, de la semaine et de l’année, ainsi que
le délai depuis le dernier achat par carte et par client. Les délais utilisent des
événements strictement antérieurs.
Deux des douze champs sont choisis par ligne. Le modèle causal prédit leur valeur
depuis les champs précédents. Le modèle masqué comble les trous avec le reste de la
ligne. Les deux petits modèles ont la même taille et alimentent le même XGBoost.
Deuxième graine aléatoire. Le masquage obtient 0,1041 contre 0,0614 en causal.
L’écart entre graines invite à véri
ier l’e

et à plus grande échelle.
Sources · Recette du décodeur · TabICLv2

SIA / Dossier du 18 novembre 2026                                        NVIDIA et IBM / 3
NVIDIA ET IBM

Deux tests de robustesse
Fraude par trimestre et préentraînements de même taille

AP par trimestre sur les 2,34 millions d’achats
     0,4

     0,3

     0,2

     0,1

     0,0
       T4 2018              T1 2019            T2 2019              T3 2019                   T4 2019

             12 champs communs                    12 champs + vecteurs

Ajouter le vecteur améliore l’AP dans les cinq trimestres avec des 
raudes. Le premier
trimestre 2020 a 322 918 achats sans 
raude enregistrée et ne permet pas de calculer
l’AP.

Causal ou masqué à 29 millions de paramètres
Même initialisation et mêmes historiques de 128 clients. Chaque modèle utilise 3 000
étapes, par lots de 16 séquences de 248 symboles. Seuls l’objecti
 et la visibilité entre
symboles changent.

 Préentraînement                              AP des vecteurs            AP brut + vecteurs

 Causal local                                 0,0212                     0,0799

 Masqué local                                 0,0222                     0,0952

 Poids o

iciels NVIDIA                       0,0124                     0,1223

Le causal prédit le prochain symbole. Le masqué restaure des valeurs, des achats
entiers ou le même champ dans plusieurs achats. Les poids o

iciels ont vu un corpus
et un contexte plus grands.
Sur les 2,34 millions d’achats supplémentaires, l’AP combinée passe de 0,1109 à
0,1146 avec le masquage. Parmi 2 342 alertes, le causal repère 401 
raudes et le
masqué 491.
L’intervalle à 95 % de l’écart d’AP va de -0,0080 à 0,0132.
Sources · Notebook de préentraînement NVIDIA · Masquage PRAGMA §2.3.5

SIA / Dossier du 18 novembre 2026                                                 NVIDIA et IBM / 4
```

## 03_Revolut_PRAGMA

```text
REVOLUT PRAGMA

Apprendre un pro
il bancaire
PRAGMA · Article Revolut, version d’août 2026

  Vocabulaire
  Préentraînement (apprendre des régularités avant de viser une tâche). Masquage
  (cacher une valeur et apprendre à la retrouver). LoRA (adapter le modèle avec un petit
  nombre de paramètres appris).

Ce que le modèle reçoit
Revolut agrège les paiements, activités dans l’application, opérations de trading et
communications d’un client avant une date donnée. Le modèle reçoit aussi l’état du
pro
il à cette date et des jalons plus anciens, par exemple le premier rechargement du
compte.

 Étape                  Ce que PRAGMA apprend

 Découper               Chaque événement a une date et des couples clé/valeur. La clé indique la
                        nature du champ, par exemple Currency. Une valeur textuelle peut être
                        découpée en plusieurs morceaux.

 Encoder                Trois blocs lisent le pro
il, les champs de chaque événement, puis l’historique.
                        Le résultat est un vecteur par client.

 Masquer                L’article combine 15 % de probabilité au niveau du symbole, 10 % au niveau de
                        l’événement et 10 % au niveau de la clé. Le modèle retrouve le contenu
                        d’origine.

L’horloge combine un délai en secondes compressé logarithmiquement et des cycles
pour l’heure, le jour de la semaine et le jour du mois. Deux achats séparés de trois
minutes ou de trois jours peuvent ainsi avoir le même ordre et un encodage du temps
di

érent.
L’article décrit trois tailles (10 M, 100 M, 1 milliard de paramètres) et indique que les
deux premières ont été entraînées sur 16 cartes H100 chacune, la plus grande sur 32.
Sources · PRAGMA §2.1 à 2.3

SIA / Dossier du 18 novembre 2026                                                   Revolut PRAGMA / 1
REVOLUT PRAGMA

Données et résultats publiés
26 millions de clients · 24 milliards d’événements · 25 mois

Structure décrite dans l’article
L’historique assemble des événements datés, avec des champs propres à chaque
source. Le pro
il comprend la 
ormule d’abonnement, la région de service, une tranche
de solde ou l’état de l’assurance. Certains jalons ont leur propre date. Le jeu interne est
anonymisé. L’article publie les 
amilles de champs et quelques exemples.

 Date illustrative             Source            Champs illustrati
s

 02 nov. 2023 · 12:09          Pro
il            Li
elong = 
irst_topup

 07 avr. 2024 · 09:12          Transaction       Type = card_payment, Direction = out

 07 avr. 2024 · 18:20          Application       Interaction avec l’application

 07 avr. 2024 · 19:20          Communication     Channel = email

 08 avr. 2024 · 11:03          Trading           Symbol = EURUSD

Cinq lignes construites pour illustrer la structure décrite. L’article ne donne pas ces
lignes client. Le texte de navigation est une illustration de la source App.

Ce que Revolut annonce
Pour PRAGMA-L (1 milliard de paramètres) adapté avec LoRA, Revolut annonce
+130,2 % d’aire sous la courbe précision-rappel en crédit et +16,7 % de précision et
+64,7 % de rappel en 
raude externe. L’article donne des gains relati
s à ses
ré
érences internes.

  Reproduction possible
  Les données et les poids Revolut ne sont pas publics dans les sources consultées.
  PRAGMATIQ permet d’exécuter une méthode inspirée par l’article, avec ses propres
  données synthétiques.

Sources · PRAGMA §2.1 et tableau 2

SIA / Dossier du 18 novembre 2026                                            Revolut PRAGMA / 2
```

## 04_Dynamiq_PRAGMATIQ

```text
DYNAMIQ PRAGMATIQ

Simuler une banque
PRAGMATIQ 1.1.0 · Implémentation indépendante inspirée de PRAGMA

  Vocabulaire
  Synthétique (généré par logiciel). Parquet (
ichier de données organisé par colonnes).
  Label (réponse attendue, comme un dé
aut de crédit).

L’essai de démarrage génère 2 000 clients, 2 204 810 événements et 46 981
trans
erts.

 Fichier                        Champs observés

 events.parquet                 user_id, ts, source, 
ields (dictionnaire propre à la source)

 pro
iles.parquet               user_id, as_o
, attributes (âge par tranche, pays, pro
ession, revenu,
                                etc.), li
elong (jalon et date)

 trans
ers.parquet              
rom_user, to_user, ts, amount

 labels/                        Dé
aut et départ (user_id, eval_ts, label). Valeur client ajoute pro
it_6m.
                                Fraude (user_id, ts, label). Récurrence ajoute series_id. AML (user_id,
                                observed_through, label). Campagnes (user_id, campaign_id, ts, treated,
                                y0, y1).

Cinq événements du simulateur
 Date                     Source                       Extrait de 
ields

 01/04/23 09:27           transaction                  amount=11.06, currency=EUR,
                                                       channel=contactless

 02/04/23 17:40           transaction                  amount=17.05, currency=EUR, channel=online

 04/04/23 19:09           app                          screen=home, action=tap, os=android_15

 24/04/23 18:00           communication                comm_event=sent, channel=push,
                                                       template=cashback_o

er

 10/06/23 23:44           trading                      instrument=ETH, side=sell, quantity=1.5740

Extrait de u_00000000. Les transactions normales sont sous-échantillonnées dans le

ichier de labels de 
raude.
Sources · Dépôt et notebooks PRAGMATIQ

SIA / Dossier du 18 novembre 2026                                                  Dynamiq PRAGMATIQ / 1
DYNAMIQ PRAGMATIQ

À quel point ça prédit ?
Dé
aut de crédit à 12 mois sur données synthétiques

Essai rapide du dépôt
Deux mille clients, 80 étapes de masquage. Sur 519 clients testés, la précision
moyenne est de 0,0326 avec les vecteurs et 0,0261 avec les comptages
d’événements. Le pipeline standard préentraîne le modèle sur tout le jeu généré, puis
réserve les clients pour le classi
ieur. Ce chi

re sert à véri
ier l’exécution.

Essai avec clients réservés dès le départ
Le modèle d’environ 580 032 paramètres est préentraîné sur 5 893 clients durant 400
étapes. Les historiques sont coupés avant la date de prédiction. Les pro
ils
instantanés, datés d’après la prédiction, sont écartés. Les 2 526 clients de test, dont 62
dé
auts, sont réservés avant l’apprentissage du vocabulaire et du modèle.

 Entrée du même classi
ieur                               AP test   ROC-AUC test

 Comptage des événements                                  0,0242    0,4758

 Vecteur du modèle masqué                                 0,0415    0,5098

La 
réquence du dé
aut sur le test est de 2,45 %. Le ROC-AUC de 0,510 reste près du
hasard (0,500). Le test porte sur le dé
aut de crédit dans la simulation de Dynamiq.
L’écart d’AP est de +0,0173 sur cet essai. L’intervalle à 95 % va de -0,0059 à 0,0615
après rééchantillonnage des clients de test.

Fraude dans la simulation
Sur 4 687 transactions de clients réservés, dont 66 
raudes, le classi
ieur atteint 0,9554
d’AP avec les champs de l’achat et 0,9057 avec le vecteur en plus. Le simulateur
injecte des épisodes de détournement de compte, avec des combinaisons de
montants, canaux et catégories caractéristiques. L’échantillon sous-représente les
transactions normales.
Sources · PRAGMATIQ et son générateur · Article Revolut

SIA / Dossier du 18 novembre 2026                                   Dynamiq PRAGMATIQ / 2
```

## 05_Ressources_et_vocabulaire

```text
RESSOURCES SIA

Quel modèle pour quelle
question ?
Ressources de la réunion · Usages et entraînement

  Les deux TFM
  Transaction Foundation Model (modèle préentraîné pour des transactions ou des
  événements 
inanciers). Tabular Foundation Model (modèle qui généralise d’une table à
  l’autre). En contexte veut dire que les lignes annotées servent d’exemples au moment de
  prédire, sans réentraîner les poids du modèle.

Timestral · Mistral
Prévoit des valeurs dans le temps avec une plage d’incertitude. Préentraînement sur
séries synthétiques, puis adaptation sur données réelles et arti
icielles, avec contexte
plus long. Mistral publie des résultats de ré
érence en prévision. Pour SIA, essayer une
série régulière comme la dépense quotidienne ou un volume d’alertes, plutôt que le
verdict sur un achat.
Sources · Timestral

TabFM · Google Research
Prédit une colonne cible à partir d’exemples de lignes annotées. L’article décrit un
réseau de 400 M de paramètres qui relie cellules, colonnes et lignes. Il a appris sur des
tables arti
icielles issues de modèles de relations entre variables. Google annonce la
première place de sa variante de base parmi les modèles tabulaires sans ajustement
sur TabArena.
Sources · TabFM

TabPFN · Prior Labs, et TabICLv2 · Inria
Deux modèles tabulaires entraînés sur des tâches arti
icielles. En entrée, un tableau
avec des lignes annotées et d’autres à prédire. TabPFN-3.5 publie aussi des tests sur
des tables découpées dans le temps. TabICLv2 a été testé ici sur IBM avec les mêmes
4 096 exemples que son comparateur XGBoost.
Sources · TabICLv2
Sources · Rapport TabPFN-3.5 · TabArena · Poids TabFM (usage non commercial)

SIA / Dossier du 18 novembre 2026                                              Ressources SIA / 1
RESSOURCES SIA

Outils, tests et vocabulaire
Les autres liens de la réunion

Gemma 4 · Google DeepMind
Famille de décodeurs généralistes qui apprennent à produire du texte et à traiter
d’autres modalités. Google cite du texte Web, du code, des maths, des images et de
l’audio. Intérêt ici pour des descriptions textuelles de marchands. Les scores publiés
concernent surtout le langage, le raisonnement et la compréhension multimodale.

Liquid AI et NeMo Data Designer
La réunion ne précise pas quel modèle Liquid AI viser. LFM2.5 
ournit un exemple
d’architecture de langage compacte mêlant attention et convolutions. NeMo Data
Designer sert à 
abriquer des jeux synthétiques avec des colonnes et contraintes
con
igurables. Le réalisme de la 
raude générée reste à valider.

Ce que disent les benchmarks
TabArena compare des méthodes sur des tables de classi
ication et de régression.
Pour TabFormer, la période de test suit celle de l’entraînement et la 
raude est rare.
Véri
ier l’AP et les alertes sur ce protocole, même si un modèle gagne sur TabArena.

  Trois gestes di

érents
  Masquer. Cacher le montant d’un achat et demander au modèle de le reconstituer.
  Encoder le temps. Représenter l’heure sur un cercle pour rapprocher 23 h 58 de 0 h 02,
  puis ajouter le délai entre les achats. Appliquer du dropout. Retirer des signaux au
  hasard pendant l’apprentissage pour que le modèle en exploite plusieurs.

Au moment de noter une 
raude, calculer les délais avec les achats déjà observés. Le
label 
raude et les événements 
uturs servent à évaluer la prédiction plus tard.
Sources · Fiche Gemma 4 · Liquid AI LFM2.5 · NeMo Data Designer

SIA / Dossier du 18 novembre 2026                                         Ressources SIA / 2
```

## 06_IBM_TabFormer_Profil_des_donnees

```text
SIA / JEU DE DONNÉES

IBM TabFormer
Paiements par carte simulés dans le 
ichier public card_transaction.v1.csv.

     24 386 900                                                     2 000                                                            29 757 · 0,122 %
     transactions                                                   utilisateurs 
icti
s                                             
raudes

Dix transactions du 
ichier
Dix utilisateurs di

érents, avec des achats en ligne, avec puce ou à piste magnétique, ainsi que des erreurs, des 
raudes et un montant négati
. Les lignes sont choisies pour leur
variété.

                                                                                                                                Merchant                                                Is
 User     Card      Year   Month   Day   Time    Amount       Use Chip              Merchant Name             Merchant City                    Zip       MCC    Errors?
                                                                                                                                State                                                   Fraud?

 0        0         2002   9       1     06:21   $134.09      Swipe Transaction     3527213246127876953       La Verne          CA             91750.0   5300   –                       No

 200      0         2020   1       2     19:03   $57.08       Chip Transaction      1913477460590765860       Federal Way       WA             98023.0   5300   –                       No

 401      0         2020   1       8     07:44   $59.45       Online Transaction    7035602569409149834       ONLINE            –              –         5311   –                       No

 601      0         2016   6       30    12:47   $198.46      Online Transaction    3635551857898739641       ONLINE            –              –         5310   –                       Yes

 800      1         2006   8       17    17:11   $118.00      Swipe Transaction     4552887027432897467       Oakland           CA             94606.0   3596   –                       Yes

 1002     1         2019   6       20    16:33   $17.32       Chip Transaction      -727612092139916043       Rome              Italy          –         5411   –                       Yes

 1200     0         2015   5       2     07:11   $-91.00      Swipe Transaction     4081535247279879452       Reno              OH             45773.0   5541   –                       No

 1400     0         2017   9       10    15:14   $97.00       Chip Transaction      112925206871091074        Eastlake          OH             44095.0   5541   Insu

icient Balance,   No

 1601     1         2010   11      26    13:11   $44.58       Online Transaction    7035602569409149834       ONLINE            –              –         5311   Bad CVV,                No

 1850     0         2018   9       27    16:21   $1012.99     Chip Transaction      -2390715188381330427      Puerto Vallarta   Mexico         –         5712   –                       No

– indique une cellule vide. Les en-têtes et le 
ormat des valeurs illustrées proviennent du 
ichier source.
Merchant Name est l’identi
iant du commerçant. MCC est son code de catégorie. Is Fraud? est l’étiquette de 
raude utilisée pour évaluer les modèles.

Dépôt IBM TabFormer

SIA / IBM TabFormer / card_transaction.v1.csv                                                                                                                                                 1/2
SIA / PROFIL DES COLONNES

Les 15 champs du 
ichier
Statistiques et 
réquences sur les 24 386 900 transactions.

 Champ                   Min.         Moyenne      Max.          Q1          Médiane     Q3          % remplies       Les 5 valeurs les plus 
réquentes

                                                                                                                      486 0,34 % · 396 0,33 % · 332 0,29 %
 User                           0     1 001,02        1 999         510        1 006       1 477       100,00 %
                                                                                                                      262 0,28 % · 1249 0,27 %

                                                                                                                      0 35,66 % · 1 26,63 % · 2 17,66 %
 Card                           0        1,35             8           0          1            2        100,00 %
                                                                                                                      3 11,44 % · 4 5,37 %

 Year                      1991        2011,96        2020         2008        2013        2016        100,00 %       –

 Month                          1        6,53          12             3          7            10       100,00 %       –

 Day                            1       15,72          31             8          16           23       100,00 %       –

 Time                      00:00        12:54         23:59        09:04       12:42       16:26       100,00 %       –

 Amount                   -500,00       43,63       12 390,50       9,20       30,14       65,06       100,00 %       –

                                                                                                                      Swipe Transaction 63,09 % · Chip Transaction 25,78 %
 Use Chip                       –         –               –           –          –            –        100,00 %
                                                                                                                      Online Transaction 11,13 %

                                                                                                                      1799189980464955940 4,63 % · -4282466774399734331 4,63 %
 Merchant Name                  –         –               –           –          –            –        100,00 %       2027553650310142703 4,22 % · -2088492411650162548 2,95 %
                                                                                                                      -1288082279022882052 2,82 %

                                                                                                                      ONLINE 11,16 % · Houston 1,01 % · Los Angeles 0,74 %
 Merchant City                  –         –               –           –          –            –        100,00 %
                                                                                                                      Miami 0,73 % · Brooklyn 0,64 %

                                                                                                                      Vide 11,16 % · CA 10,63 % · TX 7,35 %
 Merchant State                 –         –               –           –          –            –         88,84 %
                                                                                                                      FL 5,98 % · NY 5,93 %

                                                                                                                      Vide 11,80 % · 98516.0 0,23 % · 43830.0 0,20 %
 Zip                            –         –               –           –          –            –         88,20 %
                                                                                                                      55024.0 0,18 % · 95076.0 0,18 %

                                                                                                                      5411 11,73 % · 5499 10,99 % · 5541 10,82 %
 MCC                            –         –               –           –          –            –        100,00 %
                                                                                                                      5812 7,37 % · 5912 5,77 %

                                                                                                                      Vide 98,41 % · Insu

icient Balance, 1,00 % · Bad PIN, 0,24 %
 Errors?                        –         –               –           –          –            –          1,59 %
                                                                                                                      Technical Glitch, 0,20 % · Bad Card Number, 0,05 %

 Is Fraud?                      –         –               –           –          –            –        100,00 %       No 99,88 % · Yes 0,12 %

Lecture. Q1, médiane et Q3 correspondent aux seuils de 25 %, 50 % et 75 %. Les statistiques de Amount sont en dollars. Celles de Time utilisent les minutes depuis minuit. Les statistiques de User et
Card résument les indices tels qu’ils sont codés.
Pourcentages. Toutes les 
réquences utilisent le total des 24 386 900 lignes, cellules vides comprises. – indique une statistique sans objet ou un classement non pertinent pour le champ.

SIA / IBM TabFormer / card_transaction.v1.csv                                                                                                                                                      2/2
```

## 07_Dynamiq_PRAGMATIQ_Profil_des_donnees

```text
SIA / DYNAMIQ PRAGMATIQ

PRAGMATIQ · Dix événements
Données 
ictives générées par Dynamiq. Statistiques sur le jeu brut de 10 000 utilisateurs et 10 991 622 événements.

Les quatre vrais en-têtes de events.parquet
 user_id                   ts                                 source                       
ields

                                                                                           screen=home · action=view · device_id=dev_7035619731 · os=ios_17
 u_00000000                2023-06-23 20:39:22                app
                                                                                           app_version=10.25 · geo_country=DE

                                                                                           screen=cards · action=tap · device_id=dev_4952649708 · os=ios_18
 u_00000027                2024-06-18 22:52:50                app
                                                                                           app_version=10.9 · geo_country=GB

 u_00000000                2023-07-07 17:00:00                communication                comm_event=sent · campaign_id=camp_0009 · channel=push · template=travel_
x

 u_00000065                2024-05-13 18:23:53                communication                comm_event=click · campaign_id=camp_0032 · channel=email · template=savings_nudge

                                                                                           instrument=ETH · side=buy · quantity=8.5590 · price=34.49
 u_00000000                2023-07-03 21:46:20                trading
                                                                                           order_type=market · venue=internal

                                                                                           instrument=SOL · side=sell · quantity=7.3729 · price=3.46
 u_00000503                2023-11-16 15:46:40                trading
                                                                                           order_type=limit · venue=internal

                                                                                           amount=9.48 · currency=EUR · mcc=5815 · merchant=DISNEY PLUS
 u_00000000                2023-06-18 00:14:20                transaction
                                                                                           txn_type=direct_debit · channel=direct_debit · country=DE

                                                                                           amount=27.24 · currency=GBP · mcc=4829 · merchant=P2P TRANSFER
 u_00000027                2024-07-06 09:14:51                transaction
                                                                                           txn_type=p2p_in · channel=app · country=GB · counterparty=u_00004752

                                                                                           amount=54.64 · currency=PLN · mcc=4111 · merchant=MEGABUS 151
 u_00001642                2023-12-01 19:51:13                transaction
                                                                                           txn_type=card_payment · channel=contactless · country=PL

                                                                                           amount=32.22 · currency=EUR · mcc=4829 · merchant=P2P TRANSFER
 u_00001084                2024-01-15 22:20:04                transaction
                                                                                           txn_type=p2p_out · channel=app · country=FR · counterparty=u_00003576

ields est un dictionnaire (nom du champ et valeur). Ses clés varient selon source. Les valeurs gardent la notation du 
ichier, et ts est a

iché à la seconde.
Les exemples illustrent l’application, les communications, le trading (opérations de marché) et les transactions, dont deux virements entre utilisateurs. Dépôt Dynamiq

SIA / Dynamiq PRAGMATIQ / Données simulées                                                                                                                                     1/8
SIA / DYNAMIQ PRAGMATIQ

Sources, dates et volume
Résultats calculés sur les 10 991 622 lignes de events.parquet.

 source                                        Événements                   % du total          Les 5 heures les plus 
réquentes dans cette source

 app                                           6 165 936                     56,10 %            19 h 8,65 % · 20 h 8,13 % · 18 h 8,08 % · 21 h 7,09 % · 17 h 6,33 %
 transaction                                   4 503 746                     40,97 %            12 h 7,35 % · 18 h 7,23 % · 09 h 6,97 % · 10 h 6,82 % · 17 h 6,80 %
 communication                                  275 351                       2,51 %            17 h 18,44 % · 10 h 11,00 % · 18 h 10,91 % · 16 h 10,17 % · 12 h 7,82 %
 trading                                         46 589                       0,42 %            15 h 9,62 % · 09 h 9,28 % · 16 h 8,92 % · 08 h 8,29 % · 20 h 6,47 %

Dates des événements (ts)
 Source                                             Min.                   Moyenne                     Max.                       Q1                     Médiane                   Q3

 Ensemble                                    01/01/2023 04:49         06/04/2024 23:43          01/02/2025 00:00          27/11/2023 12:01          18/04/2024 18:54         31/08/2024 18:09
 app                                         01/01/2023 10:38         01/04/2024 21:53          01/02/2025 00:00          20/11/2023 08:29          11/04/2024 18:54         27/08/2024 15:55
 communication                               17/01/2023 12:00         19/04/2024 16:58          21/12/2024 22:02          03/02/2024 11:00          12/05/2024 12:00         28/08/2024 12:00
 trading                                     01/05/2023 08:38         12/04/2024 16:31          31/01/2025 23:07          04/12/2023 08:31          17/04/2024 15:47         30/08/2024 10:04
 transaction                                 01/01/2023 04:49         13/04/2024 02:27          31/01/2025 23:59          03/12/2023 14:07          26/04/2024 10:08         06/09/2024 21:47
Première ligne datée du 01/01/2023 à 04:49:27. Dernière le 01/02/2025 à 00:00:27. Le 
ichier ne spéci
ie pas de 
useau horaire. Les heures désignent des tranches d’une heure.

Couverture et volume
 En-tête                            % rempli         Valeurs observées

                                                     10 000 identi
iants. Les plus 
réquents : u_00008825 0,05 % · u_00004838 0,05 % · u_00002504 0,04 %
 user_id                           100,00 %
                                                     u_00003998 0,04 % · u_00007661 0,04 %
 ts                                100,00 %          Répartition par année : 2023 : 3 389 167 (30,83 %) · 2024 : 7 114 099 (64,72 %) · 2025 : 488 356 (4,44 %)
 source                            100,00 %          Quatre catégories, détaillées dans le premier tableau.
 
ields                            100,00 %          Dictionnaire présent à chaque ligne. La présence des clés est calculée au sein de leur source.
Événements par utilisateur : minimum 18, moyenne 1 099,16, maximum 5 265. Q1 / médiane / Q3 : 592 / 1 030 / 1 494,25.

SIA / Dynamiq PRAGMATIQ / Données simulées                                                                                                                                                  2/8
SIA / DYNAMIQ PRAGMATIQ

Champs de transaction
4 503 746 événements de source transaction. Chaque pourcentage ci-dessous utilise ce total, sau
 dans le tableau par devise.

 Champ                                % rempli         Valeurs distinctes      Les 5 valeurs les plus 
réquentes et les autres valeurs courantes

                                                                               GBP 54,94 % · EUR 39,98 % · PLN 5,08 %
 currency                             100,00 %                  4
                                                                               USD < 0,01 %
                                                                               GB 54,94 % · FR 10,32 % · DE 9,84 %
 country                              100,00 %                  7              IE 9,48 % · LT 5,21 %
                                                                               Autres valeurs : ES, PL
                                                                               5411 15,87 % · 4829 10,01 % · 5812 8,66 %
 mcc                                  100,00 %                 25
                                                                               5814 7,48 % · 5969 6,55 %
                                                                               P2P TRANSFER 10,01 % · EMPLOYER PAYROLL 2,43 % · LANDLORD STANDING ORDER 1,34 %
 merchant                             100,00 %               20 246
                                                                               SPAR 1787 1,25 % · OVERDRAFT FEE 0,77 %
                                                                               card_payment 76,82 % · p2p_in 5,01 % · p2p_out 5,01 %
 txn_type                             100,00 %                  9              direct_debit 4,48 % · credit_trans
er 3,64 %
                                                                               Autres valeurs : atm_withdrawal, standing_order, overdra
t_
ee, crypto_topup
                                                                               online 34,07 % · contactless 25,36 % · pos 17,70 %
 channel                              100,00 %                  8              app 10,01 % · direct_debit 5,82 %
                                                                               Autres valeurs : trans
er, atm, system
                                                                               Vide 89,99 % · u_00007891 0,01 % · u_00008846 0,01 %
 counterparty                         10,01 %                10 000
                                                                               u_00003576 0,01 % · u_00002227 0,01 %
 amount                               100,00 %                  –              Montant dans la devise de la ligne. Voir le tableau ci-dessous.

Montants par devise
 Devise (événements)                                 Min.                    Moyenne                      Max.                        Q1                     Médiane                      Q3

 EUR (1 800 694)                                     0,74                     190,60                   52 591,06                    19,19                     40,56                      83,00
 GBP (2 474 288)                                     0,71                     166,69                   37 743,38                    16,45                     34,80                      71,39
 PLN (228 663)                                       5,05                     847,56                  123 965,62                    82,31                     175,03                    359,31
 USD (101)                                           1,35                     667,68                    1 205,26                    425,62                    699,21                    948,87
counterparty indique l’identi
iant 
icti
 de l’autre utilisateur dans un virement entre utilisateurs. La clé est absente des autres types de transaction et cette absence est comptée comme Vide. MCC est
le code de catégorie du commerçant.
Q1 / médiane / Q3 sont les seuils à 25 % / 50 % / 75 %. Les devises correspondent aux lignes du simulateur. Le tableau présente les montants sans conversion.

SIA / Dynamiq PRAGMATIQ / Données simulées                                                                                                                                                           3/8
SIA / DYNAMIQ PRAGMATIQ

Application et communications
Les pourcentages correspondent au total de la source indiquée. Pour les catégories avec plus de cinq valeurs, les pourcentages détaillent les cinq premières.

Application · 6 165 936 événements
 Champ                          % rempli       Valeurs distinctes   Les 5 valeurs les plus 
réquentes et les autres valeurs courantes

 action                         100,00 %               2            view 69,11 % · tap 30,89 %
                                                                    home 34,40 % · payments 18,19 % · cards 10,49 %
 screen                         100,00 %              10            trans
ers 9,29 % · analytics 7,90 %
                                                                    Autres valeurs : trading, rewards, settings, crypto, support
                                                                    dev_1775195857 0,05 % · dev_2937714226 0,05 % · dev_4062218724 0,05 %
 device_id                      100,00 %            12 920
                                                                    dev_2173799761 0,05 % · dev_5751793532 0,04 %
                                                                    ios_18 25,81 % · ios_17 25,13 % · android_15 24,57 %
 os                             100,00 %               4
                                                                    android_14 24,48 %
                                                                    10.29 2,87 % · 10.19 2,78 % · 10.22 2,71 %
 app_version                    100,00 %              70
                                                                    10.36 2,69 % · 10.30 2,67 %
                                                                    GB 55,20 % · FR 10,22 % · DE 10,10 %
 geo_country                    100,00 %               7            IE 9,44 % · PL 5,16 %
                                                                    Autres valeurs : ES, LT

Communications · 275 351 événements
 Champ                          % rempli       Valeurs distinctes   Les 5 valeurs les plus 
réquentes et les autres valeurs courantes

 comm_event                     100,00 %               3            sent 66,88 % · open 24,48 % · click 8,64 %
 channel                        100,00 %               2            push 61,08 % · email 38,92 %
                                                                    camp_0029 3,68 % · camp_0035 3,67 % · camp_0046 3,56 %
 campaign_id                    100,00 %              50
                                                                    camp_0027 3,46 % · camp_0032 3,45 %
                                                                    travel_
x 19,34 % · cashback_o

er 19,05 % · savings_nudge 17,71 %
 template                       100,00 %               6            re
erral_bonus 16,49 % · premium_trial 13,89 %
                                                                    Autres valeurs : trading_promo

SIA / Dynamiq PRAGMATIQ / Données simulées                                                                                                                      4/8
SIA / DYNAMIQ PRAGMATIQ

Trading et virements
Ordres de marché de la source trading et contenu du 
ichier de virements entre utilisateurs.

Trading · 46 589 événements
 Champ                                 % rempli          Valeurs distinctes       Les 5 valeurs les plus 
réquentes et les autres valeurs courantes

                                                                                  SOL 10,99 % · BTC 10,78 % · ETH 10,24 %
 instrument                           100,00 %                  12                MSFT 7,80 % · AAPL 7,79 %
                                                                                  Autres valeurs : NVDA, BARC.L, SPY, VOD.L, TSLA, AMZN, QQQ
 side                                 100,00 %                   2                buy 57,90 % · sell 42,10 %
 order_type                           100,00 %                   2                market 80,31 % · limit 19,69 %
 venue                                100,00 %                   1                internal 100,00 %

 Champ                                            Min.               Moyenne                  Max.                     Q1             Médiane            Q3        % rempli

 price                                            0,11                 183,41               22 158,72                 26,34            67,42           173,97      100,00 %
 quantity                                      0,0224                  2,4765               134,3175               0,7581              1,4820          2,9299      100,00 %

trans
ers.parquet · 225 675 lignes
 Champ                                 % rempli          Valeurs distinctes       Les 5 valeurs les plus 
réquentes et les autres valeurs courantes

                                                                                  u_00007891 0,14 % · u_00006593 0,13 % · u_00001695 0,13 %
 
rom_user                            100,00 %                 9 992
                                                                                  u_00003576 0,12 % · u_00002227 0,12 %
                                                                                  u_00008846 0,13 % · u_00003576 0,13 % · u_00007891 0,13 %
 to_user                              100,00 %                 9 998
                                                                                  u_00002227 0,13 % · u_00003749 0,12 %

 Champ                                            Min.               Moyenne                  Max.                     Q1             Médiane            Q3        % rempli

 ts                                          11/01/2023              05/06/2024            30/01/2025           21/02/2024          18/06/2024        09/10/2024   100,00 %
 amount                                           1,00                 44,99                1 180,12                  16,38            30,07            55,20      100,00 %

rom_user et to_user identi
ient l’émetteur et le destinataire. Le 
ichier contient le montant sans colonne devise.

SIA / Dynamiq PRAGMATIQ / Données simulées                                                                                                                                    5/8
SIA / DYNAMIQ PRAGMATIQ

Pro
ils utilisateurs
Attributs et jalons du compte dans pro
iles.parquet.

En-têtes exacts : user_id, as_o
, attributes, li
elong. Les quatre champs sont remplis à 100 %. Les 10 000 identi
iants sont tous distincts et la date de pro
il as_o
 est
toujours le 01/02/2025. Chaque jalon de la liste li
elong comporte une clé key et une date ts.

Clés d’attribut et types de jalon
 Champ                               % rempli          Valeurs distinctes       Les 5 valeurs les plus 
réquentes et les autres valeurs courantes

                                                                                40-49 23,66 % · 30-39 23,27 % · 20-29 21,15 %
 age_band                           100,00 %                   8                50-59 18,23 % · 60-69 5,71 %
                                                                                Autres valeurs : 70-79, 80-89, 10-19
                                                                                GB 55,31 % · DE 10,11 % · FR 9,89 %
 country                            100,00 %                   7                IE 9,75 % · PL 5,04 %
                                                                                Autres valeurs : ES, LT
                                                                                employee 64,94 % · sel
_employed 15,09 % · student 10,08 %
 occupation                         100,00 %                   5
                                                                                retired 7,19 % · executive 2,70 %
                                                                                2k-4k 43,72 % · 1k-2k 29,48 % · 4k-8k 12,97 %
 income_band                        100,00 %                   5
                                                                                0-1k 11,26 % · 8k+ 2,57 %
 kyc_tier                           100,00 %                   2                
ull 89,94 % · basic 10,06 %
 marital                            100,00 %                   2                single 60,67 % · married 39,33 %
 housing                            100,00 %                   2                rent 54,97 % · own 45,03 %
                                                                                account_opened 28,25 % · kyc_passed 28,25 % · card_activated 28,25 %
 li
elong.key                       100,00 %                   6                trading_enabled 7,09 % · address_change 4,39 %
                                                                                Autres valeurs : premium_upgrade
Fréquences de li
elong.key sur les 35 401 jalons. Pour device_count, les valeurs sont 1 (70,79 %) et 2 (29,21 %).

Résumé numérique
 Champ                                          Min.               Moyenne                  Max.                  Q1                Médiane            Q3        % rempli

 attributes.device_count                        1,00                  1,29                  2,00                  1,00                1,00             2,00      100,00 %
 Jalons par pro
il                              3,00                  3,54                  6,00                  3,00                3,00             4,00      100,00 %
 li
elong.ts                               01/01/2023              12/09/2023            31/01/2025            07/05/2023         06/09/2023        02/01/2024   100,00 %

SIA / Dynamiq PRAGMATIQ / Données simulées                                                                                                                                   6/8
SIA / DYNAMIQ PRAGMATIQ

Les réponses à prédire
Les 
ichiers labels/*.parquet 
ournissent les réponses connues, générées par le simulateur.

Fichiers de réponses · chacun est présenté avec son en-tête exact
 Dans labels/                      Colonnes                                          Lignes         Utilisateurs             label = 1          Signi
ication
                                                                                                                                                Appartenance à un réseau de mules (comptes qui
 aml.parquet                       user_id, observed_through, label                  10 000            10 000              60 (0,60 %)
                                                                                                                                                
ont circuler des 
onds).
 churn_6m.parquet                  user_id, eval_ts, label                            8 502            8 502              892 (10,49 %)         Arrêt de l’activité du client dans les six mois.
                                                                                                                                                Envoi d’un message et conversions simulées avec
 comm_upli
t.parquet               user_id, campaign_id, ts, treated, y0, y1         327 667           9 997            Voir page suivante
                                                                                                                                                ou sans message.
                                                                                                                                                Dé
aut de crédit (non-remboursement) à douze
 de
ault_12m.parquet               user_id, eval_ts, label                            8 419            8 419               208 (2,47 %)
                                                                                                                                                mois.
                                                                                                                                                Transactions étiquetées, dont des opérations
 
raud.parquet                     user_id, ts, label                                30 375            10 000              375 (1,23 %)
                                                                                                                                                légitimes échantillonnées.
                                                                                                                                                Pro
it client positi
 sur six mois, avec montant
 ltv_positive.parquet              user_id, eval_ts, label, pro
it_6m                 8 502            8 502             6 201 (72,94 %)
                                                                                                                                                observé.
 recurring.parquet                 user_id, ts, series_id, label                     451 876           10 000           421 876 (93,36 %)       Appartenance à une série de paiements récurrents.
user_id et label sont remplis à 100 % quand la colonne existe. label vaut 0 ou 1. Les pourcentages décrivent ces 
ichiers, dont certains contiennent un échantillon. Ils ne sont pas les taux de
l’ensemble des événements.
Source des calculs : 
ichiers bruts du run SIA pragmatiq_holdout_10000_400_0, PRAGMATIQ 1.1.0, graine 0 (paramètre qui 
ixe le tirage aléatoire). Dynamiq

SIA / Dynamiq PRAGMATIQ / Données simulées                                                                                                                                                         7/8
SIA / DYNAMIQ PRAGMATIQ

Détail des 
ichiers de réponses
Dates, couverture et autres champs des sept 
ichiers labels/*.parquet.

 Fichier / champ                               Min.               Moyenne                  Max.                   Q1                Médiane                   Q3    % rempli

 aml
                                            01/02/2025           01/02/2025            01/02/2025            01/02/2025           01/02/2025           01/02/2025   100,00 %
 observed_through
 churn_6m
                                            01/08/2024           01/08/2024            01/08/2024            01/08/2024           01/08/2024           01/08/2024   100,00 %
 eval_ts
 comm_upli
t
                                            17/01/2023           18/04/2024            19/12/2024            03/02/2024           12/05/2024           08/08/2024   100,00 %
 ts
 de
ault_12m
                                            01/02/2024           01/02/2024            01/02/2024            01/02/2024           01/02/2024           01/02/2024   100,00 %
 eval_ts
 
raud
                                            01/01/2023           13/04/2024            31/01/2025            06/12/2023           26/04/2024           04/09/2024   100,00 %
 ts
 ltv_positive
                                            01/08/2024           01/08/2024            01/08/2024            01/08/2024           01/08/2024           01/08/2024   100,00 %
 eval_ts
 recurring
                                            01/01/2023           13/05/2024            31/01/2025            12/01/2024           01/06/2024           04/10/2024   100,00 %
 ts
ts date l’événement. eval_ts est la date à partir de laquelle commence la prévision. observed_through indique jusqu’à quelle date l’historique est observé.

Champs supplémentaires
 Champ                                           % rempli         Valeurs et 
réquences
                                                                  38 202 identi
iants renseignés. Vide 6,64 % · inv_9910 0,01 % · inv_1385 0,01 %
 recurring.series_id                             93,36 %
                                                                  inv_5921 0,01 % · inv_2814 0,01 %
                                                                  50 campagnes. camp_0027 2,79 % · camp_0028 2,79 % · camp_0029 2,79 %
 comm_upli
t.campaign_id                        100,00 %
                                                                  camp_0025 2,78 % · camp_0026 2,75 %
 comm_upli
t.treated                            100,00 %          Message envoyé. 1 56,20 % · 0 43,80 %
 comm_upli
t.y0                                 100,00 %          Conversion simulée sans message. 0 64,93 % · 1 35,07 %
 comm_upli
t.y1                                 100,00 %          Conversion simulée avec message. 0 54,14 % · 1 45,86 %

 Champ                                         Min.               Moyenne                  Max.                   Q1                Médiane                   Q3    % rempli

 ltv_positive.pro
it_6m                       -18,00                40,75                 965,51                -1,96                25,51                59,76     100,00 %

SIA / Dynamiq PRAGMATIQ / Données simulées                                                                                                                                     8/8
```

## 08_Revolut_PRAGMA_Donnees_et_sources

```text
SIA / REVOLUT PRAGMA

D’où viennent les données ?
Ce que Revolut publie sur le corpus de préentraînement dans la version 2 de son article.

Des historiques issus de l’activité Revolut
« real 
inancial ledgers » [A §4.3]
Revolut décrit de vrais historiques bancaires issus de sa plate
orme. Sa publication technique cite les
systèmes à l’origine des données. [B]
« mutable core ledgers emitting partial events, immutable 
rontend telemetry, daily warehouse exports, and
periodic user snapshots. » [B]
Cela couvre les registres bancaires internes, l’activité observée dans l’inter
ace, les exports quotidiens de
l’entrepôt de données et des instantanés de pro
ils. [B]

Anonymisation et exemples de l’article
« 
ully anonymised and contains no personally identi
iable in
ormation » [A §2.1]
Les auteurs décrivent aussi chaque observation comme un historique pseudonymisé (rattaché à un identi
iant
de remplacement) associé à une date d’évaluation. Ce sont les termes du papier. Les étapes précises
d’anonymisation ne sont pas détaillées dans cette section. [A §2.1]
« All values shown are synthetic » [A 
ig. 2]
Cette phrase concerne les valeurs a

ichées dans l’illustration de l’article. [A 
ig. 2]

Taille et période du corpus
 Dossiers utilisateurs           Pays                 Événements                   Tokens

 26 millions                     111                  24 milliards                 207 milliards

« 25 months 
rom 2023 to 2025 » [A §2.1.3]
Les chi

res sont ceux annoncés par Revolut pour le préentraînement. Un token est une unité que le modèle
lit, par exemple un nom de champ, une valeur ou un morceau de texte. Un événement peut en contenir
plusieurs. [A §2.1–2.2]

SIA / Revolut PRAGMA                                                                                            1/2
SIA / REVOLUT PRAGMA

Que contient un dossier ?
Les exemples ci-dessous reprennent les libellés publiés. Les liens courts ouvrent la section correspondante.

Un historique et un état de pro
il
Pour une date d’évaluation, le dossier rassemble les événements antérieurs et les attributs du pro
il à cette
date. Un événement est daté et comporte des paires clé–valeur (nom du champ et contenu). Les clés
dépendent de la source. [A §2.1–2.1.2]

 Famille                      Exemples ou champs décrits                                                         Source

                              Type = card_payment, Direction = out. Créditer le compte et payer 
ont
 Transactions                                                                                                    [A §2.1.1]
                              partie des activités citées.

 Application                  Navigation dans l’application. L’article décrit la source.                         [A §2.1.1]

 Opérations de marché         Symbol est donné comme clé propre à cette source.                                  [A §2.1.1]

 Communications               « Channel: email » est l’exemple utilisé pour expliquer le canal et l’heure.       [A §2.2]

                              Plan = metal, tranche de solde, état de l’assurance et région de service.
 État du pro
il                                                                                                  [A §2.1–2.1.2]
                              L’article mentionne aussi la devise du compte.

                              Li
elong = 
irst_topup. Le premier rechargement garde son propre
 Jalons du compte                                                                                                [A §2.1.2]
                              horodatage.

                              Numérique, catégorie ou texte. Exemples cités : le code de catégorie du
 Types de valeurs                                                                                                [A §2.2]
                              commerçant (MCC) et un champ Description.

Comment les données sont rangées
Un index par utilisateur, basé sur LMDB (stockage par clé), associe l’utilisateur à son pro
il encodé et à ses
statistiques de tokens. Les événements sont répartis dans des 
ichiers Parquet (
ormat de données en
colonnes), regroupés par nombre d’événements dans l’historique. [A §2.4]
Les sources consultées donnent des exemples de clés et des chi

res globaux. Les 
ichiers internes, l’en-tête complet par source et
les 
réquences par champ ne sont pas publiés dans ces sources.

Sources
[A] Revolut Research, PRAGMA: Revolut Foundation Model, arXiv v2. [Article]
[B] Revolut, From research to real time, 21 octobre 2026. [Publication technique]

SIA / Revolut PRAGMA                                                                                                              2/2
```

## 09_SIA_Metriques_de_performance

```text
SIA / MÉTRIQUES DE PERFORMANCE

Quels scores pour la 
raude ?
Métriques publiées par NVIDIA et Revolut, et mesures e

ectivement utilisées dans les essais SIA.

 Source et évaluation                                Indicateurs e

ectivement utilisés                                        Exemple de résultat

 NVIDIA · IBM TabFormer                              AP, ROC-AUC sur le même test chronologique de 100 000                     Champs seuls → combinaison : AP 0,1238 → 0,1755, ROC-AUC
 [NVIDIA, tableau 1]                                 transactions.                                                             0,9885 → 0,9925.

 Revolut · PRAGMA, 
raude externe                    Précision, rappel. Le papier donne des gains relati
s au modèle           PRAGMA-L : +16,7 % en précision et +64,7 % en rappel, en
 [PRAGMA, §3.2 et tableau 2]                         interne.                                                                  relati
.

                                                     AP et ROC-AUC dans la reproduction. Fraudes trouvées,
 SIA · IBM TabFormer                                                                                                           Mélange de détecteurs : 893 
raudes parmi 2 442 alertes et AP de
                                                     précision et rappel au même nombre d’alertes pour les essais
 [SIA-1, SIA-2]                                                                                                                0,3168.
                                                     locaux.

 SIA · Dynamiq PRAGMATIQ                             AP, ROC-AUC dans les essais sur la 
raude simulée et le dé
aut            Fraude simulée, champs seuls : AP 0,9554. Dé
aut de crédit,
 [SIA-3]                                             de crédit.                                                                résumé du compte : AP 0,0415.

Comment lire et calculer les scores ?
VP = 
raudes signalées, FP = achats légitimes signalés, FN = 
raudes manquées. P et R désignent la précision et le rappel. Pour l’AP, j parcourt les seuils de la note la plus stricte à la plus
permissive.

 Mesure                          Formule                                            Ce qu’elle dit                                                                      Où elle est utilisée

 AP                                                                                 Résume la précision quand on baisse le seuil et que l’on récupère
                                 AP = ∑j (Rj − Rj−1) Pj                                                                                                                 NVIDIA · SIA
 Précision moyenne                                                                  davantage de 
raudes. Plus haut est meilleur.

 ROC-AUC
                                 ∫01 R(u) du                                        Chance qu’une 
raude soit classée devant un achat légitime tiré au hasard           NVIDIA · SIA
 Aire sous la courbe
                                 u = FP / nombre d’achats légitimes                 (égalité : un demi-point). Plus haut est meilleur.                                  PRAGMA, autres tâches
 ROC

 Précision                       VP / (VP + FP)                                     Parmi les alertes, quelle part correspond à une 
raude ?                            PRAGMA · SIA

 Rappel                          VP / (VP + FN)                                     Parmi toutes les 
raudes, quelle part a été retrouvée ?                             PRAGMA · SIA

                                 Ck = ∑i=1k y(i)                                    À capacité identique, combien de 
raudes l’équipe trouve-t-elle ? Précision à
 Fraudes au budget k                                                                                                                                                    SIA
                                 y(i) = 1 si l’alerte i est une 
raude              k = Ck/k. Rappel à k = Ck/nombre total de 
raudes.

Pour SIA. Compare d’abord l’AP sur les mêmes achats, puis les 
raudes trouvées, la précision et le rappel au budget d’alertes prévu.

SIA / Métriques de per
ormance                                                                                                                                                                     1/2
SIA / MÉTRIQUES DE PERFORMANCE

Quelles mesures pour les autres questions ?
Deux scores de l’article Revolut utiles pour lire ses résultats, puis deux mesures des probabilités documentées chez SIA.

 Mesure                          Formule                                                  Ce qu’elle représente                                                        Où elle est utilisée

                                  1                                                       Aire sous la courbe précision–rappel. La valeur dépend de la
 PR-AUC                          ∫0 P(r) dr                                                                                                                            PRAGMA · dé
aut de crédit,
                                                                                          convention utilisée entre les points. L’article ne précise pas cette
 Aire précision–rappel           r = rappel                                                                                                                            engagement, rentabilité client
                                                                                          convention.

                                 F1 = 2PR / (P + R)                                       Combine précision et rappel pour chaque classe, puis donne le                PRAGMA · paiements
 F1 macro
                                 F1 macro = (F1positi
 + F1négati
) / 2                   même poids aux deux classes. Plus haut est meilleur.                         récurrents

                                                   2                                                                                                                   SIA · contrôle des probabilités
 Score de Brier                  (1/n) ∑i (pi − yi)                                       Mesure l’erreur des probabilités annoncées. Plus bas est meilleur.
                                                                                                                                                                       [SIA-2]

 Erreur logarithmique                                                                     Pénalise 
ortement une prédiction 
ausse annoncée avec une 
orte             SIA · choix des poids du
                                 −(1/n) ∑i [yi ln pi + (1−yi) ln(1−pi)]
 (log loss)                                                                               certitude. Plus bas est meilleur.                                            mélange [SIA-2]

Pour Brier et l’erreur logarithmique, pi est la probabilité de 
raude annoncée, yi vaut 1 si l’achat est 
rauduleux et 0 sinon. n est le nombre de transactions évaluées.

Un exemple de décision
Sur 2 342 795 achats du contrôle SIA, l’ajout du résumé numérique NVIDIA 
ait passer l’AP de 0,2121 à 0,2455. Au même budget de 2 342 alertes, les champs seuls
trouvent 703 
raudes et la combinaison en trouve 689. À ce budget, les champs seuls trouvent 14 
raudes de plus. [SIA-1]

Sources
• Notes SIA : réunion 2 · Préparation de la réunion 2
• NVIDIA : article et tableau 1 · Blueprint et notebooks
• Revolut : tâches et métriques décrites, §3.2 · Résultats, tableau 2 · scikit-learn : dé
inition de l’AP
• [SIA-1] COMPTE-RENDU.md et scripts/tab
ormer.py. [SIA-2] RAPPORT-FRAUDE.md et scripts/
raud_ensemble.py.
• [SIA-3] scripts/pragmatiq_holdout.py et scripts/pragmatiq_
raud.py. Résultats dans results/pragmatiq_holdout_10000_400_0/.

SIA / Métriques de per
ormance                                                                                                                                                                          2/2
```

