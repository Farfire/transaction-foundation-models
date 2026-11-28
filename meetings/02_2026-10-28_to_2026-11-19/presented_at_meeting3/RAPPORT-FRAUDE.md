# Détection de fraude sur IBM TabFormer

**La combinaison apprise a trouvé 893 fraudes parmi 2 442 alertes. XGBoost seul en a trouvé 715 avec le même budget.** Les deux méthodes ont vu les mêmes 2 442 795 achats de test, dont 2 724 fraudes. L’AP passe de 0,2104 à 0,3168. La combinaison avait été choisie sur une période antérieure au test.

Pour savoir ce qui a été fait pendant la nuit, lire le [compte rendu en mots simples](COMPTE-RENDU.md). Le présent rapport couvre les nouveaux essais.

## Les 15 champs du fichier IBM

- **Compte et carte** — `User` est l’identifiant du client. `Card` identifie une de ses cartes. Les essais regroupent les cartes d’un client et appellent ce groupe « compte ».
- **Quand** — `Year`, `Month`, `Day` et `Time` donnent l’année, le mois, le jour et l’heure à la minute près.
- **Quoi** — `Amount` est le montant. `Use Chip` indique le mode de paiement (en ligne, puce ou piste magnétique).
- **Où** — `Merchant Name` est un identifiant numérique du commerçant. `Merchant City`, `Merchant State` et `Zip` donnent la ville, l’État et le code postal lorsqu’ils sont disponibles. `MCC` est un numéro qui indique le type de commerce.
- **Ce qu’on sait après coup** — `Is Fraud?` dit si le fichier marque l’achat comme frauduleux. `Errors?` contient une éventuelle erreur de paiement. Les deux sont exclus des entrées de l’achat à noter. Les fraudes passées servent seulement à construire l’historique et à apprendre.

Par exemple, le fichier contient un paiement en ligne de **287,13 $**, le **15 novembre 2015 à 12 h 55**, pour le client **0**, carte **0**, chez le commerçant **-8194607650924472520**. Le champ `MCC` vaut **3001** et `Is Fraud?` vaut **Yes**. Il s’agit de données fictives. Les identités civiles et les destinataires de virements sont absents. [Dépôt IBM](https://github.com/IBM/TabFormer)

## Chaque méthode a son propre score

Pour chaque ligne, les deux nombres indiquent **l’AP et le nombre de fraudes parmi les 2 442 achats les mieux signalés**.

- **Commerçant — 0,0059 et 117.** Compter les fraudes historiques de ce commerçant et rapprocher le résultat du taux général quand il y a peu d’achats connus.
- **Heure — 0,0011 et 2.** Compter les fraudes historiques à la même heure de la semaine pour tester si certains créneaux sont plus risqués.
- **Écart de volume — 0,0016 et 3.** Comparer le nombre d’achats du compte dans la dernière heure aux quatre mêmes créneaux des semaines précédentes.
- **Achats en rafale — 0,0032 et 27.** Apprendre à combiner les nombres d’achats sur une heure, un jour et une semaine, pour le compte et pour sa carte.
- **Habitudes de dépense — 0,0236 et 134.** Chercher si le montant est inhabituel ou si le commerçant est nouveau pour ce compte.
- **XGBoost, 12 champs — 0,2104 et 715.** Apprendre une série de petites règles sur les renseignements de l’achat, avec la préparation des champs de NVIDIA.
- **XGBoost, champs et historique — 0,1010 et 403.** Donner au même type de programme l’achat et tous les renseignements historiques. Ce réglage utilise des règles plus nombreuses que la référence à 12 champs. Cette comparaison porte sur les deux recettes complètes.
- **CatBoost, champs et historique — 0,1694 et 543.** Donner les mêmes renseignements à un autre programme qui assemble des règles de décision autrement.

Le premier score de commerçant se calcule avec `F` fraudes anciennes, `N` achats anciens et `p₀` comme fréquence générale calculée à l’époque.

\[
p_{\text{commerçant}}=\frac{F+500p_0}{N+500}.
\]

Un commerçant jamais vu reçoit donc la fréquence générale. Les historiques utilisent des achats vieux d’au moins 30 jours. C’est une hypothèse de délai de confirmation. IBM fournit le résultat de fraude mais aucune date de confirmation. Les historiques de fraude s’arrêtent au 14 mai 2017. Le nombre d’achats effectués, lui, se met à jour dès que ces achats sont passés. Les achats à la même minute sont traités comme simultanés.

## Comment les scores ont été combinés

- **Moyenne des cinq petits détecteurs** → 0,0271 et 147. Chaque signal reçoit le même poids.
- **Moyenne des huit détecteurs** → 0,1941 et 578. On ajoute les trois programmes à base de règles, toujours à poids égal.
- **Moyenne pondérée** → 0,2186 et 628. Un calcul apprend les poids sur des mois antérieurs. Il attribue environ 51 % au XGBoost des champs préparés et 49 % à CatBoost.
- **Moyenne des rangs** → 0,0242 et 132. On demande si l’achat est très haut dans la liste de chaque détecteur, puis on fait la moyenne de ces positions. Le rang de référence est estimé sur une période passée.
- **Combinaison apprise** → **0,3168 et 893**. Une régression logistique (une addition de signaux pondérés suivie d’une conversion entre 0 et 1) apprend quels avis se complètent. Elle peut donner un poids négatif quand le score d’un détecteur apporte une information différente en présence des autres.

Pour une moyenne pondérée, \(p=\sum_j w_j p_j\), avec \(w_j\geq 0\) et \(\sum_j w_j=1\). J’ai choisi les poids en minimisant l’erreur logarithmique sur une période passée. Elle pénalise fortement les prédictions très sûres et fausses.

\[
L=-\frac{1}{n}\sum_i \left[y_i\ln(p_i)+(1-y_i)\ln(1-p_i)\right].
\]

Le meilleur mélange ramène chaque probabilité individuelle \(p_j\) à un nombre centré sur zéro. Il additionne ces nombres et les reconvertit en probabilité \(\hat p\).

\[
z=b+\sum_j w_j\ln\left(\frac{p_j}{1-p_j}\right),
\qquad
\hat p=\frac{1}{1+e^{-z}}.
\]

Le test contient environ **0,112 % de fraudes**. Même un risque estimé à 1 % est donc élevé à cette échelle. Les probabilités restent approximatives. Dans le groupe où le modèle annonce en moyenne **16,2 %**, le fichier contient **13,5 %** de fraudes. Les alertes ont été comparées en prenant les mêmes tailles de liste pour toutes les méthodes.

**Ce qui apporte quelque chose.** Avec les trois programmes à base de règles seulement, la combinaison trouve 687 fraudes. En retirant le signal commerçant du mélange complet et en réapprenant les poids, elle en trouve 743. En retirant ensemble les deux scores centrés sur le volume, elle en trouve 894 et l’AP passe à 0,3195. C’est une vérification effectuée après le résultat principal. Les modèles qui ont déjà reçu les champs historiques conservent les comptes de volume. Le test ne justifie donc pas de choisir un autre mélange à partir de cette seule différence.

Sur exactement les **2 342 795 achats** du contrôle de la nuit, l’ancienne combinaison avec le modèle NVIDIA donne **0,2455** et **689 fraudes parmi 2 342 alertes**. La nouvelle donne **0,3139** et **851** sur ces mêmes achats. Sur le test complet, l’écart d’AP entre le mélange retenu et XGBoost seul est de **+0,1064**. En refaisant le calcul sur 250 tirages de semaines entières du même test, l’écart va de **+0,0856 à +0,1324** dans 95 % de l’intervalle estimé. Cela mesure l’incertitude sur ce jeu et cette période.

## Timestral sur 128 comptes

J’ai utilisé Timestral-5M pour prévoir le nombre d’achats heure par heure. Chaque semaine, le modèle reçoit les huit semaines précédentes. Une règle simple fait la moyenne des quatre semaines précédentes à la même heure. Pour noter un achat, j’utilise le nombre observé depuis le début de l’heure, l’achat actuel et le nombre attendu au même moment de l’heure.

- **Prévoir le nombre d’achats.** Toutes heures confondues, l’erreur moyenne est de **0,1277 achat** pour Timestral et **0,1714** pour la règle simple. Parmi les heures avec au moins un achat, Timestral monte à **0,9185** et la règle simple donne **0,7582**. La plupart des heures sont vides.
- **Détecter les fraudes.** L’écart Timestral seul donne **0,0011 d’AP** et celui de la règle simple **0,0012**. Aucun des deux ne trouve de fraude parmi 232 alertes. En ajoutant chacun des écarts à XGBoost, les trois essais font **0,0471 d’AP et 34 fraudes parmi 232 alertes**. Ce test utilise les mêmes 232 918 achats de ces 128 comptes, dont 149 fraudes. [Code officiel Timestral](https://github.com/mistralai/timestral)

## Les formules des mesures

Prends les \(k\) achats les mieux classés. Si \(y_i=1\), l’achat \(i\) est marqué comme fraude. Sinon \(y_i=0\). Si le test a \(F\) fraudes au total,

\[
\text{Précision}(k)=\frac{\sum_{i=1}^k y_i}{k},
\qquad
\text{Rappel}(k)=\frac{\sum_{i=1}^k y_i}{F}.
\]

Ici, pour le mélange, **893 ÷ 2 442 = 36,6 %** de précision et **893 ÷ 2 724 = 32,8 %** de rappel. L’AP (précision moyenne) résume le classement à tous les seuils. Un seuil est la note minimale pour déclencher une alerte. Quand on baisse le seuil au niveau \(j\), \(P_j\) est la précision et \(R_j\) le rappel. Tous les achats à la même note entrent au même seuil.

\[
\mathrm{AP}=\sum_j (R_j-R_{j-1})P_j.
\]

Pour les achats prévus par heure, l’erreur absolue moyenne est \(\frac1n\sum_i |N_i-\hat N_i|\), avec \(N_i\) achats observés et \(\hat N_i\) achats prévus. Les fichiers chiffrés incluent aussi l’erreur de Brier, l’écart quadratique moyen entre probabilité et résultat, \(\frac1n\sum_i(\hat p_i-y_i)^2\). Une valeur plus petite indique des probabilités plus proches des résultats.

## Outils et méthode

- **Polars 2.1.0**, **PyArrow 26.0.1**, **NumPy 2.5.5** et **pandas 2.3.3** préparent les achats, les comptages et les fichiers.
- **scikit-learn 1.8.0** fournit les règles des détecteurs spécialisés (`HistGradientBoostingClassifier`), l’apprentissage du mélange (`LogisticRegression`) et les mesures.
- **XGBoost 3.4.1** et **CatBoost 1.2.10** apprennent les trois grands détecteurs. **SciPy 1.18.1** calcule les poids de la moyenne.
- **Timestral 1.0.0**, **PyTorch 2.15.0** et les poids `mistralai/Timestral-5M` servent pour la prévision. Leur version précise est enregistrée dans le [fichier de résultats](../../../results/fraud_timestral.json).
- Une période ancienne sert à apprendre. Quatre périodes successives servent à arrêter les grands modèles, ajuster leurs probabilités, apprendre les poids et choisir la méthode. Le test va d’octobre 2018 à février 2020. Il sert à mesurer le résultat final. Le budget est appliqué à l’ensemble de la période de test.

Les travaux consultés utilisent déjà les comptes d’achats sur des fenêtres courtes et longues. Ils insistent sur la date à laquelle chaque information devient disponible et sur des essais qui respectent l’ordre des achats. Ils donnent une raison de tester cette idée, avec des résultats qui varient selon les données. [APATE](https://www.eliassi.org/papers/vanvlasselaer_dss2015.pdf) · [Dal Pozzolo et al.](https://dalpozz.github.io/static/pdf/TNNLS_2017.pdf) · [CardSim](https://www.federalreserve.gov/econres/feds/files/2025017pap.pdf) · [Ajustement des probabilités dans scikit-learn](https://scikit-learn.org/stable/modules/calibration.html)

[Commandes pour rejouer les essais](README-dossier.md) · [Résultats détaillés](../../../results/fraud_ensemble.json) · [Vérification des signaux et probabilités](../../../results/fraud_diagnostics.json)
