# Ce qu’on devait faire pour SIA

Les deux réunions partaient d’une question simple. **Peut-on mieux repérer les fraudes en regardant ce que le compte et la carte ont fait avant l’achat ?** L’équipe a choisi de commencer avec IBM TabFormer, un fichier de paiements fictifs.

## Ce qu’il fallait faire et ce qui a été fait

1. **Faire tourner la méthode NVIDIA sur IBM.** J’ai utilisé le modèle publié pour résumer chaque achat en nombres. J’ai comparé trois façons de repérer les fraudes avec XGBoost (une méthode qui combine de petites règles). Sur 100 000 achats, les champs habituels donnent 0,0627 d’AP, le résumé seul donne 0,0124 et les deux ensemble donnent 0,1223. NVIDIA publie 0,1755 pour sa combinaison. Le calcul local utilise le Mac et son logiciel. [Résultats NVIDIA](https://developer.nvidia.com/blog/build-your-own-transaction-foundation-model-for-financial-intelligence/)
2. **Donner les mêmes informations aux deux méthodes.** J’ai préparé les champs de la même manière (par exemple, des tranches de montant) pour XGBoost seul et pour la combinaison. Sur 2 342 795 achats, les champs seuls trouvent 703 fraudes parmi 2 342 alertes. En ajoutant le résumé NVIDIA, on en trouve 689. Le classement de toutes les fraudes s’améliore quand même de 0,2121 à 0,2455 d’AP. Le résultat dépend du nombre d’alertes qu’on ouvre.
3. **Essayer le masquage.** J’ai entraîné deux modèles de la même taille. L’un apprend à deviner le prochain morceau d’information. L’autre apprend à retrouver des informations cachées. Sur le grand test, le second trouve 491 fraudes parmi 2 342 alertes, contre 401 pour le premier. L’écart d’AP est petit (0,1146 contre 0,1109) et l’incertitude autour de l’écart est assez grande pour inclure zéro.
4. **Essayer l’heure et un autre détecteur.** J’ai ajouté l’heure dans son cycle, la semaine, l’année et le temps depuis l’achat précédent. Sur le petit test de 100 000 achats, cet essai passe de 0,0627 à 0,0409 d’AP. CatBoost (un autre programme à base de petites règles) obtient 0,0144 avec les champs bruts dans cet essai.
5. **Essayer un modèle de tables plus récent.** TabICLv2 reçoit des exemples de lignes annotées pour apprendre quels nouveaux achats signaler. Sur 4 096 exemples donnés aux deux méthodes, il obtient 0,0095 d’AP, contre 0,0127 pour XGBoost.
6. **Comprendre et essayer la méthode inspirée de Revolut.** Les données d’origine de Revolut sont internes. J’ai utilisé le simulateur public PRAGMATIQ. En défaut de crédit, le résumé du compte donne 0,0415 d’AP et les comptages simples donnent 0,0242, avec un écart incertain. Sur la fraude du simulateur, les champs de l’achat donnent 0,9554 et l’ajout du résumé donne 0,9057. Ces résultats dépendent des règles du simulateur et de son échantillon.
7. **Documenter les données.** Les PDF donnent les champs, cinq exemples par jeu et les liens vers les outils. Chez IBM, `Merchant Name` est un identifiant de commerçant. Il manque le nom des personnes et le destinataire d’un virement.

## Lire les nombres

- **Précision** = fraudes trouvées ÷ alertes ouvertes.
- **Rappel** = fraudes trouvées ÷ fraudes présentes.
- **AP** = somme, à chaque baisse du seuil d’alerte, de l’augmentation du rappel multipliée par la précision à ce seuil. Un seuil est la note à partir de laquelle on ouvre une alerte.

Pour les essais qui séparent la réputation du commerçant, l’heure et les achats en rafale, lire le [rapport des nouveaux essais](RAPPORT-FRAUDE.md).

[Notes originales du 16 octobre](https://app.notion.com/p/3fb7751c4031803d8911ed3c2cd0b6e8) · [Notes originales du 28 octobre](https://app.notion.com/p/4077751c4031801eb8bde389adaf2a4f) · [PDF de la nuit](dossier-pdf.md)
