# NVIDIA sur IBM TabFormer

Explication pas à pas de la recette NVIDIA, rédigée le 19 novembre 2026 pour la réunion 3 (original : `output/NVIDIA sur IBM TabFormer.docx` et son export PDF `NVIDIA s method.pdf`, non versionnés). Les liens du document sont listés à la fin.

## Le parcours en cinq étapes

1. Ligne IBM TabFormer → 2. 12 tokens → 3. Embedding de 512 nombres → 4. PCA vers 64 nombres → 5. Score de fraude avec XGBoost

## 1. Qu’est-ce qu’il y a dans une ligne IBM TabFormer

Une ligne représente un paiement par carte. Elle contient notamment le client, la carte, la date et l’heure, le montant, le commerçant, son secteur d’activité et son emplacement. La colonne Is Fraud? indique si le paiement est frauduleux. Elle sert de réponse correcte pour entraîner XGBoost à l’étape 5. Article NVIDIA

## 2. Comment NVIDIA transforme-t-il une ligne en tokens

Un token est ici un code qui représente une valeur. NVIDIA transforme chaque achat en 12 tokens, dans cet ordre.

AMT → MERCH → CAT → MCC → HOUR → DOW → MONTH → CARD → CHIP → ZIP3 → STATE → CUST

AMT représente une tranche de montant. Dans l’exemple NVIDIA, un paiement de 0,50 $ donne AMT_0, la tranche de 0 à 10 $.

MERCH représente le commerçant par un code. CAT indique sa grande famille d’activité, comme le commerce de détail. MCC (Merchant Category Code) indique son type d’activité précis. NVIDIA déduit CAT de MCC.

HOUR, DOW (Day of Week) et MONTH représentent l’heure, le jour de la semaine et le mois. DOW_4 signifie vendredi, car lundi vaut 0.

CARD représente le numéro de la carte dans le jeu de données. CHIP représente le mode de paiement, par exemple en ligne ou avec la puce.

ZIP3 garde les trois premiers chiffres du code postal du commerçant. 10027 donne ZIP3_100. STATE indique son État.

CUST (Customer ID) représente l’identifiant du client. User = 42 donne CUST_42.

Dans la notation AMT_x … CUST_x, x est un emplacement pour la valeur propre à chaque champ, comme 0 dans AMT_0 et 42 dans CUST_42. Notebook NVIDIA 02 · Code du tokenizer NVIDIA

## 3. Que reçoit le modèle NVIDIA et comment produit-il l’embedding

Pendant le préentraînement, il reçoit jusqu’à 315 achats par séquence, dans l’ordre chronologique, pour le même client et la même carte. <bos> marque le début, <sep> sépare deux achats et <eos> marque la fin. Une séquence pleine contient 315 × 12 + 314 + 2 = 4 096 tokens. Notebook NVIDIA 02

Que prédit-il ? NVIDIA écrit « to predict the next token given every previous token ». Après STATE, la cible est CUST du même achat. Entre deux achats, après CUST, la cible est <sep>. Puis, après <sep>, la cible est AMT du prochain achat. Le modèle apprend ainsi à prédire un token à chaque position. Article NVIDIA · Code des cibles

Comment calcule-t-on la loss ? Pour chaque cible, la loss (pénalité d’entraînement) vaut −ln(p), où p est la probabilité donnée au vrai token suivant. Si le modèle lui donne 80 %, la pénalité vaut 0,22. S’il lui donne 10 %, elle vaut 2,30. Le calcul combine les pénalités des cibles valides et ignore <pad> (les tokens de remplissage). C’est l’entropie croisée masquée. Configuration NVIDIA · Code de la loss

D’où vient le modèle préentraîné ? NVIDIA a entraîné un modèle de type Llama (une architecture de réseau neuronal conçue pour traiter des séquences) sur les transactions IBM. NVIDIA publie les poids (les valeurs apprises pendant l’entraînement) dans son dépôt, via git lfs pull. Le dépôt indique environ 3 000 étapes d’entraînement sur huit GPU A100 (des processeurs spécialisés). README NVIDIA

Pour produire l’embedding, le notebook 04 donne un seul achat par séquence. Il envoie <bos>, les 12 tokens de l’achat, puis <eos>. Il récupère à la position <eos> l’état caché (les 512 valeurs internes calculées par la dernière couche du réseau). Ces 512 valeurs forment l’embedding de l’achat. Elles peuvent représenter des liens appris entre le montant, l’heure et le type de commerçant. L’historique a servi au préentraînement. Pour cet achat précis, le notebook 04 fournit uniquement les champs de l’achat lui-même. Notebook NVIDIA 04 · Code de l’encodage par ligne

## 4. Pourquoi passer de 512 à 64 nombres avec une PCA

La PCA (analyse en composantes principales) construit 64 combinaisons des 512 valeurs pour conserver autant que possible les différences entre les embeddings. NVIDIA apprend ces combinaisons sur les achats d’entraînement, puis applique la même transformation aux achats de validation et de test. Selon NVIDIA, les 64 valeurs conservent environ 78 % de la variation des embeddings d’origine. Notebook NVIDIA 05 · Article NVIDIA

## 5. Comment XGBoost détecte-t-il la fraude

XGBoost combine plusieurs arbres de décision (des séries de questions sur les valeurs de l’achat) pour produire un score de fraude. Dans la version combinée, NVIDIA lui donne 13 variables issues du tableau + les 64 valeurs de l’embedding réduit, soit 77 valeurs par achat. XGBoost apprend à partir de la colonne Is Fraud?. Notebook NVIDIA 05

Sur le même test de 100 000 achats, NVIDIA rapporte une AP (Average Precision, une mesure de la capacité à classer les fraudes en tête) de 0,1238 pour les variables du tableau seules, 0,0123 pour les embeddings seuls et 0,1755 pour la combinaison. Dans ce test, l’embedding était surtout utile en complément des variables du tableau. Résultats publiés par NVIDIA

## Liens cités dans le document

- https://developer.nvidia.com/blog/build-your-own-transaction-foundation-model-for-financial-intelligence/
- https://github.com/NVIDIA-AI-Blueprints/transaction-foundation-model/blob/04ffa4d3f216b2b6d21bc875ef3c815cbf6b3547/02_seq_preproc_tokenization.ipynb
- https://github.com/NVIDIA-AI-Blueprints/transaction-foundation-model/blob/04ffa4d3f216b2b6d21bc875ef3c815cbf6b3547/04_inference_embedding_extraction.ipynb
- https://github.com/NVIDIA-AI-Blueprints/transaction-foundation-model/blob/04ffa4d3f216b2b6d21bc875ef3c815cbf6b3547/05_xgboost_fraud_detection.ipynb
- https://github.com/NVIDIA-AI-Blueprints/transaction-foundation-model/blob/04ffa4d3f216b2b6d21bc875ef3c815cbf6b3547/README.md#quickstart
- https://github.com/NVIDIA-AI-Blueprints/transaction-foundation-model/blob/04ffa4d3f216b2b6d21bc875ef3c815cbf6b3547/configs/pretrain_financial_decoder.yaml#L119-L121
- https://github.com/NVIDIA-AI-Blueprints/transaction-foundation-model/blob/04ffa4d3f216b2b6d21bc875ef3c815cbf6b3547/src/clm_data.py#L19-L29
- https://github.com/NVIDIA-AI-Blueprints/transaction-foundation-model/blob/04ffa4d3f216b2b6d21bc875ef3c815cbf6b3547/src/tokenizer/financial_pipeline.py
- https://github.com/NVIDIA-AI-Blueprints/transaction-foundation-model/blob/04ffa4d3f216b2b6d21bc875ef3c815cbf6b3547/src/tokenizer/pipeline.py#L268-L277
- https://github.com/NVIDIA-NeMo/Automodel/blob/main/nemo_automodel/components/loss/masked_ce.py#L83-L101
