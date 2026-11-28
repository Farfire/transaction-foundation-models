> Original entry page of the meeting-3 dossier (old working folder, Nov 19, 2026), kept as written. Paths are relative to the repo root. `scripts/reports.py` (the PDF generator) was not kept; the PDFs' text is in [dossier-pdf.md](dossier-pdf.md). `pragmatiq-benchmark/` commands are in [its README](../../../pragmatiq-benchmark/README.md).

# SIA · Modèles de fondation pour transactions

**Pour le point du 19 novembre 2026.** Commencer par le [compte rendu PDF](dossier-pdf.md), puis ouvrir les fiches NVIDIA, Revolut, Dynamiq et les ressources selon la discussion. La [liste d’actions](COMPTE-RENDU.md) part des notes brutes des deux réunions.

## Protocole IBM et résultats

- Jeu officiel de cartes synthétiques IBM TabFormer, 24 386 900 lignes et 29 757 fraudes.
- Coupures chronologiques du notebook NVIDIA, 14 mai 2017 puis 12 octobre 2018. Pour le benchmark de référence, entraînement enrichi à 1 M de lignes (24 924 fraudes) et validation/test stratifiés de 100 000 lignes chacun (87/112 fraudes). Graine 42.
- AP = précision moyenne, calculée par `sklearn.metrics.average_precision_score`. Mesurer aussi le ROC-AUC et le nombre de fraudes dans les 100 premières alertes. Les AP de Dynamiq et IBM mesurent des cibles distinctes.
- Les fichiers `results/*.json` contiennent les métriques, les durées et les variantes. Le protocole et les décomptes sont dans `results/tabformer_protocol.json`. Les `.npz` donnent labels, scores et identifiants de lignes pour revérifier l’alignement. Les intervalles d’AP resélectionnent des clients entiers dans le test local et ne mesurent pas l’incertitude d’une nouvelle période.
- Les exemples de données complets sont dans `results/ibm_sample.csv` et `results/pragmatiq_sample.json`. Le schéma observé sous Dynamiq, y compris les clés d’événement par source, est dans `results/pragmatiq_schema.json`.
- Le port exécute le protocole des notebooks 01/02/04/05 sur processeur et Apple Metal. L’extraction utilise le poids officiel, la même taille de vocabulaire et le vecteur du dernier symbole réel de chaque ligne. La démo locale du notebook 03 entraîne la même architecture sur des séquences plus courtes. SIA doit utiliser le conteneur NeMo sur GPU NVIDIA pour la comparaison exacte de l’environnement d’origine.

## Rejouer les expériences locales

Prérequis de la machine utilisée · Python 3.12, `uv`, et `libomp` (bibliothèque de calcul requise par XGBoost sur macOS). Rester dans ce dossier. Laisser les entraînements XGBoost et PyTorch dans des processus distincts sur ce Mac.

```sh
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
mkdir -p data results vendor
git clone https://github.com/NVIDIA-AI-Blueprints/transaction-foundation-model.git vendor/nvidia
git -C vendor/nvidia checkout 04ffa4d3f216b2b6d21bc875ef3c815cbf6b3547
git clone https://github.com/dynamiq-ai/pragmatiq.git vendor/pragmatiq
git -C vendor/pragmatiq checkout eb6928c6b33d3c6010f04a4286aa52426654a78d
uv pip install './vendor/pragmatiq[train]'
bash scripts/download.sh
```

```sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=4

python scripts/tabformer.py prepare
python scripts/tabformer.py baseline

python scripts/nvidia_port.py extract
python scripts/nvidia_port.py fit
python scripts/nvidia_port.py controls
python scripts/nvidia_demo.py
python scripts/nvidia_demo.py --steps 3000 --users 128
python scripts/nvidia_demo.py --steps 3000 --users 128 --masked
python scripts/nvidia_port.py extract --scratch-steps 3000
python scripts/nvidia_port.py fit --scratch-steps 3000
python scripts/nvidia_port.py extract --scratch-steps 3000 --masked
python scripts/nvidia_port.py fit --scratch-steps 3000 --masked

python scripts/tabformer.py extension
python scripts/nvidia_port.py extract --extension
python scripts/holdout_extension.py
python scripts/nvidia_port.py extract --scratch-steps 3000 --extension
python scripts/nvidia_port.py extract --scratch-steps 3000 --extension --masked
python scripts/holdout_extension.py --local-29m

python scripts/temporal.py prepare
python scripts/temporal.py evaluate
python scripts/fraud_head.py

python scripts/masking.py --seed 0
python scripts/nvidia_port.py ablation --seed 0
python scripts/masking.py --seed 1
python scripts/nvidia_port.py ablation --seed 1

python scripts/tabicl_compare.py xgb
HF_HUB_DISABLE_XET=1 python scripts/tabicl_compare.py tabicl --device cpu
```

```sh
export PRAGMATIQ_DEVICE=cpu
pragmatiq quickstart --n-users 2000 --max-steps 80 --out results/pragmatiq_quickstart | tee results/pragmatiq_quickstart.log
python scripts/pragmatiq_holdout.py --users 10000 --steps 400 --seed 0
python scripts/pragmatiq_fraud.py
python scripts/intervals.py
python scripts/reports.py
```

## Essais sur les signaux et leur combinaison

Le [rapport](RAPPORT-FRAUDE.md) explique les signaux, les résultats et les formules. Les commandes ci-dessous utilisent le fichier IBM officiel et les modèles préparés par les essais précédents, notamment `results/supplemental_holdout.npz` pour comparer aux scores de la nuit.

```sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=4
python scripts/fraud_signals.py
python scripts/fraud_ensemble.py
python scripts/fraud_diagnostics.py

git clone https://github.com/mistralai/timestral.git vendor/timestral
git -C vendor/timestral checkout a534bdbd244d64f3d9d743f46c7bf6fc330ed4ff
PYTHONPATH=vendor/timestral/src HF_HUB_DISABLE_XET=1 python scripts/fraud_timestral.py
python scripts/fraud_forecast_comparison.py
```

Les résultats détaillés sont dans `results/fraud_ensemble.json`, `results/fraud_diagnostics.json`, `results/fraud_timestral.json` et `results/fraud_forecast_comparison.json`. Les prévisions Timestral et l’ajustement XGBoost tournent dans deux processus distincts sur macOS.

## Banc d’essai fraude Pragmatiq

Le [dossier Pragmatiq](../../../pragmatiq-benchmark/README.md) contient la génération des mondes synthétiques, les détecteurs entraînés à partir de zéro et les comparaisons avec le test IBM. Les essais IBM restent documentés dans les sections ci-dessus.

## Sources principales

- [IBM TabFormer](https://github.com/IBM/TabFormer) · [NVIDIA, dépôt et notebooks](https://github.com/NVIDIA-AI-Blueprints/transaction-foundation-model/tree/04ffa4d3f216b2b6d21bc875ef3c815cbf6b3547) · [Résultats NVIDIA](https://developer.nvidia.com/blog/build-your-own-transaction-foundation-model-for-financial-intelligence/)
- [Revolut PRAGMA v2](https://arxiv.org/html/2604.08649v2) · [Dynamiq PRAGMATIQ v1.1.0](https://github.com/dynamiq-ai/pragmatiq/tree/eb6928c6b33d3c6010f04a4286aa52426654a78d)
- [Notes brutes du 16 octobre](https://app.notion.com/p/3fb7751c4031803d8911ed3c2cd0b6e8) · [Notes brutes du 28 octobre](https://app.notion.com/p/4077751c4031801eb8bde389adaf2a4f)
