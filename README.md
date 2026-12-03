# Foundation Models for Financial Transaction Fraud Detection

Self-supervised **transaction foundation models** for credit-card fraud detection on IBM TabFormer (24.4M synthetic transactions, 1991–2020). The project starts by reproducing NVIDIA's transaction foundation-model blueprint, then beats it. The best model is a **6.15M-parameter causal transformer**, pretrained by next-event prediction and fine-tuned end to end. It reaches **0.948 ± 0.002 average precision** (3 seeds) on a 2.44M-row chronological test. For comparison, XGBoost on the raw fields gets 0.21, and the best CatBoost with past-only behaviour features gets 0.86.

![Architecture](docs/architecture.svg)

## Problem

Card fraud is rare (0.11% of rows), so a random ranking scores about 0.001 AP. A fraud is often visible only in context: what this card and this merchant did just before. The question: does a model pretrained on raw transaction sequences, with no labels, beat hand-made features and gradient-boosted trees?

## Approach

1. **Tokenise** each transaction into 12 field tokens (amount bucket, MCC, merchant, city, chip / online, time, ...), using NVIDIA's field encoding.
2. **Pretrain** a small sequence model on the customer stream and the merchant stream of past events. The objective is to predict the next event's fields (self-supervised, no labels).
3. **Fine-tune end to end** with an MLP head on the fraud label. The input is 8 earlier events + the target event per stream.
4. **Evaluate chronologically**: train on the past, choose on a later validation period, score once on a fixed future test. The protocol is backed by a leakage audit, a grouped-by-user split and rolling-origin checks.

## Results

Test: every transaction from 2018-10-12 to Feb 2020, **2,442,795 rows, 2,724 frauds** (fixed ids). Chosen on validation only.

| Model | Parameters | Test AP | Frauds in top 2,442 alerts (0.1%) |
|---|---|---|---|
| **Causal transformer, pretrained + end-to-end fine-tuned, 3 seeds** ([09](approaches/09_transformer_vs_gru/README.md)) | 6.15M | **0.948 ± 0.002** | **2,256–2,288** |
| GRU, 40k pretraining steps, end-to-end fine-tuned, 3 seeds ([06](approaches/06_end_to_end_gru/README.md)) | 6.09M | 0.889 (0.886–0.892) | 2,098–2,133 |
| CatBoost, 12 fields + past-only behaviour features, recent rows ([03](approaches/03_trees_xgboost_vs_catboost/README.md)) | | 0.860 | 2,134 |
| Masked-modeling transformer, same size and steps ([09](approaches/09_transformer_vs_gru/README.md)) | 6.15M | 0.848 | 2,031 |
| Frozen GRU history embeddings + XGBoost ([05](approaches/05_gru_history_context/README.md)) | 6.09M | 0.472 | |
| Logistic blend of 8 hand-made and tree detectors ([02](approaches/02_handmade_detectors_blend/README.md)) | | 0.317 | 893 |
| CatBoost, 12 encoded fields ([03](approaches/03_trees_xgboost_vs_catboost/README.md)) | | 0.305 | |
| XGBoost, 12 encoded fields ([02](approaches/02_handmade_detectors_blend/README.md)) | | 0.210 | 715 |
| NVIDIA recipe: 28.95M decoder embedding + XGBoost ([01](approaches/01_nvidia_recipe/README.md)) | 28.95M | 0.2455 (on the 2.34M subset) | |

Caveats: the 3 transformer seeds share one pretrained checkpoint (fine-tuning noise only). The rule "merchant state = Italy" alone scores 0.764 AP on this test (2,573 of the 2,724 frauds), so the dataset rewards a simulator artefact. On unseen customers (grouped-by-user split) the GRU drops to 0.753 AP. TabFormer is synthetic, and its fraud comes in bursts on the same card, which favours sequence models. See [approach 10](approaches/10_evaluation_and_leakage/README.md).

Latest input analysis: [fraud variable audit](meetings/03_2026-11-19_to_2026-12-03/reports/fraud-variables/README.md), with its [exact metrics](meetings/03_2026-11-19_to_2026-12-03/reports/fraud-variables/metrics.json) and [reproduction script](scripts/r4_fraud_variables.py). Its frozen-checkpoint perturbations are diagnostic on a weighted sample; full-test scores use the archived predictions.

Every experiment is indexed in [EXPERIMENTS.md](EXPERIMENTS.md); every score with its script is in [RESULTS.md](RESULTS.md).

## Presentations

- [SIA project presentation (Dec 3)](SIA_presentation.pdf)
- [Results-focused presentation (Dec 3)](meetings/03_2026-11-19_to_2026-12-03/reports/presentation_2026-12-03/report_2026-12-03.pdf)

## Reproduce

Python 3.12. Data, weights and third-party code are downloaded locally and never committed. GPU training ran on Google Colab (L4 / T4).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
git clone https://github.com/NVIDIA-AI-Blueprints/transaction-foundation-model.git vendor/nvidia
git -C vendor/nvidia checkout 04ffa4d3f216b2b6d21bc875ef3c815cbf6b3547
bash scripts/download.sh                      # IBM TabFormer + NVIDIA weights, checksum-verified
python scripts/tabformer.py prepare           # fixed chronological splits
python scripts/r3_history.py --big            # past-only customer / merchant histories
python scripts/r3_colab_export.py             # data/colab/ibm_events.npz for the GPU run
```

On a GPU (Colab), pretrain and fine-tune the best model (plan `name:hidden:steps:layers:d:arch`; `hidden` is unused by the transformer), then the 40k-step GRU:

```bash
python scripts/r3_colab_train.py --data data/colab/ibm_events.npz --baseline data/r3_fm/gru.pt --work out/tf \
    --no-baseline --split recent --old-frac 0.05 --plans tcausal:0:20000:4:256:causal
python scripts/r3_colab_train.py --data data/colab/ibm_events.npz --baseline data/r3_fm/gru.pt --work out/gru \
    --no-baseline --split recent --old-frac 0.05 --plans h512r:512:40000
```

Runs are resumable (each stage is skipped when its output exists). Point `COLAB_DRIVE_DIR` at the synced output folder, then collect the scores with `python scripts/r4_collect.py`. Each approach README lists its scripts and result files.

## Repository layout

```
approaches/NN_<name>/README.md   one folder per approach, in chronological order
meetings/NN_<start>_to_<end>/    one folder per period between supervisor meetings, with weekly agent reports
scripts/                         all experiment code (flat, shared imports; prefixes: nvidia_, fraud_, r3_, r4_)
pragmatiq-benchmark/             benchmark on the PRAGMATIQ synthetic simulator
tools/timestral_playground/      browser demo of zero-shot Timestral-5M forecasts
results/                         small JSON / Markdown results and figures (r3 = Nov 20–26, r4 = Nov 26–28)
docs/                            architecture diagram and its generator
EXPERIMENTS.md                   one-table index of all approaches
RESULTS.md                       full results log, every score with its script
AGENTS.md                        maintenance rules (CLAUDE.md points to it)
```

## License

MIT for this repository's code ([LICENSE](LICENSE)). `scripts/nvidia_port.py` adapts parts of NVIDIA's blueprint under Apache-2.0 ([NOTICE](NOTICE), [LICENSE-NVIDIA](LICENSE-NVIDIA)).
