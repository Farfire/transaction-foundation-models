# Results log: every experiment, in date order

Log of every scored experiment (Nov 18 – Nov 28, 2026). Append new rows at the bottom of the matching section; never rewrite old rows (see [`AGENTS.md`](AGENTS.md)). The per-approach summaries live in [`approaches/`](approaches/) and the index in [`EXPERIMENTS.md`](EXPERIMENTS.md).

Best result so far: **causal transformer, end-to-end fine-tuned: 0.946 AP on the 2.44M test** (Nov 27, 1 seed).

# How to read this file

**Dataset.** Unless stated otherwise, **IBM TabFormer**: 24.4M synthetic credit-card transactions, 1991–2020, 29,757 frauds.

**Test sets.** The test sets never change.

| Name | Rows | Frauds | Period | Id digest |
|---|---|---|---|---|
| **100k** | 100,000 | 112 | Oct 2018 – Feb 2020 (sample) | `6f4c13c9765df4b3` |
| **2.44M** | 2,442,795 | 2,724 | every transaction from 2018-10-12 to Feb 2020 (includes the 100k) | `aaa9fb34a6a63301` |
| 2.34M | 2,342,795 | 2,612 | the 2.44M minus the 100k | `7d4b69f1d8161caf` |

The 2.44M test spans **2 calendar years**: Oct–Dec 2018 (382k rows, 637 frauds) and 2019 (1.72M rows, 2,087 frauds). Jan–Feb 2020 has no frauds.

**Protocols.** These set how training and validation rows are chosen.

| Protocol | Training rows | Validation rows | Used from |
|---|---|---|---|
| **NVIDIA** (official notebook cut dates) | 1M sample before 2017-05-14, enriched to 2.5% fraud | 100k (87 frauds) from 2017-05-14 to 2018-10-12 | Nov 18 |
| **Pilot** | 35k (872 frauds) | 25k (22 frauds) | Nov 20 |
| **Trees** | 1M | 500k (415 frauds) | Nov 20 |
| **Recent** | all rows to 2018-02 plus a fraction of the 1M old sample (5% is best) | 2018-03 to 2018-10 (1.06M rows, 1,526 frauds) | Nov 25 |
| **Grouped by user** (`group:5:0`) | users never in test | separate users | Nov 26 |
| **Rolling-origin** (`rolling:T`) | 10 months before test year T | 2 months | Nov 26 |

**Metrics.**
- **AP** = average precision (main metric). Fraud is about 0.11% of rows, so random AP ≈ 0.001.
- **Top 100** = frauds among the 100 highest scores on the 100k test.
- **Top 2,442** = frauds among the 2,442 highest scores on the 2.44M test (an alert budget of 0.1%).

**Heads.**
- "XGB / Cat" = XGBoost / CatBoost classifier fed with the 12 NVIDIA-encoded transaction fields plus model embeddings, PCA-reduced to 64 dimensions.
- "Fine-tuned" = the whole network trained end to end with an MLP head on the fraud label.

**Model names.**
- `h512` = GRU with hidden size 512.
- `L2` = 2 layers.
- `d256` = token embedding size 256.

**Caveat on Nov 18–20 numbers.** These were explored on the same test sets, so treat them as indicative.

# Nov 18, 2026: local port of the NVIDIA recipe, signals and blends (Mac)

Summaries: [approaches/01](approaches/01_nvidia_recipe/README.md), [approaches/02](approaches/02_handmade_detectors_blend/README.md).

| Experiment | Architecture / method | Data | Score | Script |
|---|---|---|---|---|
| NVIDIA recipe, local | NVIDIA's published 28.95M-parameter Llama-style decoder (8 layers, hidden 512); embedding of one purchase + XGB | NVIDIA protocol, 100k | fields 0.063, embedding 0.012, both **0.122** AP (NVIDIA publishes 0.1755 on its own unpublished rows) | [nvidia_port.py](scripts/nvidia_port.py), [tabformer.py](scripts/tabformer.py) |
| Same fields for both | XGB on NVIDIA-encoded fields, with and without the NVIDIA embedding | NVIDIA protocol, 2.34M | fields 0.212 (703 / 2,342), + embedding **0.2455** (689) | [nvidia_port.py](scripts/nvidia_port.py) |
| Masked vs next-token, small scratch models | two equal-size small transformers, 3,000 steps; masked modeling vs next-token prediction; embedding + XGB | NVIDIA protocol, 2.34M | masked 0.115 (491), next-token 0.111 (401); gap within noise | [masking.py](scripts/masking.py), [nvidia_demo.py](scripts/nvidia_demo.py) |
| Time features | add hour / weekday / time since previous purchase to XGB | 100k | 0.063 → 0.041 (worse); CatBoost raw 0.014 | [temporal.py](scripts/temporal.py), [fraud_head.py](scripts/fraud_head.py) |
| TabICLv2 | in-context learning foundation model for tables, 4,096 example rows | 100k (unclear) | 0.0095 vs XGB 0.0127 on the same rows | [tabicl_compare.py](scripts/tabicl_compare.py) |
| Hand-made detectors | merchant fraud rate, hour of week, volume gap, bursts, spending habits | NVIDIA protocol, 2.44M | 0.001–0.024 each | [fraud_signals.py](scripts/fraud_signals.py) |
| XGB / Cat with history | XGB 12 fields 0.210; + history 0.101; CatBoost + history 0.169 | 2.44M | see left | [fraud_ensemble.py](scripts/fraud_ensemble.py) |
| **Learned blend of 8 detectors** | logistic regression on the 8 detectors' scores, weights fit on earlier months | 2.44M | **0.3168** (893 / 2,442) | [fraud_ensemble.py](scripts/fraud_ensemble.py), `results/fraud_ensemble.json` |
| Timestral-5M hourly counts | pretrained time-series forecaster predicts hourly purchase counts; gap = fraud score | 128 accounts, 232,918 purchases | AP 0.0011 (rule 0.0012); no signal | [fraud_timestral.py](scripts/fraud_timestral.py) |
| PRAGMATIQ simulator | Revolut-style account summary on a public simulator | simulator | default 0.042 AP; simulator fraud 0.955 | [pragmatiq_holdout.py](scripts/pragmatiq_holdout.py), [pragmatiq_fraud.py](scripts/pragmatiq_fraud.py) |

# Nov 19, 2026: PRAGMATIQ synthetic benchmark

Source: [pragmatiq-benchmark/README.md](pragmatiq-benchmark/README.md).

| Experiment | Architecture / method | Data | Score | Script |
|---|---|---|---|---|
| Detectors from scratch | XGB / CatBoost / neural net / rank blend, fields + account history | synthetic worlds, 100k draw (112 frauds) | XGB 0.991, Cat 0.985, NN 0.968 (task too easy) | [benchmark.py](pragmatiq-benchmark/benchmark.py), [neural.py](pragmatiq-benchmark/neural.py) |
| First-fraud audit | score only each client's first fraud | same | full XGB 0.983; behaviour-only 0.609 → 0.042 | [audit.py](pragmatiq-benchmark/audit.py) |

# Nov 20, 2026: small foundation models, trees, history (Mac)

Summaries: [approaches/03](approaches/03_trees_xgboost_vs_catboost/README.md), [04](approaches/04_small_foundation_models/README.md), [05](approaches/05_gru_history_context/README.md); raw tables in [results/r3/summary.md](results/r3/summary.md).

## Pretraining objectives

Setup:
- Small transformer, d 256, 4 blocks, 6.15M parameters.
- Pretrained 1,200 steps × 64 windows of 17 events.
- Embedding + XGB / Cat, pilot protocol, 100k test.

| Experiment | Architecture / method | Score (XGB / Cat) | Script |
|---|---|---|---|
| Causal | Llama-like decoder (RMSNorm, RoPE, GQA, SwiGLU), next-token prediction | 0.073 / 0.161 | [r3_fm.py](scripts/r3_fm.py) `pretrain causal` |
| Field masking | bidirectional encoder, 15% of tokens hidden and predicted | 0.249 / 0.109 | `pretrain mlm_field` |
| Event masking | bidirectional, 10% of whole transactions hidden | **0.287** / 0.189 | `pretrain mlm_event` |
| PRAGMA steps | typed tokens 0.184 / 0.060; + PRAGMA masking 0.193 / 0.195; + relative time 0.103 / 0.175; + hierarchy 0.175 / 0.003 | see left | `pretrain typed / pragma_*` |
| Gemma-4-inspired | 3 of 4 layers local attention (26-token window), last layer global | **0.316** / 0.310 | `pretrain gemma_local` |
| LFM2-inspired | attention in 2 blocks replaced by gated short convolutions (k 3), 6.29M | 0.240 / 0.170 | `pretrain lfm_conv` |
| CoLES | contrastive GRU, 6.09M | 0.134 / 0.177; 2.44M 0.154 / 0.191 | `pretrain coles` |

## Adapting the causal model

Embedding only, 100k test.

| Method | Causal | PRAGMA-masked | Script |
|---|---|---|---|
| frozen + logistic | 0.027 | 0.051 | [r3_adapt.py](scripts/r3_adapt.py) |
| linear SVM | 0.032 | 0.114 | |
| RBF SVM | 0.006 | 0.139 | |
| LoRA r8 | 0.144 | 0.213 | |
| full fine-tuning | **0.252** | not run | |

## Trees (XGBoost vs CatBoost)

Trees protocol, AP on 100k / 2.44M. Script: [r3_trees.py](scripts/r3_trees.py).

| Model | Score |
|---|---|
| XGB raw fields | 0.108 / 0.124 |
| **CatBoost 12 encoded fields, native categories** | 0.211 / **0.305** |
| XGB + history without fraud rates | 0.283 / 0.229 |
| Rank blend of the two best | 0.252 / 0.303 (992 / 2,442) |

A reported CatBoost AP of ≈0.35 (external protocol):
- Not reproduced on the chronological split. A random split gives CatBoost 0.842, which is temporal leakage.
- Script: [r3_catboost_hypotheses.py](scripts/r3_catboost_hypotheses.py).

## History context, GRU vs NVIDIA

Setup:
- 6.09M-parameter GRU: 2 layers, hidden 512, one transaction per step, next-event pretraining 1,200 steps.
- Customer + merchant embeddings + 12 fields, fed to XGB.
- Pilot protocol.

| Experiment | Score (100k / 2.44M) | Script |
|---|---|---|
| NVIDIA 28.95M decoder, customer + merchant L=8 | 0.312 / not measured | [r3_extract.py](scripts/r3_extract.py), [r3_seq_eval.py](scripts/r3_seq_eval.py) |
| GRU L=0 (no history) | 0.050 / 0.045 | [r3_fm.py](scripts/r3_fm.py), [r3_history.py](scripts/r3_history.py) |
| **GRU L=8 customer + merchant** | 0.325 / **0.4597** (1,215 / 2,442) | same |
| GRU L=16 / L=32 | 0.263 / 0.364; 0.271 / 0.344 | same |
| GRU merchant only / customer only | 0.281 / 0.384; 0.139 / 0.111 | same |
| GRU second seed (L=16) | 0.385 / 0.442 | same |

Inference speed: GRU 10,524 seq/s vs reduced Llama 531 and NVIDIA 195 ([r3_speed.py](scripts/r3_speed.py)).

## Other tasks and data

Embeddings beat client habit on next-purchase category, but merchant id alone nearly solves categorisation.

| Experiment | Data | Score | Script |
|---|---|---|---|
| MCC categorisation | IBM, 100k | PRAGMA-masked 0.718 accuracy vs client habit 0.224 | [r3_tasks.py](scripts/r3_tasks.py) |
| Next-purchase MCC | IBM | HR@1 0.247 vs habit 0.224 | same |
| Customer segmentation | IBM | spend η² 0.03–0.06 vs RFM 0.59 (worse) | same |
| Berka historical mixed-status task | real Czech bank, 682 loans, 5×5 CV | aggregates 0.654 AP; + CoLES 0.663; embeddings alone 0.50–0.59; B/D vs A/C | [r3_berka.py](scripts/r3_berka.py) |

> **Berka target caveat (Dec 7, 2026):** the historical scores above use status B/D as positive and A/C as negative. The standard completed-loan task is A vs B at origination; C/D are unfinished loans. The corrected A/B frozen-foundation-model probe is reported below; it uses only the semantically shared transaction fields and is exploratory. See the [target audit](approaches/04_small_foundation_models/README.md).

# Dec 7, 2026: Berka credit-risk transfer probe

| Method | Data and protocol | AP | ROC-AUC | Script / result |
|---|---|---:|---:|---|
| Matched amount/calendar aggregates + logistic | 234 completed loans (31 B); repeated 5×5 stratified CV | 0.366 ± 0.123 | 0.574 | [r3_berka_foundation.py](scripts/r3_berka_foundation.py) · [metrics](results/r3/berka/foundation_eval.json) |
| Loan and transaction aggregates + logistic | same loans and folds | 0.571 ± 0.130 | 0.801 | same |
| Frozen IBM-pretrained foundation embeddings + logistic | same loans and folds; amount, weekday and month only | 0.317 ± 0.142 | 0.614 | same |
| Aggregates + frozen foundation embeddings + logistic | same loans and folds | 0.421 ± 0.150 | 0.721 | same |

Random-ranking AP is the 0.132 positive rate. The SD is across 25 overlapping fold scores, not a confidence interval. The final 20% of the chronological A/B split has only 3 defaults, so it cannot support a stable chronological test score. The frozen model probe underperforms the matched and full aggregate controls; this does not establish that the foundation model helps on Berka. Its Berka adapter uses only 3 of 12 fields, with amount represented by within-account pre-loan rank bins; the result is a limited transfer probe, not a full-feature benchmark.

# Nov 25, 2026: more training rows, Mac vs Colab

| Experiment | Architecture / method | Data | Score | Script |
|---|---|---|---|---|
| Best Nov 20 model, described | GRU L=8 embeddings + 12 fields → XGB, 35k training rows | pilot | val 0.503, 100k 0.325, 2.44M 0.460 | — |
| More XGB training rows | same frozen GRU; XGB on 35k / 100k / 300k / 1M rows, early stop on 500k validation | trees protocol | 2.44M: 0.414 / 0.436 / **0.472** / 0.456 | [r3_more_rows.py](scripts/r3_more_rows.py) |
| Speed benchmark | GRU training and XGB, Mac M1 vs Colab | — | T4 1.5–2.9× faster than Mac; L4 about 6× | [r3_bench.py](scripts/r3_bench.py) |

# Nov 25–26 night: end-to-end fine-tuned GRU (Colab L4)

Setup:
- GRU h512 L2 d256, 6.09M parameters, pretrained on next-event prediction over 17-event customer and merchant windows.
- Then fine-tuned end to end: 8 earlier events + the target event on each stream, with an MLP head.
- Recent protocol.

Scripts: [r3_colab_train.py](scripts/r3_colab_train.py), [r3_colab_export.py](scripts/r3_colab_export.py), [r3_ensemble.py](scripts/r3_ensemble.py). Report: [results/r3/OVERNIGHT-RECAP.md](results/r3/OVERNIGHT-RECAP.md).

| Experiment | Val AP | 100k | 2.44M | Top 2,442 |
|---|---|---|---|---|
| Pretraining length 1.2k / 14k / 40k steps (5% old rows) | | | 0.760 / 0.860 / **0.888** | |
| Old-row fraction 100% / 20% / 5% / 0% (14k steps) | 0.688 / 0.837 / 0.888 / 0.921 | | 0.696 / 0.807 / 0.860 / 0.788 | |
| **40k steps, 5% old rows, 3 seeds** | 0.910–0.917 | 0.881–0.892 | **0.886–0.892** | 2,098–2,133 |
| GRU hidden 1024, 20k steps | 0.876 | 0.832 | 0.848 | 2,030 |
| 16-event history instead of 8 | | | 0.861 vs 0.860 | |
| XGB head on the fine-tuned embeddings | | | 0.615 (worse) | |
| Ensemble chosen on validation | 0.957 | 0.894 | 0.880 | 2,095 |

# Nov 26, 2026: Timestral-5M fine-tuning (Colab T4)

Setup:
- Timestral-5M: Mistral's 5M-parameter time-series forecaster, patch 32, 8 blocks.
- 7 numeric series per card: amount, time gap, hour, online, new merchant, new city, error.

Script: [r4_timestral.py](scripts/r4_timestral.py).

| Experiment | Method | Data | Score |
|---|---|---|---|
| Forecasting: zero-shot / head-only / L2-SP / LoRA r8 / full fine-tuning | pinball loss of the next transaction | test period, 200k events | 0.1133 / 0.1123 / 0.1111 / 0.1074 / **0.1049** |
| Forecast "surprise" as fraud score | how badly the forecast misses the true transaction | 100k | AP 0.005 (no signal) |
| Fraud classification, LoRA + MLP head | 7 × 192 hidden states → MLP | recent protocol | val AP 0.14 at most (vs GRU 0.91); stopped, no test score |

# Nov 26–27 night: size, old-row and architecture sweeps (Colab L4)

Report: [results/r4/OVERNIGHT-RECAP.md](results/r4/OVERNIGHT-RECAP.md). Raw records: `results/r4/summary.json` ([r4_collect.py](scripts/r4_collect.py)). Training script: [r3_colab_train.py](scripts/r3_colab_train.py) `--plans`. All runs: recent protocol, 5% old rows, end-to-end fine-tuning.

## GRU size and shape (20k pretraining steps)

| Shape | Parameters | Val AP | 2.44M |
|---|---|---|---|
| h128 L2 | 3.48M | 0.868 | 0.834 |
| h256 L2 | 4.06M | 0.885 | 0.862 |
| h256 L3 (3 seeds) | 4.45M | 0.897 | 0.838 |
| **h512 L1 (3 seeds)** | 4.52M | **0.904** | **0.860** |
| h512 L2 | 6.09M | 0.877 | 0.856 |
| h768 L2 (3 seeds) | 9.31M | 0.883 | 0.846 |

Size barely matters. Pretraining steps matter more: 40k steps gave 0.888.

## Old-row fraction

40k-step encoder, mean of 3 seeds.

| Old rows | Val AP | 2.44M |
|---|---|---|
| 0% | 0.918 | 0.778 |
| 2% | 0.903 | 0.866 |
| **5%** | **0.914** | **0.889** |
| 10% / 20% / 50% | 0.885 / 0.851 / 0.834 | 0.861 / 0.838 / 0.825 |

## Other evaluation protocols

GRU h512, 20k steps.

| Protocol | Test | Test AP |
|---|---|---|
| Grouped by user (unseen customers) | 4.86M rows, 5,830 frauds, all years | **0.753** |
| Rolling-origin, test year 2016 / 2014 / 2011 / 2008 | each full calendar year | 0.759 / 0.855 / 0.799 / 0.630 |
| Leakage audit | label not in inputs, disjoint and time-ordered ids, past-only histories | all OK ([r4_leak_audit.py](scripts/r4_leak_audit.py)) |

## Transformer vs GRU (Nov 27)

Equal size and pretraining steps (20k); same windows, batch and fine-tuning.

| Model | Architecture | Parameters | Val AP | 100k | 2.44M | Top 2,442 |
|---|---|---|---|---|---|---|
| **Causal transformer** | Llama-like decoder (d 256, 4 blocks), predicts the next transaction's 12 fields | 6.15M | **0.966** | **0.937** | **0.946** | **2,288** |
| Masked transformer | same, bidirectional, predicts 15% hidden fields | 6.15M | 0.903 | 0.811 | 0.848 | 2,031 |
| GRU h512 L2 | recurrent | 6.09M | 0.877 | 0.826 | 0.856 | 2,055 |

Transformer code: [r3_fm.py](scripts/r3_fm.py) (variants `causal`, `mlm_field`), wrapped in [r3_colab_train.py](scripts/r3_colab_train.py). Caveat: 1 seed each.

# Nov 28, 2026: why some test years score lower (analysis, no training)

Script: [r4_why_years.py](scripts/r4_why_years.py). It reads the rolling-origin scores already on Drive; no new training.

**Rolling-origin setup as run.** For test year T:
- Training rows: Jan–Oct of year T−1 only.
- Validation: Nov–Dec of T−1.
- Test: the whole year T.
- Self-supervised pretraining: every event before Nov T−1.
- Only 4 test years were run: 2008, 2011, 2014, 2016.

| Test year | Fraud rate | Fraud victims | Frauds per victim | Victims with an earlier fraud | Pretraining events | AP |
|---|---|---|---|---|---|---|
| 2008 | 0.303% | 474 | 7.8 | **55%** | 4.7M | **0.630** |
| 2011 | 0.004% | 8 | 6.9 | 100% | 8.7M | 0.799 (55 frauds: noise) |
| 2014 | 0.063% | 108 | 9.7 | 81% | 13.5M | 0.855 |
| 2016 | 0.209% | 787 | **4.5** | 81% | 16.9M | 0.759 |
| Chronological 2.44M (reference) | 0.112% | 278 | 9.8 | 89% | 19.5M+ | 0.888 |

Findings:
- **The model is strongest on fraud bursts.** Once a card has one fraud, the next ones look alike, and the sequence model ranks them high. Years with many short bursts (2016: 4.5 frauds per victim) or many first-time victims (2008: 45% new) score lower.
- **2008 also has the least data.** Pretraining saw 4.7M events (vs 17–20M for later years), and fine-tuning saw only 1,282 frauds from 10 months.
- **Some of the gap is the protocol, not the model.** Rolling-origin trains on 10 months; the chronological split trains on everything before the test.
- **AP is not comparable across years with very different fraud rates.** Compare within a year, or report precision at a fixed alert budget.

# Evaluation: which protocol is fairest

| Protocol | What it measures | Weakness |
|---|---|---|
| **Chronological** (main 2.44M test) | train on the past, predict the future, as in deployment; comparable to NVIDIA | one period only (late 2018 – 2019) |
| **Rolling-origin / walk-forward** (standard name: *rolling-origin evaluation*, also *walk-forward validation* or *time-series cross-validation*) | the same as chronological, repeated over several test years | as run, trains on only 10 months; 4 years only |
| **Grouped by user** | customers never seen in training | training users include later years, so labels from the future help; merchants are shared (94.6% of test rows) |

**Recommendation:**
- Use **chronological** as the headline number (deployment-like).
- Back it with an **expanding-window walk-forward** over every 3rd year: 2004, 2007, 2010, 2013, 2016, and 2019 = the official test. "Expanding window" means training on all labelled data before the test year, not 10 months.
- Report **grouped-by-user** only as a "new customer" caveat.
- Picking test years at random while training on all other years would put future years in training, which is temporal leakage. Each test year must come after its training data.

# Ideas proposed, not yet run (Nov 28)

| Idea | What it is | Status |
|---|---|---|
| **Separate history and current-transaction embeddings, fine-tuned** | one GRU embedding of the 8 earlier events, one embedding of the current transaction, plus their comparison, fed to the MLP head | Nov 20 tried this with frozen embeddings + XGB: worse (2.44M 0.370 vs 0.460 for one sequence). Never tried end to end. |
| **Per-field surprise features** | the causal model's prediction error on each of the current transaction's 12 fields, given the history | not run |
| **Autoencoder anomaly score** | compress the window through a bottleneck, reconstruct it, use the reconstruction error of the current transaction as a feature | not run |
| **Expanding-window walk-forward** | see above | not run |

# Project summary

- Reproduced NVIDIA's transaction foundation-model recipe (Llama-style decoder + XGBoost) on IBM TabFormer, 24.4M transactions: 0.12–0.25 AP vs the published 0.18.
- Built a chronological, leakage-audited evaluation: fixed test ids, validation-only model selection, a past-only history check, grouped-by-user and rolling-origin protocols.
- Compared self-supervised pretraining objectives (causal next-event, field and event masked modeling, contrastive CoLES, PRAGMA-style) and backbones (GRU, Llama-like transformer, Gemma-style local attention, LFM2-style convolutions, Timestral-5M).
- Raised fraud-detection AP on the 2.44M-transaction test from **0.21 (XGBoost on fields) to 0.946** (frauds caught in the top 0.1% of alerts: 715 → 2,288 of 2,724). The steps: event-level sequence models, end-to-end fine-tuning, longer pretraining, and a causal transformer.
- Ran the training on Colab GPUs (L4/T4), steered remotely through Google Drive.

# GRU vs causal transformer: the trade-off (Nov 28)

Same inputs, pretraining (next-transaction prediction) and fine-tuning; only the backbone differs.

| | GRU h512 L2 | Causal transformer (Llama-like, d 256, 4 blocks) |
|---|---|---|
| Parameters | 6.09M | 6.15M |
| AP 2.44M, 20k pretraining steps | 0.856 | **0.946** (1 seed) |
| AP 2.44M, best run | 0.889 (40k steps, 3 seeds) | **0.946** |
| Fine-tuning time (L4) | ~10 min per epoch | ~75 min per epoch (8× slower) |
| Inference | ~20× faster (10.5k vs 531 sequences/s) | slower |

- **Accuracy:** the transformer gains +0.09 AP at equal size and steps, more than any GRU size change and far above seed noise (±0.02).
- **Cost:** 8× slower fine-tuning, 20× slower inference.
- **Working rule:** test ideas on the GRU (cheap), then move only the winners to the transformer.
- **Still needed:** 2 more transformer seeds (done below, Nov 28).

# Nov 28, 2026: PaySim as a second fraud benchmark (Colab)

Script: [scripts/r4_paysim.py](scripts/r4_paysim.py). Result: [results/paysim/paysim_result.json](results/paysim/paysim_result.json), log [paysim_log.txt](results/paysim/paysim_log.txt). Data: Kaggle `ealaxi/paysim1`, 6.36M rows, 8,213 frauds (0.13%), 743 hourly steps, downloaded on Colab only.

Protocol: rows ordered by `step`, cut at the step boundaries nearest the 70% / 80% row quantiles. Fit = steps 1–322 (4.43M rows), validation = 323–354 (635k, 322 frauds), test = 355–743 (1.29M, 4,258 frauds). XGBoost (depth 8, lr 0.05), number of trees by early stopping on validation AP. Test = record.

| Model | Inputs | Val AP | Test AP | Frauds in top 0.1% (1,293 alerts) |
|---|---|---|---|---|
| `isFlaggedFraud` rule (PaySim's own flag) | — | — | 0.006 | — |
| XGBoost, raw columns **with** balances | type, amount, hour of day, 4 balance columns | 0.913 | **0.979** | 1,293 / 1,293 |
| XGBoost, raw columns **without** balances | type, amount, hour of day | 0.301 | 0.410 | 1,071 |
| XGBoost, no balances + account history | + per origin / destination account: earlier-step count, amount sum, mean, hours since last | 0.340 | 0.423 | 913 |

Known issues, checked on the full file:
- **Fraud only in TRANSFER (4,097) and CASH_OUT (4,116).** PAYMENT, CASH_IN and DEBIT (3.6M rows) never contain fraud, so `type` alone removes 57% of rows.
- **Balance columns leak the label.** The origin balance equation (old − amount − new) breaks on 80% of legitimate rows but on only 0.5% of frauds, and 98% of frauds empty the origin account. That is why balances give 0.98 AP; the "realistic" number is 0.41.
- **`isFlaggedFraud` is near useless**: 16 flags in 6.36M rows, all frauds, recall 0.2%.
- **Almost no history per customer**: 99.85% of origin accounts appear once, so a per-customer sequence model (our GRU / transformer) has nothing to read. The r3 GRU was not reused for this reason; destination accounts recur (64% of rows), and their history adds only +0.01 AP.
- **Fraud is uniform in time, legitimate volume is not**: about 11 frauds every hour, while legitimate rows per hour range from 2 to 51k. Under a chronological split the test fraud rate is 4× the fit rate (0.33% vs 0.08%), which inflates test AP over validation AP.

Verdict: PaySim is **not** a better benchmark for sequence models. Its fraud signal is a simulator artefact (balance bookkeeping), and its customers have no history. It is at most a sanity check for tabular models, with balance columns removed.

# Nov 28, 2026: fixed 24-month window vs 10-month rolling origin (Colab, L4)

Script: [scripts/r3_colab_train.py](scripts/r3_colab_train.py) with `--split window:T:24` (new flag value), scored by [scripts/r4_window_collect.py](scripts/r4_window_collect.py). Result: [results/r4/window_summary.json](results/r4/window_summary.json). Model: GRU h512, 2 layers, d256, 20k next-event pretraining steps, end-to-end fine-tuning, seed 42.

Protocol per test year T: **fine-tuning set = the 24 months before Nov 1 of T−1** (same length every year), validation = Nov–Dec of T−1, test = all of year T (record). Pretraining uses events before Nov 1 of T−1, which is the same set and seed as the rolling split, so 2011 and 2014 reused the rolling pretrained checkpoints; **only the fine-tuning window changes**. The rolling baseline fine-tunes on Jan 1 to Nov 1 of T−1 (10 months). First-fraud AP: each user's first fraud of year T is the only positive, and that user's later frauds are dropped. 2007 and 2013 were replaced by 2008 and 2014 because their validation months (Nov–Dec 2006 and Nov–Dec 2012) contain no fraud.

| Test year | Fine-tuning rows / frauds (24 m vs 10 m) | Val AP 24 m / 10 m | Test AP 24 m / 10 m | Top 0.1% 24 m / 10 m | First-fraud AP 24 m / 10 m |
|---|---|---|---|---|---|
| 2004 | 780k / 463 vs — | 0.505 / — | **0.286** / — | 198 / 597 | 0.025 (57 users) |
| 2008 | 1.92M / 2,546 vs 876k / 1,282 | 0.702 / 0.755 | **0.633** / 0.630 | 1,221 / 1,214 (of 1,223) | **0.394** / 0.353 (474 users) |
| 2011 | 2.80M / 5,144 vs 1.23M / 3,265 | 0.955 / 0.964 | **0.833** / 0.799 | 51 / 50 (55 frauds) | 0.615 / 0.605 (8 users) |
| 2014 | 3.25M / 2,727 vs 1.37M / 1,394 | 0.915 / 0.919 | **0.915** / 0.855 | 967 / 904 (of 1,672) | **0.570** / 0.373 (108 users) |
| 2016 | 3.36M / 3,962 vs 1.41M / 2,286 | 0.883 / 0.845 | **0.804** / 0.759 | 1,707 / 1,697 (of 1,708) | **0.622** / 0.541 (787 users) |

- **The 24-month window beats the 10-month window on test AP every year** (+0.003, +0.034, +0.060, +0.045) and on first-fraud AP every year (+0.04 to +0.20). Single seed; seed noise is about ±0.02 AP, so 2008 and 2011 are ties, 2014 and 2016 are real gains.
- **Validation AP does not track this**: it is lower for 24 m in 2008, 2011 and 2014. Two months of validation is too small to choose the window length; this comparison is a record, not a selection.
- **The weak years stay weak.** 2008 stays at 0.63 and 2004 (smallest fit set, 463 frauds) is 0.29. More fine-tuning data helps, but it does not fix the drop in those years.

# Nov 28, 2026: causal transformer, 3 fine-tuning seeds (Colab, L4)

Same protocol as the Nov 27 row (split `recent`, old-row fraction 0.05, end-to-end fine-tuning). All 3 seeds start from the **same pretrained checkpoint** (`out4a/tf/pre_tcausal_best.pt`), so the spread is fine-tuning noise only, not pretraining noise. Script: [scripts/r3_colab_train.py](scripts/r3_colab_train.py) `--seed 1|2 --plans tcausal:0:20000:4:256:causal`. Results: Drive `$COLAB_DRIVE_DIR/out4b/tc_s1`, `tc_s2` (`result_ft2_pre_tcausal.json`); seed 42 in `out4a/tf`.

| Seed | Val AP | 100k test AP | 2.44M test AP | Frauds in top 2,442 (of 2,724) |
|---|---|---|---|---|
| 42 | 0.966 | 0.937 | 0.946 | 2,288 |
| 1 | 0.962 | 0.937 | 0.947 | 2,256 |
| 2 | 0.967 | 0.944 | 0.949 | 2,286 |
| **Mean ± std** | **0.965 ± 0.003** | **0.939 ± 0.004** | **0.948 ± 0.002** | **2,277** |

- The 0.946 single-seed result holds: the 3-seed mean is 0.948, with a spread of ±0.002, 10× smaller than the GRU's ±0.02. The +0.09 AP gain over the GRU is far outside the noise.

# Nov 25, 2026: CatBoost rebuild with past-only behaviour features (Mac), logged on Nov 28

This run was made on Nov 25 and only logged on Nov 28, when the old working folder was merged into the repo. Script: [scripts/r3_catboost.py](scripts/r3_catboost.py), with features from [r3_cat_features.py](scripts/r3_cat_features.py) and checks in [r3_cat_audit.py](scripts/r3_cat_audit.py), [r3_cat_shuffle.py](scripts/r3_cat_shuffle.py), [r3_cat_bruteforce.py](scripts/r3_cat_bruteforce.py) and [r3_cat_finals.py](scripts/r3_cat_finals.py). Results are in [results/r3/catboost/](results/r3/catboost/).

**Features.** The 12 encoded fields, plus counts built only from strictly earlier events, per card, user and merchant:
- first visit to this merchant or city, over 1 h, 24 h, 7 d or all time;
- online and error counts;
- counts, gaps and 30-day amounts;
- the previous state.

**Protocol.**
- Fitting set: the 1M training sample plus the validation-period rows before 2018-03-01 (1,374,357 rows, 583 frauds).
- Selection: variant and tree count chosen on 2018-03-01 → 2018-10-12 (1,526 frauds).
- Final model: refit on the training sample plus the whole validation period (2,435,982 rows, 2,109 frauds), then scored once on the tests. Seed 42.

| Pick | Model | Val AP | 100k AP (top 100) | 2.44M AP (top 2,442) | Result file |
|---|---|---|---|---|---|
| **Best on validation** | CatBoost, all history features, depth 6, lr 0.08, 86 trees | 0.991 | 0.879 (88) | **0.860** (2,134) | `final_best_on_validation.json` |
| Fields-only reference (best `fields` variant on validation) | CatBoost, encoded fields + familiarity, depth 6, 62 trees | 0.984 | 0.906 (87) | 0.899 (2,213) | `final_best_fields_reference.json` |

**Checks.**
- Label shuffle: val AP 0.004.
- Brute-force recomputation of 40 rows × 8 features: 0 mismatches.
- Dropping the hour / MCC / state / zip3 / chip / errors group lowers val AP to 0.558.
- **Merchant-state artefact** (`audit_italy.json`): the single rule "merchant state = Italy" scores AP **0.764** on the 2.44M test. That subset is 3,181 rows and holds 2,573 of the 2,724 frauds. On validation it scores 0.897: 1,701 rows hold all 1,526 frauds.

**What this means.**
- With recent training rows and past-only features, the tree baseline reaches 0.86–0.90 on the 2.44M test, not 0.305 (the Nov 20 trees protocol).
- The causal transformer (0.948) still leads, by +0.05 to +0.09 AP.
- Much of the recent fraud in TabFormer sits in one foreign merchant "state", which every model can exploit.

# Note (Nov 28): the full numbers of Nov 18–20 live in the meeting folders

Meeting folders: [meetings/](meetings/README.md). The French reports presented at or written for meeting 3 hold every table behind the Nov 18–20 rows above:
- [COMPTE-RENDU](meetings/02_2026-10-28_to_2026-11-19/presented_at_meeting3/COMPTE-RENDU.md)
- [RAPPORT-FRAUDE](meetings/02_2026-10-28_to_2026-11-19/presented_at_meeting3/RAPPORT-FRAUDE.md)
- [dossier-pdf](meetings/02_2026-10-28_to_2026-11-19/presented_at_meeting3/dossier-pdf.md)
- [RAPPORT-REUNION3](meetings/03_2026-11-19_to_2026-12-03/reports/RAPPORT-REUNION3.md)

The weekly reports also map every Colab score to its Drive folder.

# Dec 2, 2026: Frozen-checkpoint fraud variable audit

| Work | Data and protocol | Score | Script | Result |
|---|---|---|---|---|
| Geography, merchant fields and sequence context | IBM TabFormer fixed 2,442,795-row test, 2,724 frauds; archived scores and a weighted 311-target perturbation sample; no training | Raw Italy rule AP 0.764089, encoded `XX` and ZIP `000` each 0.008302. Outside Italy (151 frauds), transformer 0.714160–0.799095, 40k GRU 0.454789–0.464590, selected CatBoost 0.000487. Both histories removed, weighted sample AP 0.991435 → 0.875549 (transformer), 0.974295 → 0.386673 (GRU). | [r4_fraud_variables.py](scripts/r4_fraud_variables.py) | [Fraud variable audit](meetings/03_2026-11-19_to_2026-12-03/reports/fraud-variables/README.md) · [Aggregate metrics](meetings/03_2026-11-19_to_2026-12-03/reports/fraud-variables/metrics.json) |

Caveat on the Nov 25 CatBoost rebuild row above. The selected `recent` CatBoost fit uses the 1,374,357 rows in `val_early` (583 frauds) and refits with all 2,435,982 rows across the two validation segments (2,109 frauds). Only the separate `old_recent` configuration concatenates the old 1M sample. The archived results and their measured scores are unchanged. [Fit and refit code](scripts/r3_catboost.py)

# Dec 7, 2026: fraud-foundation transfer to Berka credit risk

Completed PKDD'99 Berka loans only (A vs B): 234 loans, 31 B. Encoders are frozen; each method uses standardized logistic regression with inner 3-fold AP selection on identical repeated 5-fold stratified CV (25 overlapping outer folds). Every sequence has up to eight account transactions strictly before origination. Only amount rank, weekday and month map to IBM token slots; all other fields are padded. Fold SD is descriptive, not a confidence interval. Random-ranking AP is 0.132.

| Method | AP (mean ± fold SD) | ROC-AUC | Script / result |
|---|---:|---:|---|
| Amount/calendar baseline | 0.366 ± 0.123 | 0.574 | [r3_berka_transfer.py](scripts/r3_berka_transfer.py) · [metrics](results/r3/berka/fraud_finetuned_transfer.json) |
| Loan/history aggregates | **0.571 ± 0.130** | **0.801** | same |
| Pretrained causal Transformer embedding | 0.231 ± 0.068 | 0.542 | same |
| Fraud-fine-tuned causal Transformer embedding, seed 1 / 2 / 42 | 0.196 ± 0.057 / 0.211 ± 0.070 / 0.204 ± 0.056 | 0.502 / 0.536 / 0.524 | same |
| Aggregates + fraud-fine-tuned Transformer, seed 1 / 2 / 42 | 0.400 ± 0.094 / 0.449 ± 0.118 / 0.360 ± 0.098 | 0.655 / 0.732 / 0.662 | same |
| Fraud-fine-tuned GRU embedding, seed 1 / 2 / 42 | 0.211 ± 0.068 / 0.214 ± 0.071 / 0.213 ± 0.071 | 0.527 / 0.526 / 0.525 | same |
| Aggregates + fraud-fine-tuned GRU, seed 1 / 2 / 42 | 0.384 ± 0.142 / 0.373 ± 0.126 / 0.386 ± 0.120 | 0.670 / 0.665 / 0.671 | same |

Across the three fine-tuning seeds, Transformer embedding AP is 0.204 (seed SD 0.006), and aggregates plus Transformer is 0.403 (seed SD 0.036). The corresponding GRU values are 0.213 (0.001) and 0.381 (0.005). This probe does not show transfer of IBM fraud performance to Berka credit risk. The cohort has 31 positives, and the final chronological 20% contains only 3; no reliable future-period estimate is available. See [approach 12](approaches/12_berka_foundation_transfer/README.md).

# Dec 7, 2026: ROC-AUC for last week's Transformer and GRU

Read from the saved per-seed result JSONs for the fixed 2,442,795-row IBM TabFormer test, with 2,724 frauds (ID digest `aaa9fb34a6a63301`). No model rerun was needed. “±” is sample SD across the three fine-tuning seeds.

| Model | AP, seeds 1 / 2 / 42 | AP mean ± SD | ROC-AUC, seeds 1 / 2 / 42 | ROC-AUC mean ± SD | Saved records |
|---|---|---:|---|---:|---|
| Causal Transformer | 0.947199 / 0.949481 / 0.945978 | **0.947553 ± 0.001778** | 0.999602 / 0.999551 / 0.999580 | **0.999578 ± 0.000025** | [`causal_transformer_seed_*.json`](reproduce/reference/) |
| GRU h512 L2, 40k pretraining steps | 0.885984 / 0.891557 / 0.888262 | **0.888601 ± 0.002802** | 0.999348 / 0.999293 / 0.999023 | **0.999221 ± 0.000174** | [`gru_seed_*.json`](reproduce/reference/) |

## 2026-12-08 · Isolation Forest on IBM fraud

| Method | Protocol | Validation AP / ROC-AUC | Test AP / ROC-AUC | Script / result |
|---|---|---|---|---|
| Isolation Forest, seven features, no raw IDs | 200k pre-cutoff transactions, unsupervised fit, 2,442,795-row fixed chronological test | 0.004648 / 0.697947 | 0.004577 / 0.670417 | [Script](scripts/r4_isolation_forest.py), [metrics](results/r4/isolation_forest.json) |

## 2026-12-08 · Berka downstream heads

234 completed loans, 31 B outcomes, 25 outer folds and fold-local tuning. [Script](scripts/r4_berka_heads.py) · [metrics](results/r3/berka/head_comparison.json)

| Inputs | Head | Mean AP | Mean ROC-AUC |
|---|---|---:|---:|
| aggregates | logistic | 0.571353 | 0.801319 |
| aggregates | random_forest | 0.529346 | 0.793220 |
| aggregates | xgboost | 0.597603 | 0.793579 |
| transformer | logistic | 0.358430 | 0.662257 |
| transformer | pca_logistic | 0.571085 | 0.797922 |
| transformer | random_forest | 0.298944 | 0.630889 |
| transformer | xgboost | 0.573685 | 0.803012 |
| gru | logistic | 0.386395 | 0.671479 |
| gru | pca_logistic | 0.592208 | 0.817785 |
| gru | random_forest | 0.281545 | 0.616925 |
| gru | xgboost | 0.452856 | 0.710497 |

## 2026-12-14 · Credit risk timing and larger baseline

| Dataset and configuration | Evaluation | Average precision | Area under the receiver operating characteristic curve | Evidence |
|---|---|---:|---:|---|
| Berka logistic, three loan terms | Repeated stratified five-fold CV, 234 loans, 31 B | 0.338272 | 0.629100 | [Script](scripts/r4_berka_timing.py), [metrics](results/r3/berka/berka_timing.json) |
| Berka logistic, 22 aggregates | Same splits | 0.571353 | 0.801319 | [Approach 14](approaches/14_berka_head_comparison/README.md) |
| Home Credit logistic, nine static features | Test weeks 78–91, 151,707 cases, 3,215 defaults | 0.038950 | 0.585900 | [Script](scripts/r4_home_credit_static.py), [metrics](results/r4/home_credit_static.json) |
| Home Credit histogram gradient boosting, same features | Same test | 0.051971 | 0.652078 | [Approach 15](approaches/15_home_credit_static/README.md) |

## 2026-12-14 · Home Credit 2018 history and frozen Transformer

Matched stratified test: 61,503 applications, 4,965 positive. Training and validation are disjoint. [Protocol](approaches/16_home_credit_history_transfer/README.md) · [metrics](results/r4/home_credit_history_full.json).

| Inputs | Test average precision | Area under the receiver operating characteristic curve |
|---|---:|---:|
| Application only | 0.108881 | 0.580381 |
| Plus installment history summaries | 0.125284 | 0.620270 |
| Plus frozen embedding | 0.127704 | 0.623706 |

## 2026-12-17 · Exploratory Berka chronological feature selection

77 training loans (9 B), 47 previously inspected test loans (3 B), scheduled maturity as a proxy for training label availability. All choices fixed or selected on training only. Scores are descriptive and too uncertain for choosing a model. [Protocol](approaches/17_berka_feature_selection/README.md) · [script](scripts/r5_berka_feature_selection.py) · [metrics](results/r3/berka/berka_feature_selection.json).

| Method | Test average precision | Test ROC-AUC |
|---|---:|---:|
| Loan terms | 0.1314814815 | 0.6212121212 |
| All 22 features | 0.1523849431 | 0.4166666667 |
| Forward BIC, four features | 0.1285767373 | 0.5530303030 |
| Fixed L1 logistic, 10 nonzero | 0.2267025090 | 0.7272727273 |
| Four-component PCA logistic | 0.1698412698 | 0.7575757576 |

## 2026-12-17 · IEEE-CIS chronological fraud baseline

| Method | Evaluation | Average precision | ROC-AUC | Evidence |
|---|---|---:|---:|---|
| LightGBM, 381 transaction-table features, 63 leaves | 118,108 later labeled transactions, 4,064 fraud; selected on an earlier validation period | 0.4800975036 | 0.8755828289 | [Approach](approaches/18_ieee_cis_fraud/README.md) · [metrics](results/ieee_cis/baseline.json) |

Explicit transaction, card, address and email identifiers were excluded. Anonymized features need a prediction-time availability and leakage audit. The original Transformer was not run.

## 2026-12-17 · IEEE-CIS Transformer transfer

| Method | Evaluation | Average precision | ROC-AUC | Evidence |
|---|---|---:|---:|---|
| IBM-pretrained causal Transformer, fully fine-tuned, current amount plus up to 16 previous amounts grouped by card proxy | Same 118,108 later labeled transactions as approach 18, 4,064 fraud; epoch selected on earlier validation | 0.08465150596448182 | 0.692682826373893 | [Approach](approaches/19_ieee_transformer_transfer/README.md) · [metrics](results/ieee_cis/transformer.json) |

The previously evaluated test and proxy grouping make this exploratory. The 381-feature LightGBM reference receives substantially more information; no architecture-only comparison or LoRA run was done.

## 2026-12-17 · Approaches 20 and 21 (Colab A100, one seed)

| Date | What | Data and protocol | Val AP | Test AP | Links |
|---|---|---|---|---|---|
| 2026-12-17 | IEEE-CIS LightGBM + identity + client windows (validation-selected) | Chronological 60/20/20, 118,108 test, 4,064 fraud; test seen before | 0.5938 | 0.4775 | [Approach 20](approaches/20_ieee_sequence_embeddings/README.md) · [metrics](results/r6/out_ieee_trees.json) |
| 2026-12-17 | IEEE-CIS Transformer T=32 from scratch, pretrained + fine-tuned | Same | 0.5410 | 0.4043 | [Approach 20](approaches/20_ieee_sequence_embeddings/README.md) · [metrics](results/r6/out_ieee_seq.json) |
| 2026-12-17 | Home Credit LightGBM, all fields + installments + bureau + POS + credit card (validation-selected) | Stratified 60/20/20 seed 42, 61,503 test, 4,965 positive; not chronological | 0.2736 | 0.2874 | [Approach 21](approaches/21_home_credit_full_tables/README.md) · [metrics](results/r6/out_hc.json) |
