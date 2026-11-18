# 01. NVIDIA recipe reproduction

**Dates:** Nov 18, 2026 · **Status:** dropped as the main model (kept as the baseline and the source of the field encoding)

## What was tested
A local CPU / Apple-Metal port of NVIDIA's [transaction foundation-model blueprint](https://github.com/NVIDIA-AI-Blueprints/transaction-foundation-model/tree/04ffa4d3f216b2b6d21bc875ef3c815cbf6b3547) on IBM TabFormer, then small variations of it.

## Architecture in plain words
NVIDIA's published **28.95M-parameter Llama-style decoder** (8 layers, hidden size 512) reads one transaction as a sequence of field tokens (fixed vocabulary, amount buckets, MCC list). The hidden state of the last real token is the transaction **embedding**. An **XGBoost** classifier is trained on the embedding, PCA-reduced to 64 dimensions, plus the 12 NVIDIA-encoded fields.

## Data and protocol
**NVIDIA protocol**: the notebook's chronological cut dates (2017-05-14, 2018-10-12); a 1M-row training sample enriched to 2.5% fraud; 100k validation; 100k test (112 frauds) and its 2.44M extension (2,724 frauds). Seed 42.

## Key scores (AP)
| Run | Test | AP |
|---|---|---|
| Fields only / embedding only / both | 100k | 0.063 / 0.012 / **0.122** (NVIDIA publishes 0.1755 on its own rows) |
| XGB on the same encoded fields, without / with the embedding | 2.34M | 0.212 (703 frauds in top 2,342) / **0.2455** (689) |
| Small scratch transformers, 3,000 steps: masked modeling vs next-token | 2.34M | 0.115 vs 0.111 (gap within noise) |
| + time features (hour, weekday, time since previous) | 100k | 0.063 → 0.041 (worse) |
| TabICLv2 in-context learning, 4,096 example rows | 100k | 0.0095 vs XGB 0.0127 on the same rows |

The embedding adds a little AP but almost nothing at a fixed alert budget. A 28.95M model that sees one transaction at a time cannot use the card's history, which is where the fraud signal is.

## Scripts
[`tabformer.py`](../../scripts/tabformer.py) (data prep and baseline), [`nvidia_port.py`](../../scripts/nvidia_port.py) (tokenizer port, extraction, fit, ablations; Apache-2.0, derived from NVIDIA), [`nvidia_demo.py`](../../scripts/nvidia_demo.py), [`masking.py`](../../scripts/masking.py), [`holdout_extension.py`](../../scripts/holdout_extension.py), [`intervals.py`](../../scripts/intervals.py), [`temporal.py`](../../scripts/temporal.py), [`fraud_head.py`](../../scripts/fraud_head.py), [`tabicl_compare.py`](../../scripts/tabicl_compare.py), and the `nvidia_*` CatBoost / LoRA / sequence variants. Results: `results/ibm_*.json`, `results/nvidia_*.json`, `results/tabformer_protocol.json`.
