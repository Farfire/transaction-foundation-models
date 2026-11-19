# Fraud detection on the PRAGMATIQ simulator

This folder is a benchmark on synthetic data from the [Dynamiq PRAGMATIQ](https://github.com/dynamiq-ai/pragmatiq/tree/eb6928c6b33d3c6010f04a4286aa52426654a78d) simulator, an independent implementation inspired by [Revolut's PRAGMA](https://arxiv.org/abs/2604.08649). The IBM TabFormer experiments are documented in the [main README](../README.md).

**Takeaway:** the simulator's fraud is too easy (XGBoost reaches 0.99 AP), so it cannot rank foundation models. It was dropped as a benchmark after Nov 19, 2026.

## Reproduce (from the repository root)

```bash
for part in train validation test; do
  PYTHONPATH=vendor/pragmatiq .venv/bin/python pragmatiq-benchmark/generate.py "$part" --workers 6
done
for part in train validation test; do
  .venv/bin/python pragmatiq-benchmark/prepare.py "$part"
done
PYTHONPATH=vendor/pragmatiq .venv/bin/python pragmatiq-benchmark/benchmark.py
.venv/bin/python pragmatiq-benchmark/neural.py
.venv/bin/python pragmatiq-benchmark/audit.py
```

The three simulated worlds use different seeds and an 18-month calendar. The configured 4% rate is the share of **customers** hit by an account takeover; the share of fraudulent **card payments** is about 0.14% in the test world.

## Files

- [generate.py](generate.py): world size and seeds. Raw files go to `data/{train,validation,test}/` (not committed). A local id such as `u_00000000` can reappear in another world as a different simulated customer.
- [prepare.py](prepare.py): turns events into three card-payment tables. The generator's label file lists every positive but only a few negatives per user, so negatives are completed with payments not linked to any declared positive.
- [benchmark.py](benchmark.py): trains detectors from scratch on the same 500,000 rows. Customer and merchant ids are only used to build history; history windows exclude the current transaction and anything at the same timestamp.
- [neural.py](neural.py): a neural network trained from random weights on the same inputs (`results/neural_metrics.json`).
- [audit.py](audit.py): re-checks the saved scores and scores only each customer's first fraudulent payment (`results/first_fraud_audit.json`).
- `results/metrics.json`: scores, validation choice and library versions. Prediction files (`*.npz`) are not committed (size).
- [references/ibm_metrics.json](references/ibm_metrics.json): copy of the IBM run used for comparison (keys `refitted_4h_plus_personal`, `frozen_4h_plus_personal`).

## Results

| Model | Test AP | 100k draw (112 frauds) |
|---|---|---|
| **XGBoost, payment fields + account history** (best on validation, 0.9888) | **0.9869** (ROC AUC 0.99998) | **0.9908**, 98 of the top 100 alerts are fraud |
| CatBoost + history | | 0.9854 |
| Neural network | | 0.9677 |
| Rank blend | | 0.9352 |

**First-fraud audit.** The full XGBoost keeps 0.9828 AP on each customer's first fraud. A variant that only sees past behaviour and relative amount drops from 0.6085 to **0.0422**: almost all of the signal comes from the current payment's fields (category, currency, country, channel, hour, absolute amount), which the simulator makes easy to spot.

## IBM vs PRAGMATIQ recipes

```bash
PYTHONPATH=vendor/timestral/src:scripts HF_HUB_OFFLINE=1 .venv/bin/python pragmatiq-benchmark/forecast.py
.venv/bin/python pragmatiq-benchmark/embed.py
OMP_NUM_THREADS=5 .venv/bin/python pragmatiq-benchmark/transfer.py
OMP_NUM_THREADS=4 .venv/bin/python pragmatiq-benchmark/transfer.py --raw-only
.venv/bin/python pragmatiq-benchmark/compare.py
```

- `forecast.py`: Timestral 4 h and 24 h forecasts, using only periods before each horizon.
- `embed.py`: 64-dimensional embeddings learned by masked reconstruction of the payment and up to three earlier payments.
- `transfer.py`: retrains detectors and score blends; validation customers are split between tree tuning and blend fitting, and merchant/sector fraud rates exclude the evaluated customer group.
- `compare.py`: checks predictions on the same sample and writes `results/cross_dataset.json`.

## Independent 2M-payment test

A fourth world (seed 87204) is held out. The draw fixes the fraud count to the IBM fraud rate on 2 million payments; the alert threshold is chosen on validation for 90% recall and applied unchanged. Results: `results/pragmatiq_test_2m.json`.

```bash
PYTHONPATH=vendor/pragmatiq .venv/bin/python pragmatiq-benchmark/generate.py test_2m --workers 7
.venv/bin/python pragmatiq-benchmark/prepare.py test_2m
PYTHONPATH=vendor/timestral/src:scripts HF_HUB_OFFLINE=1 .venv/bin/python pragmatiq-benchmark/forecast.py test_2m
.venv/bin/python pragmatiq-benchmark/embed.py --test-2m
OMP_NUM_THREADS=5 .venv/bin/python pragmatiq-benchmark/transfer.py --test-2m
```
