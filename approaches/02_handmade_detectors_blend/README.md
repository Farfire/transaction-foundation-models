# 02. Hand-made detectors and a learned blend

**Dates:** Nov 18, 2026 · **Status:** dropped (beaten by sequence models from Nov 20)

## What was tested
Simple, explainable fraud signals, each scored alone, then combined.

## Architecture in plain words
- **Merchant fraud rate**, smoothed toward the global rate: `(F + 500 p0) / (N + 500)`, with histories at least 30 days old (an assumed confirmation delay).
- **Hour-of-week fraud rate**, **volume gap** (purchases in the last hour vs the same slot in previous weeks), **bursts** (counts over 1 h / 1 day / 1 week per account and card), **spending habits** (unusual amount, new merchant).
- Three tree models: XGBoost on the 12 encoded fields, XGBoost and CatBoost with history.
- **Learned blend**: a logistic regression on the logits of the 8 detectors, fitted on months before the test. It may give negative weights when a detector carries different information once the others are known.

## Data and protocol
NVIDIA protocol; test on the 2.44M rows (2,724 frauds); blend weights fitted on earlier months.

## Key scores (AP, frauds in the top 2,442 alerts)
| Detector | AP | Top 2,442 |
|---|---|---|
| Each hand-made signal | 0.001–0.024 | 2–134 |
| XGBoost, 12 fields | 0.210 | 715 |
| XGBoost / CatBoost with history | 0.101 / 0.169 | 403 / 543 |
| Equal-weight mean of 8 / weighted mean | 0.194 / 0.219 | 578 / 628 |
| **Logistic blend of 8 detectors** | **0.3168** | **893** |

## Side experiment: Timestral-5M on hourly counts
A pretrained time-series forecaster predicts each account's hourly purchase count; the forecast gap is the fraud score. On 128 accounts (232,918 purchases): AP 0.0011 vs 0.0012 for a simple rule. **No signal.**

## Scripts
[`fraud_signals.py`](../../scripts/fraud_signals.py), [`fraud_ensemble.py`](../../scripts/fraud_ensemble.py), [`fraud_diagnostics.py`](../../scripts/fraud_diagnostics.py), [`fraud_timestral.py`](../../scripts/fraud_timestral.py), [`fraud_forecast_comparison.py`](../../scripts/fraud_forecast_comparison.py). The PRAGMATIQ simulator checks ([`pragmatiq_holdout.py`](../../scripts/pragmatiq_holdout.py), [`pragmatiq_fraud.py`](../../scripts/pragmatiq_fraud.py)) and the full benchmark ([`pragmatiq-benchmark/`](../../pragmatiq-benchmark/README.md), Nov 19) showed the simulator's fraud is too easy (XGBoost 0.99 AP), so it was not used to rank models. Results: `results/fraud_*.json`.
