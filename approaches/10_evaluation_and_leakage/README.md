# 10. Evaluation protocols and leakage audit

**Dates:** Nov 20 (random-split check), Nov 26–28, 2026 · **Status:** done; chronological kept as the headline, expanding-window walk-forward pending

## What was tested
How much the score depends on the split, whether anything leaks, and why some years score lower.

## Protocols
| Protocol | What it measures | Weakness |
|---|---|---|
| **Chronological** (main 2.44M test) | train on the past, predict the future, as in deployment; comparable to NVIDIA | one period only (late 2018 – 2019) |
| **Rolling-origin** (also called walk-forward validation) | the same, repeated over test years 2008 / 2011 / 2014 / 2016 | as run, trains on only 10 months |
| **Grouped by user** | customers never seen in training | training users include later years; 94.6% of test rows are at merchants seen in training |
| Random split | nothing useful | leaks the future: CatBoost 0.842 vs 0.305 chronological |

## Key scores (GRU h512, 20k steps)
| Protocol | Test AP |
|---|---|
| Chronological (40k steps, reference) | 0.888 |
| **Grouped by user** (4.86M rows, 5,830 frauds) | **0.753** |
| Rolling-origin 2016 / 2014 / 2011 / 2008 | 0.759 / 0.855 / 0.799 (55 frauds: noise) / 0.630 |

**Leakage audit: all checks pass.** Labels are not in the 12 token fields; test ids match the fixed digests; fit / validation / test ids are disjoint and time-ordered; pretraining windows end before the fit cutoff; histories hold strictly earlier events of the same customer / merchant (200k sampled rows per split); no grouped-test user is in the pretraining corpus.

**Why some years score lower (Nov 28, analysis only).** The model is strongest on fraud bursts: once a card has one fraud, the next ones look alike. Years with short bursts (2016: 4.5 frauds per victim) or many first-time victims (2008: only 55% of victims had an earlier fraud) score lower; 2008 also had the least pretraining data (4.7M events vs 17–20M). AP is not comparable across years with very different fraud rates.

**Recommendation.** Keep chronological as the headline; back it with an **expanding-window walk-forward** over 2004, 2007, 2010, 2013, 2016 (not yet run); report grouped-by-user only as a new-customer caveat.

## Scripts
[`r4_leak_audit.py`](../../scripts/r4_leak_audit.py) → [`results/r4/leak_audit.json`](../../results/r4/leak_audit.json), [`r4_why_years.py`](../../scripts/r4_why_years.py), [`r3_catboost_hypotheses.py`](../../scripts/r3_catboost_hypotheses.py) (random-split check), splits in [`r3_colab_train.py`](../../scripts/r3_colab_train.py) `--split group:K:F | rolling:T`.

## Dec 2 input audit

NVIDIA tokenization maps raw Italy to the common `XX` state category. On the fixed test, raw Italy gives 0.764089 AP, while `XX` and ZIP `000` each give 0.008302. At the original alert budget, transformer seed 42 detects 84.2% of frauds without an earlier same-card fraud in the previous 24h and 83.8% with one. [Fraud variable audit](../../meetings/03_2026-11-19_to_2026-12-03/reports/fraud-variables/README.md)
