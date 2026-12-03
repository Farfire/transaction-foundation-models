# 03. Trees: XGBoost vs CatBoost

**Dates:** Nov 20 and Nov 25, 2026 · **Status:** kept as the tree baseline (CatBoost, native categories, past-only behaviour features)

## What was tested
Which gradient-boosted tree library and which inputs work best on a clean chronological split, and whether a much higher CatBoost score reported with another protocol can be reproduced.

## Architecture in plain words
XGBoost and CatBoost classifiers on (a) raw fields, (b) the 12 NVIDIA-encoded fields with CatBoost's native categorical handling, (c) fields plus account-history features; and a rank blend of the best two.

## Data and protocol
**Trees protocol**: 1M training rows, 500k validation rows (415 frauds), tests 100k and 2.44M.

## Key scores (AP on 100k / 2.44M)
| Model | AP |
|---|---|
| XGB raw fields | 0.108 / 0.124 |
| **CatBoost, 12 encoded fields, native categories** | 0.211 / **0.305** |
| XGB + history without fraud rates | 0.283 / 0.229 |
| Rank blend of the two best | 0.252 / 0.303 (992 frauds in top 2,442) |

**Leakage check.** A reported CatBoost AP around 0.35 was not reproduced on the chronological split. A **random split** gives CatBoost 0.842: random splits leak the future (fraud bursts on the same card land on both sides). See approach 10.

## Nov 25 rebuild: past-only behaviour features, recent rows (logged Nov 28)
CatBoost on the encoded fields plus features computed only from strictly earlier events (first visit to a merchant or city, online and error counts, counts and gaps per card / user / merchant). It is fitted on rows up to 2018-02 and chosen on 2018-03 → 2018-10 (1,526 frauds), then refit on the whole validation period.

| Pick | Val AP | 100k | 2.44M (top 2,442) |
|---|---|---|---|
| **Best on validation** (all history features) | 0.991 | 0.879 | **0.860** (2,134) |
| Fields-only reference | 0.984 | 0.906 | 0.899 (2,213) |

The label-shuffle control and the brute-force feature check pass. **Artefact:** "merchant state = Italy" alone scores 0.764 AP on the 2.44M test. Results: `results/r3/catboost/`; details in [RESULTS.md](../../RESULTS.md).

## Scripts
[`r3_trees.py`](../../scripts/r3_trees.py) (stages A–H), [`r3_catboost.py`](../../scripts/r3_catboost.py), `r3_cat_*.py`, [`r3_catboost_hypotheses.py`](../../scripts/r3_catboost_hypotheses.py), [`r3_hist_features.py`](../../scripts/r3_hist_features.py), queues `r3_queue_trees*.sh`. Results: `results/r3/trees/`, `results/r3/catboost/`, `results/r3/trees_rank_blend.json`, `results/r3/catboost_hypotheses.json`.

## Dec 2 input audit

The selected model catches zero of the 151 non-Italy frauds at the 2,442-alert test budget (AP 0.000487 outside Italy). The archived validation fit drops AP from 0.984960 to 0.558038 without the six-field current-transaction group. [Fraud variable audit](../../meetings/03_2026-11-19_to_2026-12-03/reports/fraud-variables/README.md)
