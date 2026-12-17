# 21. Home Credit 2018: all application fields, history tables and installment encoders

Status: run complete (Dec 17, 2026, Colab A100 80 GB, one seed). Same stratified 60/20/20 split (seed 42) as approach 16, so scores compare with its 0.125 AP. **Not chronological.** Choices use validation AP only.

**Inputs:** all application fields except the mirror-added `application_date` (unverified); 8 engineered ratios (credit/income, annuity/income, EXT_SOURCE mean/std/product, ...); installment statistics (delay, paid ratio, payment, late share, shortfall) over the last 8, 32 and all payments made before the application; bureau, POS_CASH and credit-card aggregates. `previous_application` returns HTTP 404 from the mirror and is skipped.

**Sequence encoders:** GRU and causal Transformer over the last 64 installments (7 per-event features): label-free next-event pretraining, then supervised fine-tuning. The pretrained embedding (PCA 16) is added to LightGBM; fine-tuned scores are rank-blended.

## Results (test AP, 61,503 cases, 4,965 positive)

| Model | Val AP | Test AP |
|---|---|---|
| Approach 16 (4 fields + history, logistic regression) | – | 0.1253 |
| LightGBM, all application fields | 0.2406 | 0.2504 |
| + engineered ratios | 0.2489 | 0.2592 |
| + installment windows | 0.2591 | 0.2756 |
| + bureau, POS, credit card (**validation-selected**) | 0.2736 | 0.2874 |
| XGBoost, same features | 0.2675 | 0.2806 |
| L1-selected 41 / top-30 / top-80 | 0.259 / 0.262 / 0.271 | 0.271 / 0.272 / 0.280 |
| GRU / Transformer fine-tuned alone (installments only) | 0.160 / 0.155 | 0.159 / 0.157 |
| LightGBM all tables + GRU embedding | 0.2719 | 0.2895 |
| LightGBM app + GRU embedding (no installment stats) | 0.2608 | 0.2722 |

Reading: most of the gain comes from using every application field (0.125 → 0.250) and the history tables (→ 0.287). The installment embedding adds information when hand-made installment statistics are absent (0.259 → 0.272), but nothing on top of them. Metrics: [out_hc.json](../../results/r6/out_hc.json). Script: [`r6_home_credit_full.py`](../../scripts/r6_home_credit_full.py).
