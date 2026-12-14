# 16. Home Credit installment history transfer benchmark

The [2024 Credit Risk Model Stability competition](https://www.kaggle.com/c/home-credit-credit-risk-model-stability/data) provides dated original history tables. The direct download request returned HTTP 401, and the community file used in approach 15 is already aggregated. This benchmark uses the separate [2018 Home Credit Default Risk community mirror](https://huggingface.co/datasets/mohameddhameem/home-credit-default-risk) to test whether paid installment sequences add information. It uses no application calendar dates from the mirror, whose added dates were not verified. The split is stratified by target across cases. It does not answer out-of-time generalization.

## Protocol

- Use the mirror's application training file and both installment payment parquet shards. Use all 307,511 labeled cases and fixed 60% training, 20% validation and 20% test splits, with seed 42.
- An installment enters only when its actual payment date is strictly before the current application, and its payment, due amount and scheduled payment date are present. Take up to eight latest qualifying rows. IDs are join and tie-break keys.
- Fit the same class of regularized logistic regression on (1) four numeric application fields, (2) those fields plus seven history summaries, and (3) those fields plus summaries and a frozen fraud-trained Transformer embedding compressed to eight principal components. Use the same cases for all variants, including cases with no history.
- Only within-window paid-amount rank enters the frozen encoder. Missing IBM fields are padding. This tests a narrow transfer adapter; none of the keys, event dates, installment due amounts, or delay measurements enter the encoder. The history summaries include delay and the ratio of sums of paid and scheduled amounts, so they have more information than the encoder.
- Fit preprocessing and principal components on training only. Pick regularization by validation average precision. Estimate the embedding's incremental test average precision with 200 paired case bootstrap replicates.

[Script](../../scripts/r4_home_credit_history.py) · [metrics](../../results/r4/home_credit_history_full.json).

## Results (Dec 14, 2026)

- Colab T4, separate SIA notebook. The public seed-42 checkpoint digest matched the release manifest. Tested 61,503 cases, 4,965 positive, with 184,506 training cases and 61,502 validation cases.
- Audited 11,591,592 linked payment rows, including 2,583 without a payment day. Zero known payment days fell on or after the decision. After filtering and taking at most eight rows, 291,635 applications had qualifying history and 2,243,487 payment rows were used.
- Application only: test average precision 0.108881, area under the receiver operating characteristic curve 0.580381.
- Plus history summaries: 0.125284 and 0.620270.
- Plus frozen embedding: 0.127704 and 0.623706.
- The embedding added 0.002420 average precision. The paired 95% case bootstrap interval is [0.001195, 0.003814]. This estimates test case sampling uncertainty for the fixed fitted models under independent case resampling. It does not account for different encoder seeds or shifts in time.
- Most of the gain came from explicit repayment history. The narrow frozen adapter adds some information on this benchmark. A chronological embedding test on the 2024 competition data remains open.

![Average precision by feature set across three separate credit risk cohorts](credit-risk-comparison.png)

The dashed lines show the positive outcome rate for each cohort. Compare models within each panel.
