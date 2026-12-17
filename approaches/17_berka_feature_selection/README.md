# 17. Berka chronological feature selection

Exploratory comparison on completed A/B loans with the existing 22-feature builder. The outcome is B versus A. The November 19, 1996 cutoff holds out all loans from that date onward; training uses only earlier loans with scheduled maturity strictly before the cutoff. Scheduled maturity is a proxy, not the actual date the outcome became available. This previously examined holdout contains only three B loans and is not an independent final test. Earlier 60/20/20 splitting leaves too few matured validation cases, so no hyperparameters were tuned on the holdout.

Training: 77 loans, 9 B. Test: 47 loans, 3 B. Separate standardized logistic models use fixed regularization C=1, with no class weighting. The BIC variant uses forward selection by unpenalized training likelihood and Bayesian information criterion, starting with the intercept; it then fits a regularized logistic model to the chosen features. L1 uses fixed C=1. PCA uses four fixed components, fit on training only. These fixed settings are exploratory, not optimized. Feature selection, scaling, and PCA never fit on the test data.

| Model and inputs | Test average precision | Test ROC-AUC |
|---|---:|---:|
| Loan amount, duration, payment | 0.131481 | 0.621212 |
| All 22 loan and account features | 0.152385 | 0.416667 |
| BIC-selected four features | 0.128577 | 0.553030 |
| L1, 10 nonzero coefficients | 0.226703 | 0.727273 |
| PCA, four components | 0.169841 | 0.757576 |

BIC selected 90-day mean balance, loan amount, transaction amount standard deviation, and 90-day inflows. L1 retained loan amount, monthly payment, minimum balance, balance standard deviation, transaction amount standard deviation, negative balance count, last balance, account age, 90-day transaction count and 90-day mean balance. PCA components combine original features and do not identify individual useful features. No selection stability experiment was run.

These scores use a previously inspected test with only three positives. Do not select or declare a winner from them. They cannot establish generalization or feature importance. The earlier repeated stratified results use different training and evaluation and are not directly comparable.

Script: [r5_berka_feature_selection.py](../../scripts/r5_berka_feature_selection.py). Results: [berka_feature_selection.json](../../results/r3/berka/berka_feature_selection.json). HubIA Slurm job 13932, `interactive10`, outputs copied from persistent SIA storage.
