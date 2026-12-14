# 15. Home Credit static baseline

Test whether Home Credit Model Stability can support a larger chronological credit risk benchmark. Use the labeled training release of the [Home Credit competition](https://www.kaggle.com/c/home-credit-credit-risk-model-stability/data), repackaged in this [community dataset revision](https://huggingface.co/datasets/deburky/home-credit-credit-risk-model-stability-full/tree/7d68ac27b1b5b122fb3022fe78af86c0ec944a8e). The benchmark uses nine application fields describing requested terms and income. It excludes case IDs, decision dates, disbursement information, and pre-aggregated history. The mirror documents some sources refreshed after the decision. Raw histories must be audited before a sequence experiment.

Split by published decision week. Fit on weeks 0 to 63, select regularization or number of tree leaves on weeks 64 to 77, then score weeks 78 to 91. Logistic regression fits imputation and scaling in the training split. Histogram gradient boosting handles missing values directly. This split orders decision dates. The competition defines the label after an unspecified observation period, so the benchmark does not establish that each training outcome was known at the next cutoff.

[Script](../../scripts/r4_home_credit_static.py) · [metrics](../../results/r4/home_credit_static.json). Keep as a static reference for matched comparisons using the same cohorts and input allowlist.

## Results (Dec 14, 2026)

- Training: 1,282,082 cases, 42,524 defaults. Validation: 92,870 cases, 2,255 defaults. Test: 151,707 cases, 3,215 defaults (2.12% prevalence).
- Logistic regression, selected regularization parameter 0.1: validation average precision 0.043483, test 0.038950, test area under the receiver operating characteristic curve 0.585900.
- Histogram gradient boosting, selected 15 leaves: validation average precision 0.055559, test 0.051971, test area under the receiver operating characteristic curve 0.652078.
- Boosting improved ranking on the same nine static features and roughly doubled the random-ranking reference. These scores establish a reference for an incremental history test. The next comparison needs the original linked records and a strict pre-decision filter.
- HubIA DGX Slurm job 13773, CPU estimators in the SIA environment. Both results were copied back and checked.
