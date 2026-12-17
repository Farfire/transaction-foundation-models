# 18. IEEE-CIS chronological fraud benchmark

Status: baseline prepared; no results recorded yet. The dataset predicts `isFraud` for online transactions. The first baseline uses the labeled transaction table, sorted by `TransactionDT`, with 60/20/20 chronological splits and timestamp ties kept together. Explicit transaction ID, card, address and email-domain columns are excluded as predictors. Anonymized features may still encode identities or information unavailable at prediction and require an audit. Identity-table features are excluded for this first benchmark.

LightGBM models use the same features and chronological partitions; model configurations are selected using validation average precision. The selected model is evaluated once on the final chronological segment. Training checkpoints and metrics are saved under the output directory after each configuration. [Script](../../scripts/r5_ieee_baseline.py).

The original IBM-trained Transformer, history construction, longer sequences, fine-tuning, and Home Credit tests are pending. Do not equate this baseline with the planned Transformer experiments or the Kaggle competition leaderboard.

## 2026-12-17 result

Job 13933 completed in 3 minutes 19 seconds; the four configurations trained on 354,324 earlier transactions (11,988 fraud), were compared on 118,108 validation transactions (4,611 fraud), and the validation-selected configuration was evaluated once on 118,108 later transactions (4,064 fraud). The model used 381 transaction-table columns after excluding explicit transaction ID, card, address and email-domain fields. The identity table was not used. Categorical values were encoded using training categories only.

The 63-leaf, learning-rate 0.04 configuration, stopped at 232 iterations, had validation average precision 0.5688991759 and ROC-AUC 0.9080993320. On the later test it had average precision **0.4800975036** and ROC-AUC **0.8755828289**. Training loop early stopping monitors validation area under the ROC curve; configurations are selected using validation average precision. Test prevalence was 0.034409. See [the full result](../../results/ieee_cis/baseline.json).

This is a supervised tree baseline, not an IBM Transformer or LoRA experiment. Some anonymized features may represent identifiers or information unavailable at prediction; their provenance and possible leakage require audit. `TransactionDT` is a relative time offset, and the final chronological split is a subset of the labeled training release, not Kaggle's unlabeled test. Do not select follow-up features, hyperparameters or models using this now-observed test segment. Foundation-model transfer and longer histories remain pending.
