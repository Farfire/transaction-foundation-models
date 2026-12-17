# 18. IEEE-CIS chronological fraud benchmark

Status: baseline prepared; no results recorded yet. The dataset predicts `isFraud` for online transactions. The first baseline uses the labeled transaction table, sorted by `TransactionDT`, with 60/20/20 chronological splits and timestamp ties kept together. Explicit transaction ID, card, address and email-domain columns are excluded as predictors. Anonymized features may still encode identities or information unavailable at prediction and require an audit. Identity-table features are excluded for this first benchmark.

LightGBM models use the same features and chronological partitions; model configurations are selected using validation average precision. The selected model is evaluated once on the final chronological segment. Training checkpoints and metrics are saved under the output directory after each configuration. [Script](../../scripts/r5_ieee_baseline.py).

The original IBM-trained Transformer, history construction, longer sequences, fine-tuning, and Home Credit tests are pending. Do not equate this baseline with the planned Transformer experiments or the Kaggle competition leaderboard.
