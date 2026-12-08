# 14. Berka downstream classifier comparison

Compare regularized logistic regression, shallow XGBoost and Random Forest on 22 loan and account aggregates alone or with frozen IBM Transformer or GRU embeddings. A fourth variant reduces only the embedding with PCA before logistic regression. The encoders use the published fraud-tuned seed 42 checkpoints. The input allowlist is amount rank, weekday and month. The script checks that all other slots are padding.

The cohort and folds match [approach 12](../12_berka_foundation_transfer/README.md): 234 completed loans, 31 B outcomes, 25 outer folds from five repeats of stratified five-fold CV. All tuning uses three inner training folds. Scaling and PCA are fit inside the training pipeline. The comparison uses one fixed checkpoint seed per architecture and cannot establish stability across encoder seeds or over time.

Script: [r4_berka_heads.py](../../scripts/r4_berka_heads.py). Metrics: [head_comparison.json](../../results/r3/berka/head_comparison.json). See [the Berka data dictionary](../12_berka_foundation_transfer/README.md#berka-data-dictionary) for the raw fields and amount mapping.

## Results

| Inputs | Head | Mean AP | Mean ROC-AUC |
|---|---|---:|---:|
| aggregates | logistic | 0.571353 | 0.801319 |
| aggregates | random_forest | 0.529346 | 0.793220 |
| aggregates | xgboost | 0.597603 | 0.793579 |
| transformer | logistic | 0.358430 | 0.662257 |
| transformer | pca_logistic | 0.571085 | 0.797922 |
| transformer | random_forest | 0.298944 | 0.630889 |
| transformer | xgboost | 0.573685 | 0.803012 |
| gru | logistic | 0.386395 | 0.671479 |
| gru | pca_logistic | 0.592208 | 0.817785 |
| gru | random_forest | 0.281545 | 0.616925 |
| gru | xgboost | 0.452856 | 0.710497 |

Aggregate-only XGBoost had the highest mean AP (0.597603). PCA plus logistic recovered most of the loss from full embeddings. GRU PCA plus logistic reached 0.592208 AP and the highest ROC-AUC (0.817785). Transformer PCA plus logistic reached 0.571085 AP. These small differences on overlapping folds and 31 positives do not establish an embedding gain.

Run on the Mac CPU with one compute thread, as authorized for this job. Runtime 81.4 seconds. Both checkpoint SHA-256 values matched the release manifest.
