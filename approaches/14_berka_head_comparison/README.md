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

## Dec 14 timing and individual explanations

On the same repeated folds, loan amount, term and installment alone reached 0.338272 average precision and 0.629100 area under the receiver operating characteristic curve. The same logistic model with full account summaries reached 0.571353 and 0.801319. The gap supports testing account history on larger data. These folds reuse loans across repetitions.

An independent check of linked transactions found 55 loan-day records across 40 accounts, all excluded by the strict pre-loan rule. At the final chronological cutoff (November 19, 1996), 187 earlier loans included 28 eventual non-repayments. Only 77 loans, including nine non-repayments, were scheduled to mature before that cutoff. Scheduled maturity is a proxy for when the final outcome might have been observable. The last 47 loans include just three non-repayments. The grant date records issuance, not a separately timestamped application or credit decision.

In one held-out non-repaid loan from the first split, the 90-day mean balance of 19,988.68 Czech koruna raised the fitted score by 0.769 log-odds units relative to the training mean. Low balance variability lowered it by 0.690. The contributions exactly decompose the fitted score across all features. Correlated balance features make single-feature attributions conditional on the fitted model. The class-weighted scores are not calibrated probabilities.

[Audit script](../../scripts/r4_berka_timing.py) · [metrics and both individual examples](../../results/r3/berka/berka_timing.json). The external frozen checkpoint was trained on IBM data, not on Berka holdout rows.
