# 12. Fraud foundation-model transfer to Berka credit risk

**Dates:** Dec 7, 2026 · **Status:** tested · **Outcome:** dropped for this Berka transfer setup

## What was tested

Whether IBM transaction-model embeddings, including the high-performing fraud-fine-tuned causal Transformer, transfer to credit-risk prediction on completed Berka loans. The comparison includes the same-size GRU, pretrained and fraud-fine-tuned checkpoints, a matched amount/calendar baseline, and loan/history aggregates.

## Architecture and inputs

The causal Transformer has four decoder blocks and 256-dimensional token embeddings. The matched GRU has two recurrent layers and a 512-dimensional hidden state. Both encoders were frozen; only a standardized logistic-regression head was fit for Berka. Berka histories expose only three compatible transaction fields to the IBM vocabulary: within-account amount rank, weekday, and month. The latest eight transactions before loan origination form each account history. Other transaction fields are padding tokens. The model was fine-tuned on IBM fraud labels, not Berka credit outcomes.

## Data and protocol

- PKDD'99 Berka completed loans only: A (repaid) vs B (not fully repaid), 234 loans and 31 B outcomes.
- Identical repeated 5-fold stratified cross-validation (25 outer folds) for all methods. Logistic-regression regularization was selected inside each training fold with 3-fold AP search.
- AP is average precision. The random-ranking reference is 31/234 = 0.132. Fold SDs are reported in the metrics file; overlapping folds mean they are not confidence intervals.
- The chronological final 20% contains only 3 defaults, so this cohort cannot give a reliable future-period estimate.

## Key results

| Method | AP | ROC-AUC |
|---|---:|---:|
| Amount/calendar baseline | 0.366 ± 0.123 | 0.574 |
| Loan/history aggregates | **0.571 ± 0.130** | **0.801** |
| Pretrained Transformer embedding | 0.231 ± 0.068 | 0.542 |
| Fraud-fine-tuned Transformer embedding, 3-seed mean | 0.204 (seed SD 0.006) | about 0.521 |
| Aggregates + fraud-fine-tuned Transformer embedding, 3-seed mean | 0.403 (seed SD 0.036) | about 0.683 |
| Fraud-fine-tuned GRU embedding, 3-seed mean | 0.213 (seed SD 0.001) | about 0.526 |
| Aggregates + fraud-fine-tuned GRU embedding, 3-seed mean | 0.381 (seed SD 0.005) | about 0.669 |

The three individual Transformer embedding APs are 0.196, 0.211, and 0.204; aggregates plus those embeddings score 0.400, 0.449, and 0.360. The corresponding GRU scores are 0.211, 0.214, and 0.213 for embeddings, and 0.384, 0.373, and 0.386 with aggregates. The fraud-fine-tuned Transformer was excellent on IBM fraud detection, but these results show no comparable transfer gain for Berka credit risk. In this small cohort, adding either fraud-trained embedding lowers AP versus aggregates alone.

## Scripts and results

- [`r3_berka_transfer.py`](../../scripts/r3_berka_transfer.py) evaluates pretrained and three fraud-fine-tuned seeds for each architecture.
- [`fraud_finetuned_transfer.json`](../../results/r3/berka/fraud_finetuned_transfer.json) has exact AP, ROC-AUC, per-fold SD, checkpoint paths, and protocol.
- The earlier frozen-probe extraction in [`r3_berka_foundation.py`](../../scripts/r3_berka_foundation.py) is a separate representation choice; its embedding values are not directly comparable to this final-state sequence embedding probe.

## Next

Do not treat these embeddings as a Berka credit model. If this transfer question remains important, test a Berka-specific input adapter or fine-tuning approach with richer account-history fields, while keeping the small-sample limitation explicit. A larger chronological evaluation requires more default outcomes.
