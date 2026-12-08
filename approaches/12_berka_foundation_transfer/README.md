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

## Berka data dictionary

The raw files used in this repo have 53 columns across eight tables. This is the schema of the local export. See the [original PKDD’99 guide](https://raw.githubusercontent.com/ldaniel/Predictive-Analytics/master/enunciation/PKDD%2799%C2%A0Discovery%C2%A0Challenge.pdf) for code values.

- **`trans` (9):** `trans_id` identifies the transaction, `account_id` is the account it belongs to, `date` is the posting day, `type` is the direction/type of entry, `operation` is how it happened (such as cash withdrawal or transfer), `amount` is its size, `balance` is the balance after posting, `k_symbol` is the purpose code (such as pension or loan payment), and `bank` and `account` identify the counterparty bank and account when recorded.
- **`loan` (7):** `loan_id` identifies the loan, `account_id` links to its account, `date` is the grant date, `amount` is the principal, `duration` is the term in months, `payments` is the monthly installment, and `status` is the observed repayment state. A and B are completed with and without full repayment respectively. C and D are still running, current or in debt respectively.
- **`account` (4):** `account_id` identifies the bank account, `district_id` identifies its branch district, `frequency` records statement frequency, and `date` is when the account opened.
- **`client` (3):** `client_id` identifies a person, `birth_number` encodes date of birth and sex, and `district_id` is their home district.
- **`disp` (4):** `disp_id` identifies the account relationship, `client_id` and `account_id` link the person and account, and `type` records owner or authorized user.
- **`card` (4):** `card_id` identifies the card, `disp_id` links to a person's account relationship, `type` is the card tier, and `issued` is the issue date.
- **`order` (6):** `order_id` identifies a standing payment instruction, `account_id` is the paying account, `bank_to` and `account_to` are the destination bank and account, `amount` is the payment amount, and `k_symbol` is the purpose code.
- **`district` (16):** A1 district code, A2 district name, A3 region, A4 population, A5–A8 municipal counts in ascending population bands, A9 city count, A10 urban share, A11 mean salary, A12/A13 unemployment rates in 1995/1996, A14 entrepreneurs per 1,000 residents, A15/A16 crime counts in 1995/1996. The four municipal size bands are below 500, 500–1,999, 2,000–9,999, and the 10,000-plus band.

The transfer benchmark joins each loan to one account. The aggregates summarize all of that account’s transactions strictly before origination and include the proposed loan terms and account age. The frozen fraud-tuned encoders consume at most the eight latest transactions. Their three populated slots are **within-account amount rank, weekday, and month**. Amount rank is the fraction of this account’s pre-loan transactions with an amount at or below the current row’s amount, quantized into seven bands. It uses the full pre-loan history even for early rows in the eight-event sequence, so it is available at origination but would need an event-time window for live transaction scoring.

The IBM tokenizer in [nvidia_port.py](../../scripts/nvidia_port.py#L64) uses six fixed dollar cutoffs (10, 50, 100, 500, 1,000, 5,000) for seven tokens. Berka reuses those token IDs with percentile semantics. The same checkpoint thus sees different numeric semantics across datasets. Raw customer ID, card index and merchant hash were features during IBM training, while the Berka adapter pads those slots. To measure transfer without identity shortcuts, train with those slots masked from the start and evaluate both a chronological split and a split with unseen customers or merchants. Hard bins discard distance within a bin and produce a discontinuity at its boundary. With a new checkpoint, compare a continuous scaled signed log amount projected to embedding space, or interpolation between neighboring learned embeddings, against the fixed-bin control.
