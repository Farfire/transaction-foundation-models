# Project status, December 3, 2026

## Executive summary

This project compares pretrained transaction-sequence models with tree-based fraud classifiers. On IBM TabFormer, the best model is a 6.15-million-parameter causal transformer with **0.948 ± 0.002 AP** across three fine-tuning runs. A GRU with 6.09 million pretraining parameters reaches **0.889 AP** across three runs. Both models learn from transaction history, then fine-tune their full encoder and fraud-classification head.

To rebuild the data, evaluate the published checkpoints, or run training, see the [reproduction guide](../reproduce/README.md).

To rebuild the data, evaluate the published checkpoints, or run training, see the [reproduction guide](../reproduce/README.md).

The result is a benchmark finding, not evidence of production fraud performance. IBM TabFormer is synthetic, and one simulator rule accounts for most fraud in the main test period. A real, labeled holdout is needed to estimate performance on bank transactions.

## What is in this folder

| Path | Contents |
|---|---|
| [`SIA_presentation.pdf`](../SIA_presentation.pdf) | French project presentation, 24 slides. |
| [`presentation/main.tex`](presentation/main.tex) and [`presentation/assets/`](presentation/assets/) | An earlier LaTeX source revision and its chart/logo assets. The root PDF is the final 24-slide deck. |
| [`experiments.md`](experiments.md) | Tested approaches, key scores, and their status. |
| [`models/`](models/README.md) | Six final checkpoints, model architecture code, and checkpoint metadata. |

## Dataset and evaluation

The main corpus is IBM TabFormer, a synthetic card-transaction dataset with about 24.4 million transactions spanning 1991–2020. The main chronological test contains **2,442,795 transactions and 2,724 frauds** from October 2018 through February 2020. A separate 100,000-row test subset is also reported.

For the main sequential-model protocol, self-supervised pretraining uses transactions dated before March 1, 2018. Supervised training uses recent labeled rows through February 2018 plus 5% of a 1-million-row older sample. Validation covers March–October 2018 and contains about 1.06 million rows and 1,526 frauds. The chronological test is kept for scoring.

**Test-selection caveat:** the final 5% old-row fraction was retained after comparing its test performance. In the 14,000-step GRU sweep, 0% old rows scored better on validation, while 5% scored better on the test. The test therefore informed this protocol choice. Treat the headline scores as results on this benchmark and protocol, not as a strictly untouched estimate.

Average precision (AP) is the area under the precision-recall step curve. It is useful when fraud is rare. The test fraud prevalence is about 0.11%, which is also the expected AP of a constant random ranking. The primary alert comparison takes the top **2,442** scores, about 0.1% of the test set.

## Main results

| Model or reference | Validation AP | 100k test AP | 2.44M test AP | Notes |
|---|---:|---:|---:|---|
| Causal transformer, 3 fine-tuning seeds | 0.965 ± 0.003 | 0.939 ± 0.004 | **0.948 ± 0.002** | All three fine-tuning runs start from one shared pretrained checkpoint. Test AP by seed: 0.946, 0.947, 0.949. |
| GRU, 40k pretraining steps, 3 runs | 0.910–0.917 | 0.881–0.892 | **0.886–0.892**; mean 0.889 | Test alerts catch 2,098–2,133 frauds in the top 2,442. |
| CatBoost with past-only history features | 0.991 | 0.879 | **0.860** | Selected by validation AP; 2,134 frauds in the top 2,442. |
| Masked transformer, same size and 20k steps | 0.903 | 0.811 | 0.848 | Bidirectional encoder trained to reconstruct masked fields. |
| GRU, 20k pretraining steps | 0.877 | 0.826 | 0.856 | Matched size and protocol to the transformer comparison. |
| XGBoost on 12 encoded fields | — | — | 0.210 | No sequence encoder. |
| NVIDIA encoder embeddings plus XGBoost | — | — | 0.2455 | Different 2.34-million-row subset; not directly comparable to the 2.44M results. |

The fields-only CatBoost reference reaches 0.899 AP on the full test, but it was not chosen by validation. It is reported as a reference, not as the selected CatBoost result.

### Fraud-variable audit

A frozen-checkpoint analysis on the same chronological test found that raw Italy flags 3,181 transactions, including 2,573 frauds, and reaches 0.764 AP by itself. The model's shared `XX` state token is different: it groups missing and out-of-vocabulary states, and its standalone AP is 0.0083. Outside raw Italy, the transformer seeds reach 0.714–0.799 AP on 151 frauds; GRU seeds reach 0.455–0.465; the selected CatBoost reaches 0.00049 and catches none at the fixed alert budget.

Weighted field and history perturbations used 311 sampled test rows. Their AP changes are diagnostic and are not estimates of full-test performance. Replacing correlated fields can create unusual input combinations. Removing history at inference does not estimate a model retrained without history. The tests used existing checkpoints; no feature-removal retraining or real-data validation was performed.

## How the two sequence models work

Each transaction is represented by 12 categorical tokens in a fixed vocabulary of 6,252 IDs: amount bucket, hashed merchant, industry, merchant category code (MCC), hour, weekday, month, card index, channel, ZIP3, state, and customer ID. Each token is embedded in 256 dimensions.

The model processes two separate sequences for every payment:

1. Up to eight earlier transactions for the customer, followed by the current payment.
2. Up to eight earlier transactions for the merchant, followed by the same payment.

It encodes each sequence separately, concatenates the two resulting embeddings, and sends them to a multilayer perceptron (MLP) that outputs one fraud logit. Applying a sigmoid to the logit gives a ranking score; it is not calibrated as a fraud probability.

### GRU

The gated recurrent unit (GRU) sums the 12 token embeddings for each event and reads events in time order. It has two recurrent layers with 512 hidden units each. The GRU pretraining model, including its next-event prediction head, has 6,094,080 parameters, reported as 6.09M. It was pretrained for **40,000 optimizer steps** to predict the 12 fields of the next event from 17-event windows drawn from customer and merchant histories. The pretraining corpus contains about 20.9 million earlier transactions.

During supervised fine-tuning, the full GRU encoder and MLP classification head are trained on the recent protocol. The fine-tuning batch size was 1,024; the encoder learning rate was 2e-5 and the classification-head learning rate was 5e-4. Three runs produced test APs of 0.888, 0.886, and 0.892.

### Causal transformer

The transformer uses four decoder blocks, model dimension 256, four query heads, two key/value heads, rotary position embeddings, RMS normalization, and a gated feed-forward layer of width 704. Causal self-attention lets each token use only earlier positions. The transformer pretraining model, including its next-field prediction head, has 6,152,448 parameters, reported as 6.15M.

It was pretrained for **20,000 optimizer steps** on the same next-event field-prediction task. Fine-tuning updates the full encoder and the MLP fraud head. The three fine-tuning runs share one pretrained checkpoint, so the reported ±0.002 spread measures fine-tuning variation, not variation across independent pretraining runs.

For both models, the final hidden state for each stream is used as that stream's embedding. The two embeddings are concatenated before the fraud head. The checkpoint files and strict-load architecture are documented in [`models/README.md`](models/README.md).

## Other approaches tested

The [approach index](experiments.md) also records frozen-embedding baselines, hand-built signals, masked modeling, PRAGMA-inspired objectives, Timestral forecasting, simulator transfer tests, and alternative evaluation splits. Those experiments help explain why the causal transformer and GRU became the main results. They do not establish that the models transfer to real financial data.

## Limitations and next steps

- The benchmark is synthetic. The Italy merchant-state rule identifies 94.5% of test frauds, so strong results partly reflect dataset construction.
- Test results are reported on a fixed cohort, but the 5% old-row choice used test information.
- The three transformer fine-tuning seeds share the same pretrained weights.
- Unseen-customer and rolling-year checks were run for the GRU only. The unseen-customer result is 0.753 AP; those protocols have not yet been extended to the causal transformer.
- The project has no validated real-data holdout with confirmed fraud labels.

The next evaluation should use a labeled real-data holdout, extend the unseen-customer and rolling-year protocols to the transformer, and document an operational alert budget with the SIA team.
