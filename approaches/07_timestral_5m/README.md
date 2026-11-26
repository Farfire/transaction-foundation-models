# 07. Timestral-5M

**Dates:** Nov 26, 2026 (Colab T4) · **Status:** dropped (no fraud signal)

## What was tested
Whether a pretrained time-series foundation model can be adapted to card transactions, for forecasting and for fraud.

## Architecture in plain words
**Timestral-5M**, Mistral's 5M-parameter time-series forecaster (patch 32, 8 blocks). Each card becomes 7 numeric series: amount, time gap, hour, online, new merchant, new city, error. Adaptation variants: zero-shot, head only, L2-SP, LoRA r8, full fine-tuning. For fraud, an MLP head reads the 7 × 192 hidden states.

## Data and protocol
Forecasting: test period, 200k events, pinball loss of the next transaction. Fraud: recent protocol (see approach 06).

## Key scores
| Run | Score |
|---|---|
| Forecasting pinball loss: zero-shot / head-only / L2-SP / LoRA r8 / full fine-tuning | 0.1133 / 0.1123 / 0.1111 / 0.1074 / **0.1049** |
| Forecast "surprise" as a fraud score | AP 0.005 on 100k (no signal) |
| Fraud classification, LoRA + MLP head | val AP 0.14 at most (vs GRU 0.91); stopped, no test score |

Fine-tuning helps forecasting, but numeric series lose the categorical fields (merchant, MCC) that carry the fraud signal.

## Scripts
[`r4_timestral_export.py`](../../scripts/r4_timestral_export.py), [`r4_timestral.py`](../../scripts/r4_timestral.py), and an interactive zero-shot demo in [`tools/timestral_playground/`](../../tools/timestral_playground/).
