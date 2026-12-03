# 09. Causal transformer vs GRU

**Dates:** Nov 27, 2026 (Colab L4) · **Status:** **kept: current best model (0.946 AP; 3-seed mean 0.948 ± 0.002, Nov 28)**

## What was tested
The small transformer of approach 04, now pretrained 20k steps and fine-tuned end to end, against the same-size GRU, with identical windows, batch and fine-tuning.

## Architecture in plain words
A **causal Llama-like decoder** (token size 256, 4 blocks, RMSNorm, RoPE, grouped-query attention, SwiGLU; **6,152,448 parameters**). It reads the customer and merchant event windows as field tokens and is pretrained to predict the next transaction's 12 fields. It is then fine-tuned end to end with an MLP fraud head on 8 earlier events + the target event per stream. The masked variant is the same network, bidirectional, predicting 15% hidden fields.

## Data and protocol
Recent protocol, 5% old rows, 20k pretraining steps, end-to-end fine-tuning. 1 seed each.

## Key scores
| Model | Parameters | Val AP | 100k | 2.44M | Top 2,442 |
|---|---|---|---|---|---|
| **Causal transformer** | 6.15M | **0.966** | **0.937** | **0.946** | **2,288** |
| Masked transformer | 6.15M | 0.903 | 0.811 | 0.848 | 2,031 |
| GRU h512 L2 (same 20k steps) | 6.09M | 0.877 | 0.826 | 0.856 | 2,055 |
| GRU h512, 40k steps (previous best) | 6.09M | 0.910–0.917 | 0.881–0.892 | 0.886–0.892 | 2,098–2,133 |

The causal transformer beats the same-size GRU by **+0.09 AP** and causal beats masked modeling by **+0.10 AP** at equal size, steps and data. Cost: fine-tuning is about 8× slower than the GRU (~75 min per epoch on an L4). **Open:** only 1 seed; re-run 2 more seeds.

## Scripts
[`r3_fm.py`](../../scripts/r3_fm.py) (variants `causal`, `mlm_field`), wrapped by [`r3_colab_train.py`](../../scripts/r3_colab_train.py) `--plans ...:causal`. Results: [`results/r4/summary.json`](../../results/r4/summary.json), [`results/r4/OVERNIGHT-RECAP.md`](../../results/r4/OVERNIGHT-RECAP.md).

## Dec 2 input audit

Current ZIP3, merchant category and merchant identity show the largest marginal current-field effects. Removing both histories reduces sample AP from 0.991435 to 0.875549. The three seeds score 0.714160–0.799095 AP outside raw Italy on the fixed test. [Fraud variable audit](../../meetings/03_2026-11-19_to_2026-12-03/reports/fraud-variables/README.md)
