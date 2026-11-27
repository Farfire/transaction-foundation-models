# 08. GRU size and old-row sweeps

**Dates:** Nov 26–27, 2026 (Colab L4, ~13 h overnight) · **Status:** done; 5% old rows kept, size found not to matter

## What was tested
Whether a bigger or differently shaped GRU helps, and how many old (pre-2017) rows to mix into fine-tuning.

## Architecture in plain words
The end-to-end GRU of approach 06, varying hidden size (128–768), layers (1–3) and token size (128/256); and the 40k-step h512 encoder fine-tuned with 0–50% old rows.

## Data and protocol
Recent protocol, end-to-end fine-tuning, 20k pretraining steps for the size sweep. Seeds 42/1/2 where marked.

## Key scores
| GRU shape (20k steps) | Parameters | Val AP | 2.44M |
|---|---|---|---|
| h128 L2 | 3.48M | 0.868 | 0.834 |
| h256 L2 | 4.06M | 0.885 | 0.862 |
| h256 L3 (3 seeds) | 4.45M | 0.897 | 0.838 |
| **h512 L1 (3 seeds)** | 4.52M | **0.904** | **0.860** |
| h512 L2 | 6.09M | 0.877 | 0.856 |
| h768 L2 (3 seeds) | 9.31M | 0.883 | 0.846 |

| Old rows (40k-step encoder, 3 seeds) | Val AP | 2.44M |
|---|---|---|
| 0% (1 seed) | 0.918 | 0.778 |
| 2% | 0.903 | 0.866 |
| **5%** | **0.914** | **0.889** |
| 10% / 20% / 50% | 0.885 / 0.851 / 0.834 | 0.861 / 0.838 / 0.825 |

The spread across shapes is about the seed noise (±0.01–0.02): **longer pretraining beats more capacity** (20k → 40k steps gave +0.03). 5% old rows is the best non-zero fraction on validation and test; 0% wins validation but loses 0.11 on test (an open validation/test mismatch).

## Scripts
[`r3_colab_train.py`](../../scripts/r3_colab_train.py) `--plans name:hidden:steps[:layers[:d[:arch]]]` and `--old-frac`, collected by [`r4_collect.py`](../../scripts/r4_collect.py) into [`results/r4/summary.json`](../../results/r4/summary.json). Report: [`results/r4/OVERNIGHT-RECAP.md`](../../results/r4/OVERNIGHT-RECAP.md).
