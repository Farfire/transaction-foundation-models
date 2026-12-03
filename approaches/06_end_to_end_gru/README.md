# 06. End-to-end fine-tuned GRU

**Dates:** night of Nov 25–26, 2026 (Colab L4) · **Status:** kept as the best GRU (0.889 AP)

## What was tested
Fine-tuning the whole pretrained GRU on the fraud label, instead of feeding frozen embeddings to XGBoost, with much longer pretraining and a new "recent" protocol.

## Architecture in plain words
GRU h512, 2 layers, token size 256 (**6.09M parameters**), pretrained by next-event prediction on 17-event customer and merchant windows. Fine-tuning feeds 8 earlier events + the target event on each stream, and an **MLP head** predicts fraud. The whole network is trained end to end.

## Data and protocol
**Recent protocol**: train on every row up to 2018-02 plus a fraction of the old 1M sample ("old rows"); validate on 2018-03 to 2018-10 (1.06M rows, 1,526 frauds); test 100k and 2.44M. Choices on validation only.

## Key scores
| Run | Val AP | 2.44M AP |
|---|---|---|
| Pretraining 1.2k / 14k / 40k steps (5% old rows) | | 0.760 / 0.860 / **0.888** |
| Old rows 100% / 20% / 5% / 0% (14k steps) | 0.688 / 0.837 / 0.888 / 0.921 | 0.696 / 0.807 / 0.860 / 0.788 |
| **40k steps, 5% old rows, 3 seeds** | 0.910–0.917 | **0.886–0.892** (2,098–2,133 frauds in top 2,442) |
| GRU hidden 1024, 20k steps | 0.876 | 0.848 |
| 16-event history instead of 8 | | 0.861 vs 0.860 |
| XGB head on the fine-tuned embeddings | | 0.615 (worse) |
| Ensemble chosen on validation | 0.957 | 0.880 |

End-to-end fine-tuning took the 2.44M AP from 0.46 to **0.889** (3-seed mean). Longer pretraining mattered more than anything else.

## Scripts
[`r3_colab_export.py`](../../scripts/r3_colab_export.py) (builds `data/colab/ibm_events.npz`), [`r3_colab_train.py`](../../scripts/r3_colab_train.py) (pretraining, fine-tuning, probes; resumable), [`r3_probe.py`](../../scripts/r3_probe.py), [`r3_ensemble.py`](../../scripts/r3_ensemble.py), [`r3_overnight_figs.py`](../../scripts/r3_overnight_figs.py). Report: [`results/r3/OVERNIGHT-RECAP.md`](../../results/r3/OVERNIGHT-RECAP.md), figures in `results/r3/overnight/figs/`.

## Dec 2 input audit

On the weighted perturbation sample, removing both histories drops the 40k-step seed 42 model from 0.974295 to 0.386673 AP. Joint current state and ZIP3 replacement gives 0.117641. The three 40k-step seeds score 0.454789–0.464590 AP outside raw Italy on the fixed test. [Fraud variable audit](../../meetings/03_2026-11-19_to_2026-12-03/reports/fraud-variables/README.md)
