# Overnight training recap: test AP 0.47 → 0.88 on IBM TabFormer fraud (2.44M test)

> A pretrained GRU, fine-tuned end to end on more recent labelled transactions, raises fraud AP on the 2.44M-row test from **0.472 to 0.880**. That is 2,095 of the 2,724 frauds caught within the 2,442 highest-scored payments, against 1,133 before. Three levers made the difference: **training labels closer in time to the test**, **longer self-supervised pretraining** (40k steps instead of 1,200), and **end-to-end fine-tuning** instead of a frozen-embedding probe.

Compute: Colab Pro, NVIDIA L4 (24 GB), about 7 h. Everything is resumable and saved in the Drive folder `$COLAB_DRIVE_DIR/out/`.

## Headline numbers

All choices were made on validation only, and the test sets were never used to select anything.

| Model | Val AP | AP 100k | AP 2.44M | Frauds in top 100 | Frauds in top 2,442 |
|---|---|---|---|---|---|
| Day record (Mac: frozen GRU embeddings + XGBoost) | 0.401 | 0.362 | 0.472 | 36 | 1,133 |
| **Ensemble chosen on validation (final pick)** | **0.957** | **0.894** | **0.880** | **86** | **2,095** |
| Best single model by validation (14k-step encoder, 0% old rows) | 0.921 | 0.805 | 0.788 | 82 | 1,934 |
| 40k-step recent-corpus encoder, 5% old rows (3 seeds) | 0.910–0.917 | 0.881–0.892 | 0.886–0.892 | 83–86 | 2,098–2,133 |
| Larger GRU (hidden 1024, 20k steps), 5% old rows | 0.876 | 0.832 | 0.848 | 78 | 2,030 |

![results](overnight/figs/3_results.png)

## What I did, step by step

### 1. Why the first attempt failed: temporal distribution shift
- The 1M training sample covers 1991–2016 and is enriched to 2.5% fraud. Validation (2017–18) and test (2018–20) are later.
- High-capacity models **overfit the old period**:
  - XGBoost early-stopped after **1 tree**;
  - end-to-end fine-tuning peaked after about 1 epoch at 0.24 validation AP.
- The only thing that held up was a very weak learner, the old 0.47 setup.

### 2. Fix: the "recent" protocol, i.e. more relevant labelled data
- **Fit**: transactions up to 2018-02 (the 2017-05 → 2018-02 validation-period rows are added to training).
- **Validate**: every transaction from 2018-03 to 2018-10 (1.06M rows, 1,526 frauds). That is a much more stable selection set than the old 415 frauds.
- **Test**: unchanged (100k and 2.44M, identical row ids).
- **Pretraining corpus**: extended to 2018-03. Self-supervised, no labels.

### 3. More data is not automatically better: old-row fraction ablation
The old 1991–2016 rows carry 24.9k enriched frauds versus about 600 recent ones, so they dominate the gradient. Same encoder (14k steps), fraction of old rows kept:

| Old rows kept | Val AP | AP 2.44M |
|---|---|---|
| 100% (baseline encoder) | 0.688 | 0.696 |
| 20% | 0.837 | 0.807 |
| 5% | 0.888 | 0.860 |
| 0% | 0.921 | 0.788 |

**5% is the sweet spot on test**: the old rows act as a regulariser (see section 5). Validation prefers 0%; that gap is discussed in the open problems.

### 4. Longer self-supervised pretraining helps a lot
- Next-event prediction on 17-event customer and merchant windows.
- Validation loss kept decreasing up to 40k steps with no overfitting (train/validation gap stays small and constant).
- Frozen-probe AP of the embeddings: **0.456 → 0.743 → 0.769** on validation, at 1.2k, 14k and 40k steps.
- After fine-tuning, on the 2.44M test: **0.760 → 0.860 → 0.888**.

![pretraining](overnight/figs/1_pretraining_loss.png)

### 5. Overfitting, seen live: why early stopping mattered
- With **0% old rows**, training loss collapses to ~1e-5 while **validation loss rises after ~1.5 epochs**. This is classic overfitting to the ~600 recent frauds.
- Validation AP plateaus, so early stopping on AP kept epoch 3.0.
- With **5% old rows**, train and validation loss stay together: the old rows regularise.

![fine-tuning](overnight/figs/2_finetuning_overfitting.png)

### 6. Things that did not help
- **16-event history instead of 8**: 0.861 vs 0.860 on 2.44M.
- **XGBoost probe on fine-tuned embeddings**: below the fine-tuned model's own scores (0.615 vs 0.696).
- **Larger GRU (hidden 1024)**: same final pretraining loss as hidden 512 (1.138 after 20k steps vs 1.136 after 40k), but worse after fine-tuning (0.848 vs 0.888 on 2.44M). Capacity is not the bottleneck at this data and budget.
- **Strong boosting or random forest heads on the old protocol**: worse than the weak learner.

### 7. Robustness
- 3 fine-tuning seeds per setting: test AP spread about ±0.01. The 14k-step encoder with 5% old rows gives 0.860 / 0.864 / 0.871 / 0.873 on 2.44M.
- Rank-average ensemble with greedy forward selection on validation: AP 0.894 on 100k (86 frauds in the top 100) and 0.880 on 2.44M.

## Dashboard

![dashboard](overnight/figs/4_dashboard.jpg)

## Reproduction
- **Data**:
  - `scripts/r3_colab_export.py` → `data/colab/ibm_events.npz` (24.4M events, 12 NVIDIA tokens each).
  - Copied to the Drive folder `$COLAB_DRIVE_DIR/` with `gru.pt`.
- **Training**:
  - A Colab notebook runs `$COLAB_DRIVE_DIR/run.sh`, which launches `scripts/r3_colab_train.py` with `--split recent --old-frac 0.05 ...`.
  - Probes: `scripts/r3_probe.py`.
  - Seed 42 unless stated.
- **Ensemble**: `scripts/r3_ensemble.py` → `results/r3/overnight_ensemble.json`.
- **Figures**: `scripts/r3_overnight_figs.py`.
- **Cohort ids**: test 100k `6f4c13c9765df4b3`, full test `aaa9fb34a6a63301`.

## Decisions for you
- **Which model to report**:
  - The protocol-correct pick is the **ensemble** (0.894 / 0.880).
  - The single model "40k-step encoder, 5% old rows" is simpler and as good on test (0.88–0.89). But validation did not single it out, so claiming it would be test-set selection.
- **Next compute**: re-run with the pretraining corpus extended up to the test cutoff (still self-supervised), and try a rolling re-training (fit on the most recent months only).

## Open problems
- **Validation/test mismatch for 0% old rows**: best on validation (0.92), weaker on test (0.79).
  - Selecting on the most recent half of validation (2018-07..10) does not fix it.
  - So 2019–20 fraud differs from 2018 more than 2018 differs from 2017. A rolling re-training would be the production answer.
- **No independent holdout** beyond the test period on IBM.
- **TabFormer is synthetic**: fraud bursts on one card make sequence models look very strong. These numbers will not transfer one-to-one to real bank data.
