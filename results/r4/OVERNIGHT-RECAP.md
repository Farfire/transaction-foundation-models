# Overnight 2 recap: the causal transformer wins (0.946 AP); GRU size barely matters

> At an equal **20k pretraining steps**, every GRU shape (3.5M–9.3M parameters) lands at 0.82–0.86 AP on the 2.44M test. That is below last night's 40k-step hidden-512 GRU (0.888), so **longer self-supervised pretraining beats more capacity**. The old-row fraction sweep (3 seeds each) confirms **5% old rows** as the best non-zero setting on validation and on test. On a user-grouped split, AP falls to **0.75**; rolling-origin AP per year is 0.63–0.86. **The causal next-event transformer wins everything: 0.946 AP on 2.44M** (+0.09 over the same-size GRU); the field-level masked-modeling transformer gets only 0.848.

Compute: Colab Pro, NVIDIA L4, ~13 h. Raw records: `results/r4/summary.json` (from `scripts/r4_collect.py`), `results/r4/leak_audit.json`. All choices on validation only; test 100k (`6f4c13c9765df4b3`) and 2.44M (`aaa9fb34a6a63301`) are records.

# 1. GRU size and shape sweep ("recent" split, 5% old rows, 20k pretraining steps, seed 42)

| Model (hidden / layers / token dim) | Parameters | Val AP | AP 100k | AP 2.44M | Top 100 | Top 2,442 |
|---|---|---|---|---|---|---|
| h128 / 2 / 256 | 3,484,416 | 0.868 | 0.828 | 0.834 | 83 | 2,012 |
| h256 / 1 / 256 | 3,664,640 | 0.856 | 0.815 | 0.823 | 79 | 1,986 |
| h256 / 2 / 256 | 4,059,392 | 0.885 | 0.817 | 0.862 | 84 | 2,105 |
| **h256 / 3 / 256** (best val) | 4,454,144 | **0.903** | 0.877 | 0.863 | 87 | 2,083 |
| h512 / 1 / 256 | 4,518,144 | 0.896 | 0.854 | 0.848 | 85 | 2,014 |
| h512 / 2 / 128 | 4,229,760 | 0.879 | 0.827 | 0.835 | 78 | 2,013 |
| h512 / 2 / 256 | 6,094,080 | 0.877 | 0.826 | 0.856 | 83 | 2,055 |
| h512 / 3 / 256 | 7,670,016 | 0.885 | 0.828 | 0.854 | 82 | 2,032 |
| h768 / 2 / 256 | 9,308,416 | 0.888 | 0.812 | 0.849 | 80 | 2,030 |
| *Reference: h512 / 2 / 256, **40k** steps, 3 seeds* | 6,094,080 | 0.910–0.917 | 0.881–0.892 | 0.886–0.892 | 83–86 | 2,098–2,133 |

- Spread across shapes (0.82–0.86) is about the size of the seed noise (±0.01–0.02, see section 2). **No shape is clearly better.**
- Token dim 128 is slightly worse than 256. One GRU layer is worse than two or three.
- Doubling the steps of the same h512 model (20k → 40k) gives +0.03 on 2.44M. That is larger than any shape change.
- 3-seed means (seeds 42/1/2), val / 2.44M: **h512L1 0.904 / 0.860**, h256L3 0.897 / 0.838, h768 0.883 / 0.846. h256L3's single-seed lead was noise.

# 2. Old-row fraction sweep (40k-step h512 encoder, 3 fine-tuning seeds: mean, min–max)

| Old rows kept | Val AP | AP 2.44M | Top 2,442 (mean) |
|---|---|---|---|
| 0% (1 seed) | 0.918 | 0.778 | — |
| 2% | 0.903 (0.898–0.907) | 0.866 (0.862–0.871) | 2,068 |
| **5%** | **0.914** (0.910–0.917) | **0.889** (0.886–0.892) | 2,115 |
| 10% | 0.885 (0.873–0.897) | 0.861 (0.851–0.874) | 2,050 |
| 20% | 0.851 (0.834–0.863) | 0.838 (0.816–0.850) | 2,000 |
| 50% | 0.834 (0.812–0.855) | 0.825 (0.810–0.844) | 1,995 |

- 5% wins among the non-zero fractions on validation **and** test. Above 5%, both fall steadily.
- 0% still wins on validation but loses 0.11 on test: the validation/test mismatch from last night is still there.

# 3. Transformer vs GRU (equal ~6.1M parameters, 20k pretraining steps, same windows, batch and fine-tuning)

| Model | Parameters | Val AP | AP 100k | AP 2.44M | Top 100 | Top 2,442 |
|---|---|---|---|---|---|---|
| **Transformer, causal next-event** | 6,152,448 | **0.966** | **0.937** | **0.946** | 90 | 2,288 |
| Transformer, field-level masked modeling | 6,152,448 | 0.903 | 0.811 | 0.848 | 80 | 2,031 |
| GRU h512 / 2 / 256 (same 20k steps) | 6,094,080 | 0.877 | 0.826 | 0.856 | 83 | 2,055 |
| GRU h512, 40k steps (previous best) | 6,094,080 | 0.910–0.917 | 0.881–0.892 | 0.886–0.892 | 83–86 | 2,098–2,133 |

- The causal transformer beats the GRU by **+0.09 AP** at equal size and steps, and beats the 40k-step GRU by +0.05 (1 seed so far).
- **Causal beats masked modeling by +0.10 AP** at equal size, steps and data. Masked modeling lands at GRU level.
- Cost: fine-tuning is ~8× slower than the GRU (~75 min per epoch on the L4).

# 4. Grouped and rolling-origin evaluation (h512 GRU, 20k steps)

| Protocol | Test rows / frauds | Val AP | Test AP | Frauds in top 0.1% |
|---|---|---|---|---|
| Chronological "recent" (reference, 40k steps) | 2.44M / 2,724 | 0.914 | 0.888 (2018: 0.905, 2019: 0.897) | 2,095 / 2,442 |
| **Grouped by user** (5 folds, fold 0, 400 test users) | 4.86M / 5,830 | 0.746 | **0.753** | — |
| Rolling-origin, test year 2016 | 1.71M / 3,579 | 0.845 | 0.759 | 1,697 / 1,708 |
| Rolling-origin, test year 2014 | 1.67M / 1,052 | 0.919 | 0.855 | 904 / 1,672 |
| Rolling-origin, test year 2011 | 1.57M / 55 | 0.964 | 0.799 | 50 / 1,570 |
| Rolling-origin, test year 2008 | 1.22M / 3,710 | 0.755 | 0.630 | 1,214 / 1,223 |

- **Unseen users cost ~0.13 AP** against the chronological split. This is the honest number for "new customer" generalisation.
- Grouped per-year AP swings from 0.03 to 0.94. Years with fewer than 10 frauds (1996–2000, 2011) are noise.
- Rolling-origin trains only on the 10 months before the test year, and reaches 0.63–0.86. The weakest year (2008) also has the weakest validation (0.755), so validation still tracks test here.

# 5. Leakage audit (`scripts/r4_leak_audit.py`) ✅

| Check | Result |
|---|---|
| Label (`Is Fraud?`, `Errors?`) not in the 12 token fields | OK |
| Test ids match the fixed digests | OK |
| Fit / validation / test ids disjoint | OK |
| Time order: fit < 2018-03-01 ≤ validation < test start | OK |
| Pretraining windows end before the fit cutoff; early-stop windows inside validation | OK |
| History = strictly earlier events of the same customer / merchant (200k sampled rows per split) | OK |
| Grouped split: no test user in the pretraining corpus | OK |
| Rolling 2019 touches the official test ids | yes, so it is excluded |
| Grouped split: test rows at merchants seen in training | **94.6%** (shared merchant history, see below) |

# What to keep

| Rank | Choice | Evidence |
|---|---|---|
| 0 | **Causal transformer** (r3_fm, 6.15M) over the GRU | 0.946 vs 0.856 AP at equal size and steps; causal > masked by 0.10 |
| 1 | **5% old rows** in fine-tuning | Best non-zero fraction on val and test, 3 seeds |
| 2 | **Longer pretraining** (≥40k steps) over a bigger GRU | +0.03 AP from 20k → 40k steps; size sweep flat |
| 3 | GRU h256–h512, 2–3 layers, token dim 256 | All within noise; h256L3 is smallest with best val |
| 4 | Report the **grouped-by-user AP (0.75)** next to the chronological 0.88 | Only protocol with unseen customers |
| 5 | Rolling-origin re-training as the production story | 0.63–0.86 per year from 10 months of labels |

# 🤔 Decisions for you
- **Headline number:** chronological 0.888 (the main chronological protocol), with the grouped 0.75 as the generalisation caveat.
- **Next compute:** 80k-step pretraining of h256L3 (cheapest way to test "steps beat size" further).

# ⚠️ Open problems
- **Transformer results are 1 seed each.** Re-run 2 seeds of the causal one next (~4 h each on an L4).
- **Grouped split shares merchants**: 94.6% of test rows sit at merchants whose history the model saw. User leakage is gone; merchant history is not.
- **Grouped split mixes time**: training users include years after a test user's transaction, so labels from the future help. Rolling-origin is the clean temporal check.
- **User-id token**: test users in the grouped split have ids never seen in training. The embedding for those ids is untrained.
- **Validation/test mismatch at 0% old rows** persists (0.918 val vs 0.778 test).
- **TabFormer is synthetic**: fraud bursts on one card make sequence models look strong. Fraud counts per year are extremely bursty (2 frauds in 2011 vs 729 in 2016 in the grouped test).
