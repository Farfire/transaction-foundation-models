# 20. IEEE-CIS: client-history windows, sequence encoders and tree heads

Status: run complete (Dec 17, 2026, Colab A100 80 GB, one seed). Same chronological 60/20/20 split as approach 18 (354,324 / 118,108 / 118,108 rows; 11,988 / 4,611 / 4,064 fraud). Every choice is made on validation AP; the test segment was already seen in approaches 18/19, so test numbers are exploratory.

**Client proxy:** `card1 + addr1 + (day - D1)` (no true customer ID exists). Rows with a missing part get no history. Only strictly earlier transactions enter a window.

**Variants:**
- LightGBM on the 381 transaction fields, then plus the identity table (41 fields), then plus client-window statistics: mean, std, min, max, median of the amount over the last 8, 32 and 128 transactions, counts in the last 24 h and 7 d, time since the previous transaction, amount vs past mean, and the 32-window means and stds of C1, C13, D15, dist1.
- Feature reduction: L1 logistic selection (57 kept), top-50 and top-120 by gain.
- XGBoost on the full set.
- Sequence encoders trained from scratch on 30 per-event features (log amount, gap, hour, product, C/D fields), over the last 32 (GRU, causal Transformer) or 128 (GRU) events: 4 epochs of label-free next-event pretraining, then 6 epochs of supervised fine-tuning (epoch chosen on validation).
- The pretrained (label-free) embedding, PCA (principal component analysis) to 16 dims, is added to LightGBM; the fine-tuned score is rank-blended with LightGBM (weight chosen on validation).

## Results (test AP, 118,108 later transactions)

| Model | Val AP | Test AP |
|---|---|---|
| LightGBM, 381 transaction fields | 0.5770 | 0.4863 |
| + identity | 0.5851 | 0.4879 |
| + identity + client windows (**validation-selected**) | 0.5938 | 0.4775 |
| XGBoost, same features | 0.5866 | 0.4804 |
| L1-selected 57 / top-50 / top-120 | 0.491 / 0.561 / 0.584 | 0.401 / 0.439 / 0.468 |
| GRU T=32 fine-tuned alone | 0.4919 | 0.3835 |
| Transformer T=32 fine-tuned alone | 0.5410 | 0.4043 |
| GRU T=128 fine-tuned alone | 0.5147 | 0.3958 |
| LightGBM + identity + GRU T=32 embedding | 0.5911 | 0.4866 |
| Blend LightGBM + Transformer T=32 | 0.5933 | 0.4772 |

Reading: the from-scratch sequence models went from 0.085 (approach 19) to 0.38–0.40 test AP, but neither their embeddings nor blends improve the trees. Client windows raise validation AP yet lower test AP: a validation–test shift. Feature reduction hurts. Full table: [metrics](../../results/r6/out_ieee_trees.json), [sequence metrics](../../results/r6/out_ieee_seq.json). Scripts: [`r6_ieee_sequence.py`](../../scripts/r6_ieee_sequence.py), [`r6_seq.py`](../../scripts/r6_seq.py). Notebook: `Colab Notebooks/SIA r6 nodrive.ipynb` (code embedded, no Drive mount).
