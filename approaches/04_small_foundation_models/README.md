# 04. Small foundation models and pretraining objectives

**Dates:** Nov 20, 2026 · **Status:** tested; the causal decoder came back in approach 09 and won

## What was tested
Which self-supervised objective and which backbone give the most useful transaction embeddings at a small, equal size (~6M parameters), and how best to adapt them to fraud.

## Architecture in plain words
A small **Llama-like transformer** (token size 256, 4 blocks, RMSNorm, RoPE, grouped-query attention, SwiGLU; **6.15M parameters**) over windows of 17 events, each event written as field tokens. Variants:
- **Causal**: next-token prediction.
- **Field masking**: bidirectional encoder, 15% of tokens hidden and predicted (masked modeling).
- **Event masking**: 10% of whole transactions hidden.
- **PRAGMA-style steps**: typed tokens, PRAGMA masking, relative time, hierarchy.
- **Gemma-4-inspired**: 3 of 4 layers use local attention (26-token window), the last one global.
- **LFM2-inspired**: attention in 2 blocks replaced by gated short convolutions (kernel 3), 6.29M.
- **CoLES**: a contrastive GRU, 6.09M.

## Data and protocol
Pretraining 1,200 steps × 64 windows. Embedding + XGBoost / CatBoost head, **pilot protocol** (35k training rows, 25k validation), 100k test.

## Key scores (AP, XGB / Cat head, 100k)
| Objective | AP |
|---|---|
| Causal | 0.073 / 0.161 |
| Field masking | 0.249 / 0.109 |
| Event masking | 0.287 / 0.189 |
| PRAGMA steps | 0.103–0.193 / 0.003–0.195 |
| **Gemma-style local attention** | **0.316** / 0.310 |
| LFM2-style convolutions | 0.240 / 0.170 |
| CoLES | 0.134 / 0.177 (2.44M: 0.154 / 0.191) |

**Adaptation of the causal model (embedding only, 100k):** frozen + logistic 0.027, linear SVM 0.032, RBF SVM 0.006, LoRA r8 0.144, **full fine-tuning 0.252**. Full fine-tuning was by far the best adaptation: the seed of approach 06.

**Other tasks.** MCC categorisation 0.718 accuracy vs 0.224 for client habit (but merchant id alone nearly solves it); next-purchase MCC HR@1 0.247 vs 0.224; customer segmentation worse than RFM. Historical Berka scores (aggregates AP 0.654, + CoLES 0.663) use a mixed B/D vs A/C endpoint and are not the completed-loan benchmark.

**Berka target and transfer probe (Dec 7).** The standard PKDD'99 task predicts A vs B for completed loans at origination; C/D are unfinished ([CTU dataset documentation](https://relational.fel.cvut.cz/dataset/Financial)). The A/B cohort has 234 loans (31 B); the latest chronological 20% has 3 B. The [IBM-pretrained frozen-model probe](../../scripts/r3_berka_foundation.py) uses the matching amount, weekday and month token slots and pads Berka-only fields. On repeated 5×5 stratified CV, AP was 0.317 ± 0.142 for the frozen embedding probe, 0.366 ± 0.123 for the matched amount/calendar baseline, 0.571 ± 0.130 for loan/history aggregates, and 0.421 ± 0.150 for aggregates plus embedding. ROC-AUCs were 0.614, 0.574, 0.801 and 0.721, respectively. These fold SDs are not confidence intervals. The chronological test has too few defaults for a reliable estimate. The current probe therefore shows no benefit from the frozen embedding on this limited input mapping; it is not a full-feature or chronological validation of credit-risk transfer. Details: [metrics](../../results/r3/berka/foundation_eval.json).

Caveat: these short runs were explored on the same test sets, so treat them as indicative.

## Scripts
[`r3_fm.py`](../../scripts/r3_fm.py) (`pretrain <variant>`), [`r3_corpus.py`](../../scripts/r3_corpus.py), [`r3_adapt.py`](../../scripts/r3_adapt.py), [`r3_tasks.py`](../../scripts/r3_tasks.py), [`r3_berka.py`](../../scripts/r3_berka.py) (historical mixed-status run), [`r3_berka_foundation.py`](../../scripts/r3_berka_foundation.py) (completed A/B transfer probe), [`r3_compile.py`](../../scripts/r3_compile.py). Results: `results/r3/fm/`, `results/r3/adapt/`, `results/r3/tasks/`, `results/r3/berka/`, `results/r3/summary.md`.
