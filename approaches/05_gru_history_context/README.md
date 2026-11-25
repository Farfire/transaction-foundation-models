# 05. History context with a GRU

**Dates:** Nov 20 and Nov 25, 2026 · **Status:** kept (first big jump; superseded by end-to-end fine-tuning)

## What was tested
Whether giving the model the **earlier transactions of the same customer and the same merchant** beats a one-transaction embedding, and which backbone is fast enough to do it at scale.

## Architecture in plain words
A **6.09M-parameter GRU** (2 layers, hidden 512) reads one transaction per step and is pretrained by next-event prediction (1,200 steps). For each payment, it embeds the customer stream and the merchant stream of up to L earlier events plus the payment. Both embeddings + the 12 fields go to XGBoost.

## Data and protocol
Pilot protocol (35k training rows), tests 100k and 2.44M. On Nov 25, the frozen GRU was re-used with more XGBoost training rows (trees protocol).

## Key scores (AP on 100k / 2.44M)
| Run | AP |
|---|---|
| NVIDIA 28.95M decoder, customer + merchant, L=8 | 0.312 / not measured |
| GRU, no history (L=0) | 0.050 / 0.045 |
| **GRU L=8, customer + merchant** | 0.325 / **0.4597** (1,215 frauds in top 2,442) |
| GRU L=16 / L=32 | 0.263 / 0.364; 0.271 / 0.344 |
| Merchant only / customer only | 0.281 / 0.384; 0.139 / 0.111 |
| Separate history and current-transaction embeddings | 2.44M 0.370 (worse) |
| More XGB rows: 35k / 100k / 300k / 1M (Nov 25) | 2.44M 0.414 / 0.436 / **0.472** / 0.456 |

**Speed:** GRU 10,524 sequences/s vs 531 for a reduced Llama and 195 for NVIDIA's model. **Mac vs Colab:** a T4 is 1.5–2.9× faster than an M1 Mac, an L4 about 6×, so training moved to Colab.

## Scripts
[`r3_history.py`](../../scripts/r3_history.py), [`r3_extract.py`](../../scripts/r3_extract.py), [`r3_seq_eval.py`](../../scripts/r3_seq_eval.py), [`r3_speed.py`](../../scripts/r3_speed.py), [`r3_more_rows.py`](../../scripts/r3_more_rows.py), [`r3_bench.py`](../../scripts/r3_bench.py). Results: `results/r3/sequences/`, `results/r3/more_rows/`, `results/r3/bench_*.jsonl`, `results/r3/inference_speed.json`.
