# Foundation Models for Financial Transaction Fraud Detection

Work in progress: self-supervised transaction foundation models for credit-card fraud detection on IBM TabFormer (24.4M synthetic transactions).

Plan:
- reproduce NVIDIA's transaction foundation-model blueprint on TabFormer;
- compare it with hand-made features and gradient-boosted trees;
- evaluate on a fixed chronological split, choosing models on validation only.

Data and weights are downloaded with `scripts/download.sh` and never committed.
