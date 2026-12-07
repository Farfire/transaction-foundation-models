"""Shared loaders for the round-3 experiments (pilot cohorts 35k/25k/100k and full IBM test)."""
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from tabformer import DATA, RESULTS, SEED, SPLITS, measure

OUT = RESULTS / "r3"
OUT.mkdir(parents=True, exist_ok=True)
PILOT_TOKENS = RESULTS / "nvidia_sequence_history" / "tokens.npz"
SEQ = RESULTS / "nvidia_sequence_benchmark"


def digest(ids):
    return hashlib.sha256(np.ascontiguousarray(ids, dtype=np.int64).tobytes()).hexdigest()[:16]


def pilot():
    with np.load(PILOT_TOKENS) as d:
        return ([d[f"{s}_id"] for s in SPLITS], [d[f"{s}_y"] for s in SPLITS],
                [d[f"{s}_current"].astype(np.float32) for s in SPLITS])


def pca64(arrays, n=64):
    from sklearn.decomposition import PCA
    pca = PCA(n_components=n, svd_solver="randomized", random_state=SEED)
    return [pca.fit_transform(arrays[0]), *(pca.transform(a) for a in arrays[1:])]


def evaluate(y, score):
    """AP, ROC-AUC and frauds in the top 0.1 % (100 alerts on 100k, 2 442 on 2.44M)."""
    m = measure(np.asarray(y), np.asarray(score, dtype=np.float64))
    return {k: m[k] for k in ("ap", "roc_auc", "alert_budget", "fraud_caught", "fraud_total")}


def save(name, report, **arrays):
    report = {"name": name, **report}
    (OUT / f"{name}.json").write_text(json.dumps(report, indent=2, default=float))
    if arrays:
        np.savez_compressed(OUT / f"{name}.npz", **arrays)
    print(json.dumps({k: v for k, v in report.items() if k in ("name", "val", "test", "test_full")}, default=float), flush=True)
    return report
