"""Frozen NVIDIA decoder embeddings for a context (card/user/merchant), history length, time window and mode.

mode=target  : [prior events..., target]  -> hidden state at EOS (single sequence ending with the payment)
mode=history : [prior events...] only      -> hidden state at EOS (strictly earlier history, no target)
Writes data/r3emb/<tag>_<split>.npy (float16, 512 dims) and results/r3/extract/<tag>_<cohort>.json.
"""
import argparse
import json
from time import perf_counter

import numpy as np

from r3_common import OUT
from tabformer import DATA

H = OUT / "history"
EMB = DATA / "r3emb"
COHORTS = {"pilot": ("train", "val", "test"), "full": ("extension",)}


def tag(a):
    return f"{a.context}{a.length}{'_w' + str(a.window) if a.window else ''}_{a.mode}{'_nomcc' if a.nomcc else ''}"


def sequences(a, split, rows, ev):
    prior = rows[f"{split}_{a.context}"][:, 32 - a.length:] if a.length else np.zeros((len(rows[f"{split}_id"]), 0), np.int32)
    q = np.searchsorted(ev["row"], rows[f"{split}_id"])
    prior = prior.copy()
    if a.window:
        pm = ev["minute"][np.searchsorted(ev["row"], np.maximum(prior, 0))]
        prior[(prior >= 0) & (pm < ev["minute"][q][:, None] - a.window)] = -1
    # keep valid events right-aligned (oldest first), -1 padding on the left
    order = np.argsort(prior >= 0, axis=1, kind="stable")
    prior = np.take_along_axis(prior, order, axis=1)
    return q, prior


def main():
    import torch
    from nvidia_sequence_benchmark import model_on_device

    p = argparse.ArgumentParser()
    p.add_argument("--context", choices=("user", "merchant", "card"), required=True)
    p.add_argument("--length", type=int, required=True)
    p.add_argument("--window", type=int, default=0, help="minutes; 0 = no time window")
    p.add_argument("--mode", choices=("target", "history"), default="target")
    p.add_argument("--cohort", choices=tuple(COHORTS), default="pilot")
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--nomcc", action="store_true", help="target industry/MCC replaced by the vocabulary's unknown tokens")
    a = p.parse_args()
    assert 0 <= a.length <= 32
    EMB.mkdir(exist_ok=True)
    (OUT / "extract").mkdir(exist_ok=True)
    rows, ev = dict(np.load(H / "rows.npz")), dict(np.load(H / "events.npz"))
    model, device = model_on_device()
    start, info = perf_counter(), {}
    for split in COHORTS[a.cohort]:
        path = EMB / f"{tag(a)}_{split}.npy"
        if path.exists():
            continue
        q, prior = sequences(a, split, rows, ev)
        lengths = (prior >= 0).sum(1)
        out = np.lib.format.open_memmap(path.with_suffix(".part"), mode="w+", dtype=np.float16, shape=(len(q), 512))
        t0 = perf_counter()
        with torch.inference_mode():
            for L in np.unique(lengths):
                bucket = np.flatnonzero(lengths == L)
                for s in range(0, len(bucket), a.batch):
                    loc = bucket[s:s + a.batch]
                    events = prior[loc, prior.shape[1] - L:] if L else np.zeros((len(loc), 0), np.int64)
                    toks = ev["tokens"][np.searchsorted(ev["row"], events)] if L else np.zeros((len(loc), 0, 12), np.uint16)
                    if a.mode == "target":
                        target = ev["tokens"][q[loc]].copy()
                        if a.nomcc:
                            target[:, 2], target[:, 3] = 2025, 2026  # GENERAL industry, MCC "-1"
                        toks = np.concatenate([toks, target[:, None]], axis=1)
                    n = toks.shape[1]
                    seq = np.full((len(loc), 2 + 13 * n), 3, dtype=np.int64)  # 3 = SEP after each event
                    seq[:, 0], seq[:, -1] = 1, 2
                    if n:
                        seq[:, 1:-1].reshape(len(loc), n, 13)[:, :, :12] = toks
                    h = model(torch.from_numpy(seq).to(device), use_cache=False).last_hidden_state[:, -1]
                    z = h.float().cpu().numpy()
                    assert np.isfinite(z).all()
                    out[loc] = z
        out.flush()
        del out
        path.with_suffix(".part").replace(path)
        info[split] = {"rows": int(len(q)), "mean_events": float(lengths.mean()), "seconds": round(perf_counter() - t0, 1)}
        print(tag(a), split, info[split], flush=True)
    (OUT / "extract" / f"{tag(a)}_{a.cohort}.json").write_text(json.dumps(
        {"tag": tag(a), "args": vars(a), "device": device, "splits": info, "seconds": round(perf_counter() - start, 1)}, indent=2))


if __name__ == "__main__":
    main()
