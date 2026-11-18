"""Test NVIDIA transaction embeddings with a client or merchant's 16 prior payments."""
import argparse
import hashlib
import json
from time import perf_counter

import numpy as np
import pandas as pd

from nvidia_port import MODEL, WEIGHTS, WEIGHTS_SHA256
from tabformer import DATA, RESULTS, RAW_PARAMS, SEED, SPLITS, fit_xgb, measure, train_xgb

INPUTS = RESULTS / "nvidia_sequence_history" / "tokens.npz"
OUT = RESULTS / "nvidia_sequence_benchmark"
CONTEXTS = ("user", "merchant")


def model_on_device():
    import torch
    from safetensors.torch import load_file
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.set_num_threads(4)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if device == "mps" else torch.float32
    assert hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() == WEIGHTS_SHA256
    full = LlamaForCausalLM(LlamaConfig.from_pretrained(MODEL))
    full.load_state_dict(load_file(WEIGHTS))
    return full.model.to(device=device, dtype=dtype).eval(), device


def pack(current, past):
    """Pack a single length bucket in the NVIDIA BOS, SEP, EOS format."""
    n, p = past.shape[:2]
    count = p + 1
    result = np.full((n, 1 + 13*count), 3, dtype=np.int64)
    result[:, 0] = 1
    blocks = result[:, 1:].reshape(n, count, 13)
    blocks[:, :p, :12] = past
    blocks[:, p, :12] = current
    result[:, -1] = 2
    assert not (result == 0).any()
    return result


def speed():
    import torch

    model, device = model_on_device()
    rng = np.random.default_rng(SEED)
    with torch.inference_mode():
        for batch in (32, 64, 128, 256):
            x = torch.from_numpy(rng.integers(6, 6200, size=(batch, 222))).to(device)
            model(x, use_cache=False).last_hidden_state[:, -1].cpu()
            start = perf_counter()
            for _ in range(3):
                model(x, use_cache=False).last_hidden_state[:, -1].cpu()
            print(device, "batch", batch, "examples/sec", round(3*batch/(perf_counter()-start), 1), flush=True)


def extract(group, split, batch_size):
    import torch

    path = OUT / f"{split}_{group}.npy"
    if path.is_file():
        print("Already extracted", split, group, flush=True)
        return
    with np.load(INPUTS) as source:
        current = source[f"{split}_current"]
        past = source[f"{split}_{group}"]
    assert past.shape == (len(current), 16, 12)
    lengths = np.count_nonzero(past[:, :, 0], axis=1)
    assert np.array_equal(past[:, :, 0] == 0, np.arange(16)[None, :] < (16-lengths[:, None]))
    model, device = model_on_device()
    start = perf_counter()
    scratch = path.with_suffix(".part")
    out = np.lib.format.open_memmap(scratch, mode="w+", dtype="float32",
                                    shape=(len(current), model.config.hidden_size))
    n = 0
    with torch.inference_mode():
        for length in np.unique(lengths):
            bucket = np.flatnonzero(lengths == length)
            for a in range(0, len(bucket), batch_size):
                loc = bucket[a:a+batch_size]
                seq = pack(current[loc], past[loc, 16-length:])
                hidden = model(torch.from_numpy(seq).to(device), use_cache=False).last_hidden_state
                z = hidden[:, -1, :].float().cpu().numpy()
                assert np.isfinite(z).all()
                out[loc] = z
                n += len(loc)
                if (n-len(loc))//10000 != n//10000:
                    print(split, group, n, "/", len(current), round(n/(perf_counter()-start), 1), "examples/sec", flush=True)
    assert n == len(out)
    out.flush()
    del out
    scratch.replace(path)
    print(split, group, n, "done", round(perf_counter()-start), "sec", flush=True)


def benchmark(validation_only=False, group=None):
    from sklearn.decomposition import PCA

    splits = SPLITS[:2] if validation_only else SPLITS
    with np.load(INPUTS) as data:
        ids, y, fields = [[data[f"{s}_{key}"] for s in splits] for key in ("id", "y", "current")]
    pos = []
    if not validation_only:
        with np.load(RESULTS/"ibm_shared_fields_combined.npz") as base:
            assert np.array_equal(base["test_id"], ids[2]) and np.array_equal(base["test_y"], y[2])
    for split, rows, labels in zip(splits, ids, y):
        source = pd.read_parquet(DATA/f"ibm_{split}.parquet", columns=["row_id", "fraud"])
        indices = pd.Index(source.row_id).get_indexer(rows)
        assert (indices >= 0).all() and np.array_equal(source.fraud.to_numpy()[indices], labels)
        pos.append(indices)
    low = {}
    scores = {}
    histories = CONTEXTS if group is None else (group,)
    prefix = "pred" if group is None else f"pilot_{group}"

    def fit(name, x):
        if validation_only:
            model = train_xgb(x, y, RAW_PARAMS)
            return {"val": measure(y[1], model.predict_proba(x[1])[:, 1])}
        return fit_xgb(name, x, y, RAW_PARAMS, ids, f"nvidia_sequence_benchmark/{prefix}")

    for name in ("current", *histories):
        if name == "current":
            arrays = [np.load(DATA/f"ibm_{s}_embeddings.npy", mmap_mode="r")[i] for s,i in zip(splits,pos)]
        else:
            arrays = [np.load(OUT/f"{s}_{name}.npy", mmap_mode="r") for s in splits]
        assert all(len(a) == len(b) for a,b in zip(arrays,y))
        pca = PCA(n_components=64, svd_solver="randomized", random_state=SEED)
        z = [pca.fit_transform(arrays[0]), *(pca.transform(a) for a in arrays[1:])]
        low[name] = z
        scores[name + "_embedding_only"] = fit(name+"_embedding_only", z)
        combo = [np.column_stack((f, e)) for f,e in zip(fields,z)]
        scores[name + "_plus_fields"] = fit(name+"_plus_fields", combo)
    if group is None:
        combo = [np.column_stack((f,u,m)) for f,u,m in zip(fields,low["user"],low["merchant"])]
        scores["both_plus_fields"] = fit("both_plus_fields", combo)
        all_contexts = [np.column_stack((base, current)) for base,current in zip(combo,low["current"])]
        scores["current_and_histories"] = fit("current_and_histories", all_contexts)
        scores["fields_only"] = fit("fields_only", fields)
        if not validation_only:
            ranks = []
            for kind in CONTEXTS:
                with np.load(OUT/f"pred_{kind}_plus_fields.npz") as saved:
                    ordered = np.sort(saved["val_score"])
                    pair = []
                    for idx, split in enumerate(splits[1:], 1):
                        assert np.array_equal(saved[f"{split}_id"], ids[idx])
                        score = saved[f"{split}_score"]
                        pair.append((np.searchsorted(ordered, score, side="left")
                                     + np.searchsorted(ordered, score, side="right"))/(2*len(ordered)))
                    ranks.append(pair)
            val, test = [np.mean(pair, axis=0) for pair in zip(*ranks)]
            scores["both_rank_average"] = {"val": measure(y[1], val), "test": measure(y[2], test)}
            np.savez_compressed(OUT/"pred_both_rank_average.npz", val_id=ids[1], test_id=ids[2],
                                val_y=y[1], test_y=y[2], val_score=val, test_score=test)
    report = {"cohorts": {s: {"rows": len(a), "frauds": int(a.sum())} for s,a in zip(splits,y)},
              "variants": scores}
    if validation_only:
        filename = "validation.json"
    else:
        filename = "metrics.json" if group is None else f"pilot_{group}.json"
    (OUT/filename).write_text(json.dumps(report, indent=2))
    if validation_only:
        print({k: round(v["val"]["ap"], 6) for k,v in scores.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("speed", "extract", "benchmark", "validate"))
    parser.add_argument("--group", choices=CONTEXTS)
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--batch", type=int, default=128)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.stage == "speed":
        speed()
    elif args.stage == "extract":
        if not args.group or not args.split or args.batch < 1:
            parser.error("extract requires a group, split and positive batch size")
        extract(args.group, args.split, args.batch)
    else:
        benchmark(validation_only=args.stage == "validate", group=args.group)
