"""Compare LoRA ranks at fixed training budget on the NVIDIA IBM test."""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import nvidia_lora
from tabformer import DATA, RAW_PARAMS, RESULTS, SEED, SPLITS, fit_xgb

OUTPUT = RESULTS / "nvidia_lora_sweep"
CASES = {"rank2": (2, 7.5e-5), "rank16": (16, 7.5e-5)}
STEPS = 160


def head_rows():
    labels = pd.read_parquet(DATA / "ibm_train.parquet", columns=["fraud"]).fraud.to_numpy()
    keep, _ = train_test_split(np.arange(len(labels)), train_size=100_000, stratify=labels, random_state=SEED)
    return np.sort(keep)


def benchmark(selected):
    from sklearn.decomposition import PCA

    fields, y, ids = nvidia_lora.inputs()
    fields[0], y[0], ids[0] = fields[0][selected], y[0][selected], ids[0][selected]
    assert [len(q) for q in y] == [100000]*3
    results = {}
    for name, prefix in (("frozen", "ibm"), ("rank8_prior", "ibm_lora"),
                         *((case, "ibm_lora_"+case) for case in CASES)):
        arrays = [np.load(DATA/f"{prefix}_{split}_embeddings.npy", mmap_mode="r") for split in SPLITS]
        if name in CASES:
            with np.load(OUTPUT/name/"embedding_rows.npz") as saved:
                assert all(np.array_equal(saved[split], part) for split, part in zip(SPLITS, ids))
        else:
            # Prior runs used all original rows. Restrict their training embeddings to the same head sample.
            assert len(arrays[0]) == 1_000_000
            arrays[0] = arrays[0][selected]
            if name == "rank8_prior":
                with np.load(RESULTS/"nvidia_lora/embedding_rows.npz") as saved:
                    assert np.array_equal(saved["train"][selected], ids[0])
                    assert all(np.array_equal(saved[s], ids[i]) for i, s in enumerate(SPLITS[1:], 1))
        pca = PCA(64, svd_solver="randomized", random_state=SEED)
        z = [pca.fit_transform(arrays[0]), *(pca.transform(a) for a in arrays[1:])]
        base = fit_xgb(name+"_embeddings", z, y, RAW_PARAMS, ids, "nvidia_lora_sweep/score")
        mixed = [np.column_stack((a[:, 1:-1], e)) for a,e in zip(fields,z)]
        combo = fit_xgb(name+"_plus_fields", mixed, y, RAW_PARAMS, ids, "nvidia_lora_sweep/score")
        results[name] = {"embeddings":base, "plus_fields":combo}
        print(name, base["test"]["ap"], combo["test"]["ap"], flush=True)
    (OUTPUT/"metrics.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=(*CASES, "benchmark"))
    args = parser.parse_args()
    rows = head_rows()
    OUTPUT.mkdir(exist_ok=True)
    if args.stage == "benchmark":
        benchmark(rows)
    else:
        nvidia_lora.RUN = OUTPUT/args.stage
        nvidia_lora.RUN.mkdir(exist_ok=True)
        rank, rate = CASES[args.stage]
        nvidia_lora.adapt(STEPS, rank, rate, rows, "ibm_lora_"+args.stage)
