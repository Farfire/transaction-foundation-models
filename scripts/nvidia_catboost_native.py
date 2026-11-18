"""Retest CatBoost with native categorical inputs on the NVIDIA notebook rows."""
import argparse
from time import perf_counter

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score

from nvidia_port import raw_tokens
from tabformer import DATA, RESULTS, SEED, SPLITS, frames, save_scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--numeric-control", action="store_true")
    parser.add_argument("--grow-policy", choices=("SymmetricTree", "Lossguide"), default="SymmetricTree")
    args = parser.parse_args()
    parts = frames()
    ids = [p.row_id.to_numpy() for p in parts]
    y = [p.fraud.to_numpy() for p in parts]
    assert [len(p) for p in y] == [1_000_000, 100_000, 100_000]
    assert [int(p.sum()) for p in y] == [24_924, 87, 112]
    with np.load(RESULTS / "ibm_shared_fields_combined.npz") as reference:
        for i, split in enumerate(SPLITS[1:], start=1):
            assert np.array_equal(reference[f"{split}_id"], ids[i])
            assert np.array_equal(reference[f"{split}_y"], y[i])
    names = ["amount", "merchant", "industry", "mcc", "hour", "weekday", "month",
             "card", "chip", "zip3", "state", "user"]
    categorical = [] if args.numeric_control else names[1:]
    fields = [pd.DataFrame(raw_tokens(p)[:, 1:-1].astype("int32"), columns=names) for p in parts]
    del parts
    matrices = [np.load(DATA / f"ibm_{s}_embeddings.npy", mmap_mode="r") for s in SPLITS]
    pca = PCA(n_components=64, svd_solver="randomized", random_state=SEED)
    vectors = [pca.fit_transform(matrices[0]), *(pca.transform(m) for m in matrices[1:])]
    variants = [("embeddings", True)]
    if not args.numeric_control:
        variants.insert(0, ("fields", False))
    for name, add_vectors in variants:
        start = perf_counter()
        if add_vectors:
            inputs = [pd.concat([part, pd.DataFrame(vec, columns=[f"e{i}" for i in range(64)])], axis=1)
                      for part, vec in zip(fields, vectors)]
        else:
            inputs = fields
        pools = [Pool(x, label, cat_features=categorical, thread_count=6) for x, label in zip(inputs, y)]
        validation = []
        for depth in (5, 7):
            model = CatBoostClassifier(iterations=120 if args.grow_policy == "Lossguide" else 240,
                                       depth=depth, learning_rate=.07, loss_function="Logloss",
                                       max_ctr_complexity=1, one_hot_max_size=25, thread_count=6,
                                       grow_policy=args.grow_policy,
                                       random_seed=SEED, allow_writing_files=False)
            model.fit(pools[0], verbose=False)
            path = model.staged_predict_proba(pools[1], eval_period=10, thread_count=6)
            ap, trees = max((average_precision_score(y[1], p[:, 1]), i*10)
                            for i, p in enumerate(path, start=1))
            print(name, depth, trees, ap, flush=True)
            validation.append((ap, trees, model))
        best_ap, trees, winner = max(validation, key=lambda candidate: candidate[0])
        if args.grow_policy == "Lossguide":
            winner = CatBoostClassifier(**(winner.get_params() | {"iterations": trees}))
            winner.fit(pools[0], verbose=False)
            assert np.isclose(average_precision_score(y[1], winner.predict_proba(pools[1])[:, 1]), best_ap)
        else:
            winner.shrink(trees)
        prefix = "nvidia_catboost_numeric_control" if args.numeric_control else "nvidia_catboost_native"
        if args.grow_policy == "Lossguide":
            prefix += "_lossguide"
        save_scores(name, winner, pools, y, ids, start, trees, prefix)


if __name__ == "__main__":
    main()
