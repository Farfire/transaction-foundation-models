"""Compare CatBoost, XGBoost and their score blends on the public NVIDIA split."""
import json
from time import perf_counter

import numpy as np
from catboost import CatBoostClassifier
from sklearn.decomposition import PCA

from nvidia_port import raw_tokens
from tabformer import DATA, RESULTS, SEED, SPLITS, frames, measure, save_scores


def main():
    parts = frames()
    y = [part.fraud.to_numpy() for part in parts]
    ids = [part.row_id.to_numpy() for part in parts]
    assert [len(part) for part in y] == [1_000_000, 100_000, 100_000]
    assert [int(part.sum()) for part in y] == [24_924, 87, 112]
    raw = [raw_tokens(part)[:, 1:-1] for part in parts]
    del parts
    matrices = [np.load(DATA / f"ibm_{split}_embeddings.npy", mmap_mode="r") for split in SPLITS]
    assert all(len(matrix) == len(part) for matrix, part in zip(matrices, y))
    pca = PCA(n_components=64, svd_solver="randomized", random_state=SEED)
    vectors = [pca.fit_transform(matrices[0]), *(pca.transform(matrix) for matrix in matrices[1:])]
    combined = [np.hstack((fields, vector)) for fields, vector in zip(raw, vectors)]
    del vectors, matrices

    for name, inputs in (("catboost_fields", raw), ("catboost_combined", combined)):
        start = perf_counter()
        model = CatBoostClassifier(iterations=400, depth=6, learning_rate=.08, eval_metric="PRAUC",
                                   random_seed=SEED, thread_count=5, allow_writing_files=False)
        model.fit(inputs[0], y[0], eval_set=(inputs[1], y[1]), early_stopping_rounds=40, verbose=False)
        save_scores(name, model, inputs, y, ids, start, model.tree_count_, "nvidia_split")

    names = ("ibm_shared_fields", "ibm_shared_fields_combined",
             "nvidia_split_catboost_fields", "nvidia_split_catboost_combined")
    percentiles = {}
    scores = {}
    for name in names:
        with np.load(RESULTS / f"{name}.npz") as saved:
            val = saved["val_score"]
            sorted_val = np.sort(val)
            percentiles[name] = []
            for i, split in enumerate(SPLITS[1:], start=1):
                assert np.array_equal(saved[f"{split}_id"], ids[i])
                assert np.array_equal(saved[f"{split}_y"], y[i])
                score = saved[f"{split}_score"]
                ranks = (np.searchsorted(sorted_val, score, side="left")
                         + np.searchsorted(sorted_val, score, side="right")) / (2 * len(val))
                percentiles[name].append(ranks)
            scores[name] = {split: measure(y[i], saved[f"{split}_score"])
                            for i, split in enumerate(SPLITS[1:], start=1)}
    blends = {
        "xgboost_fields_and_combined": names[:2],
        "xgboost_and_catboost_combined": (names[1], names[3]),
        "xgboost_and_catboost_all": names,
    }
    for name, members in blends.items():
        val, test = np.mean([percentiles[member] for member in members], axis=0)
        scores[name] = {"val": measure(y[1], val), "test": measure(y[2], test)}
    (RESULTS / "nvidia_split_comparison.json").write_text(json.dumps(scores, indent=2))
    for name, result in scores.items():
        print(name, round(result["val"]["ap"], 6), round(result["test"]["ap"], 6), flush=True)


if __name__ == "__main__":
    main()
