"""Paired bootstrap for local IBM and Dynamiq average-precision differences."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from tabformer import DATA, RESULTS, SEED


def bounds(values):
    return np.quantile(values, [.025, .975]).tolist()


def ap_rank(scores, target, cluster):
    order = np.argsort(-scores, kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(scores[order])), len(order) - 1]
    return target[order], cluster[order], ends


def weighted_ap(ranked, counts):
    target, clusters, ends = ranked
    weights = counts[clusters]
    total = np.cumsum(weights)[ends]
    true = np.cumsum(weights * target)[ends]
    precision = np.divide(true, total, out=np.zeros(len(ends)), where=total > 0)
    return float(np.dot(np.diff(true, prepend=0), precision) / true[-1])


def extension_intervals():
    names = ("raw", "combined", "shared_fields", "shared_fields_combined")
    path = RESULTS / "supplemental_holdout.npz"
    if not path.exists():
        return
    test = pd.read_parquet(DATA / "ibm_extension.parquet", columns=["User", "row_id", "fraud"])
    cluster, users = pd.factorize(test.User)
    cluster = cluster.astype(np.int32)
    y = test.fraud.to_numpy()
    with np.load(path) as predictions:
        assert np.array_equal(test.row_id, predictions["test_id"])
        assert np.array_equal(y, predictions["test_y"])
        ranks = {name: ap_rank(predictions[name], y, cluster) for name in names}
    local = (RESULTS / "supplemental_local_29m.npz")
    if local.exists():
        with np.load(local) as predictions:
            assert np.array_equal(test.row_id, predictions["test_id"])
            assert np.array_equal(y, predictions["test_y"])
            for name in ("causal_combined", "masked_combined"):
                ranks[name] = ap_rank(predictions[name], y, cluster)
    rng = np.random.default_rng(SEED)
    effects = {"nvidia_difference": [], "same_fields_difference": []}
    if local.exists():
        effects["masking_gain_29m"] = []
    for _ in range(250):
        counts = np.bincount(rng.integers(0, len(users), size=len(users)), minlength=len(users))
        raw, combo, shared, shared_vectors = [weighted_ap(ranks[name], counts) for name in names]
        effects["nvidia_difference"].append(combo - raw)
        effects["same_fields_difference"].append(shared_vectors - shared)
        if "masking_gain_29m" in effects:
            effects["masking_gain_29m"].append(weighted_ap(ranks["masked_combined"], counts)
                                               - weighted_ap(ranks["causal_combined"], counts))
    output = {"test_users": len(users), "users_with_fraud": len(set(cluster[y])), "repetitions": 250,
              **{name: bounds(samples) for name, samples in effects.items()}}
    (RESULTS / "supplemental_intervals.json").write_text(json.dumps(output, indent=2))


def main():
    test = pd.read_parquet(DATA / "ibm_test.parquet", columns=["row_id", "User", "fraud"])
    labels = test.fraud.to_numpy()
    cluster, users = pd.factorize(test.User)
    scores = {}
    predictions = sorted(path for prefix in ("ibm_", "ablation_", "head_", "recent_", "scratch3000_", "masked3000_")
                         for path in RESULTS.glob(prefix + "*.npz"))
    for result in predictions:
        with np.load(result) as z:
            assert np.array_equal(z["test_id"], test.row_id)
            assert np.array_equal(z["test_y"], labels)
            scores[result.stem] = z["test_score"]
    ranks = {name: ap_rank(score, labels, cluster) for name, score in scores.items()}
    equal_weights = np.ones(len(users), dtype=int)
    for name, score in scores.items():
        assert np.isclose(weighted_ap(ranks[name], equal_weights), average_precision_score(labels, score))
    rng = np.random.default_rng(SEED)
    boot = {name: [] for name in ranks}
    for _ in range(400):
        counts = np.bincount(rng.integers(0, len(users), size=len(users)), minlength=len(users))
        if not counts[cluster[labels]].sum():
            continue
        for name, rank in ranks.items():
            boot[name].append(weighted_ap(rank, counts))
    base = np.asarray(boot["ibm_raw"])
    output = {"replications": len(base), "test_users": len(users),
              "users_with_fraud": len(set(cluster[labels])), "comparisons": {}}
    for name, values in boot.items():
        output["comparisons"][name] = {
            "ap_ci95": bounds(values), "difference_vs_raw_ci95": bounds(np.asarray(values) - base)}
    for seed in (0, 1):
        masked, causal = (boot.get(f"ablation_{tag}_seed{seed}") for tag in ("masked", "causal"))
        if masked and causal:
            output[f"masking_gain_seed{seed}_ci95"] = bounds(np.asarray(masked) - np.asarray(causal))
    if "ibm_shared_fields_combined" in boot:
        output["same_fields_gain_ci95"] = bounds(np.asarray(boot["ibm_shared_fields_combined"])
                                                  - np.asarray(boot["ibm_shared_fields"]))
    if "masked3000_combined" in boot and "scratch3000_combined" in boot:
        output["masking_gain_29m_ci95"] = bounds(np.asarray(boot["masked3000_combined"])
                                                  - np.asarray(boot["scratch3000_combined"]))
    (RESULTS / "ibm_intervals.json").write_text(json.dumps(output, indent=2))
    print(json.dumps(output), flush=True)

    path = RESULTS / "pragmatiq_holdout_10000_400_0/predictions.npz"
    if path.exists():
        with np.load(path) as z:
            y, counts, frozen = z["test_y"], z["counts"], z["frozen_embeddings"]
        rng = np.random.default_rng(SEED)
        deltas = []
        for _ in range(1000):
            sampled = rng.integers(0, len(y), size=len(y))
            if y[sampled].sum():
                deltas.append(average_precision_score(y[sampled], frozen[sampled])
                              - average_precision_score(y[sampled], counts[sampled]))
        (path.parent / "intervals.json").write_text(json.dumps({"ap_difference_ci95": bounds(deltas)}, indent=2))
    extension_intervals()


if __name__ == "__main__":
    main()
