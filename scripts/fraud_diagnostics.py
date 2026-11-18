"""Paired comparisons and probability checks for the fixed ensemble."""
import json

import numpy as np
import polars as pl

from fraud_ensemble import as_logit, logistic, metric
from fraud_signals import CACHE, DAY, TEST_START
from intervals import ap_rank, bounds, weighted_ap
from tabformer import RESULTS, SEED


def main():
    with np.load(RESULTS / "fraud_ensemble_predictions.npz") as data:
        ids, y = data["row_id"], data["fraud"]
        baseline, blended = data["xgb_fields"], data["logistic_blend"]
        with np.load(RESULTS / "fraud_blend_fit.npz") as blend:
            groups = {
                "trees_only": ["xgb_fields", "xgb_history", "catboost_history"],
                "all_except_merchant": [name for name in blend.files if name not in ("fraud", "merchant")],
                "all_except_activity": [name for name in blend.files if name not in ("fraud", "seasonal", "burst_model")],
                "all_except_habits": [name for name in blend.files if name not in ("fraud", "habits_model")],
            }
            alternatives = {}
            for name, signals in groups.items():
                x = as_logit(np.column_stack([blend[key] for key in signals]))
                fit = logistic(x, blend["fraud"])
                z = as_logit(np.column_stack([data[key] for key in signals]))
                alternatives[name] = metric(y, fit.predict_proba(z)[:, 1])

    timeline = (pl.scan_parquet(CACHE).filter(pl.col("minute") >= TEST_START)
                .select("row_id", "minute").collect())
    assert np.array_equal(timeline["row_id"].to_numpy(), ids)
    weeks = (timeline["minute"].to_numpy() - TEST_START) // (7 * DAY)
    groups, cluster = np.unique(weeks, return_inverse=True)
    base_rank, mix_rank = [ap_rank(score, y, cluster) for score in (baseline, blended)]
    rng = np.random.default_rng(SEED)
    changes = []
    for _ in range(250):
        counts = np.bincount(rng.integers(0, len(groups), size=len(groups)), minlength=len(groups))
        changes.append(weighted_ap(mix_rank, counts) - weighted_ap(base_rank, counts))

    k = int(len(y) * .001)
    a, b = [np.argsort(-score, kind="stable")[:k] for score in (baseline, blended)]
    unique_only = np.setdiff1d(b, a)
    bands = []
    for lo, hi in zip([0, .001, .005, .01, .025], [.001, .005, .01, .025, 1.01]):
        use = (blended >= lo) & (blended < hi)
        if use.any():
            bands.append({"lower": lo, "upper": hi, "count": int(use.sum()),
                          "mean_probability": float(blended[use].mean()),
                          "observed_fraction": float(y[use].mean())})
    metrics = {
        "fraud_detected_only_by_blend": int(y[unique_only].sum()),
        "fraud_detected_only_by_fields": int(y[np.setdiff1d(a, b)].sum()),
        "delta_ap_week_ci95": bounds(changes), "weeks": len(groups), "bootstrap_repetitions": len(changes),
        "probability_bands": bands, "remove_signal_groups": alternatives,
    }
    (RESULTS / "fraud_diagnostics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
