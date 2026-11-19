"""Verify prediction alignment and test the first fraud in each simulated episode."""
import json
from pathlib import Path

import numpy as np
import polars as pl

from benchmark import metrics

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    output = ROOT / "results"
    report = json.loads((output / "metrics.json").read_text())
    test = pl.read_parquet(ROOT / "data/test.parquet", columns=["user_id", "ts", "label"])
    fraud = (test.with_row_index("row").filter(pl.col("label") == 1)
             .unique(subset=["user_id"], keep="first", maintain_order=True))
    # "First" means the first retained card payment, after the missing-type filter.
    first = fraud["row"].to_numpy()
    assert len(first) >= 112
    rng = np.random.default_rng(2026)
    y = test["label"].to_numpy()
    negative = np.flatnonzero(y == 0)
    picked = np.sort(np.r_[rng.choice(first, 112, replace=False),
                           rng.choice(negative, 99_888, replace=False)])
    assert y[picked].sum() == 112
    results = {}
    with np.load(output / "predictions.npz") as saved:
        assert np.array_equal(y, saved["test_y"])
        matched = saved["matched_100k"]
        overlap = saved["online_shared_mcc"]
        for model, rows in report["metrics"].items():
            scores = saved[f"test_{model}"]
            for name, i in (("test_natural", slice(None)), ("test_100k_112", matched),
                            ("test_online_shared_mcc", overlap)):
                assert np.isclose(metrics(y[i], scores[i])["ap"], rows[name]["ap"])
            results[model] = metrics(y[picked], scores[picked])
    with np.load(output / "neural_predictions.npz") as neural:
        assert np.array_equal(neural["test_y"], y)
        assert np.array_equal(neural["matched_100k"], matched)
        assert np.array_equal(neural["online_shared_mcc"], overlap)
        scores = neural["test_neural"]
        expected = json.loads((output / "neural_metrics.json").read_text())
        for name, i in (("test_natural", slice(None)), ("test_100k_112", matched),
                        ("test_online_shared_mcc", overlap)):
            assert np.isclose(metrics(y[i], scores[i])["ap"], expected[name]["ap"])
        results["neural"] = metrics(y[picked], scores[picked])
    (output / "first_fraud_audit.json").write_text(json.dumps(
        {"eligible_first_frauds": len(first), "seed": 2026, "metrics": results}, indent=2))
    print(json.dumps({k: round(v["ap"], 4) for k, v in results.items()}))
