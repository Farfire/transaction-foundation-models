"""Recompute the shared-test AP scores and align recipe families across both datasets."""
import json

import numpy as np

from benchmark import ROOT, metrics


if __name__ == "__main__":
    out = ROOT / "results"
    ibm = json.loads((ROOT / "references/ibm_metrics.json").read_text())
    pragmatic = {}
    with np.load(out / "predictions.npz") as original:
        matched, labels = original["matched_100k"], original["test_y"]
        assert (len(matched), int(labels[matched].sum())) == (100_000, 112)
        for name in ("transfer", "raw_transfer"):
            part = json.loads((out / f"{name}_metrics.json").read_text())
            with np.load(out / f"{name}_predictions.npz") as saved:
                assert np.array_equal(labels, saved["test_y"])
                assert np.array_equal(matched, saved["matched_100k"])
                for key, report in part.items():
                    score = saved[f"test_{key}"]
                    assert np.isclose(metrics(labels[matched], score[matched])["ap"], report["test_100k"]["ap"])
                    assert np.isclose(metrics(labels, score)["ap"], report["test_full"]["ap"])
            pragmatic.update(part)
    aliases = {"xgb_raw_local": "xgb_raw_13", "xgb_raw_local_plus_embeddings": "xgb_combined_77"}
    rows = {aliases.get(k, k): {"ibm_100k_ap": ibm[aliases.get(k, k)]["ap_100k"],
                "pragmatiq_100k_ap": r["test_100k"]["ap"],
                "pragmatiq_full_ap": r["test_full"]["ap"]}
            for k, r in pragmatic.items() if aliases.get(k, k) in ibm}
    best = max(rows, key=lambda k: min(rows[k]["ibm_100k_ap"], rows[k]["pragmatiq_100k_ap"]))
    prior = json.loads((out / "metrics.json").read_text())
    result = {"best_minimum_ap": best,
              "pragmatiq_original_xgboost_history_ap": prior["metrics"]["xgboost_history"]["test_100k_112"]["ap"],
              "shared_recipe_families": rows,
              "ibm_recipes_without_literal_pragmatiq_counterpart": sorted(set(ibm) - set(rows))}
    (out / "cross_dataset.json").write_text(json.dumps(result, indent=2))
    print(best, rows[best])
    print("Pragmatiq extension best", max(pragmatic, key=lambda k: pragmatic[k]["test_100k"]["ap"]))
    for k in ("xgb_fields", "xgb_embeddings_only", "xgb_embeddings", "xgb_history",
              "strict_logistic", "logistic_timestral_24h", "logistic_timestral_4h", "refitted_4h_plus_personal"):
        print(k, rows[k])
