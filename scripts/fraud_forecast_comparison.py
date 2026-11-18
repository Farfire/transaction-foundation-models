"""Does the Timestral signal add value to XGBoost on the same 128 accounts?"""
import json

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier

from fraud_ensemble import metric, minute, tokens
from fraud_signals import CACHE, TEST_START, TRAIN_END
from tabformer import DATA, RESULTS, SEED


def main():
    saved = pl.read_parquet(CACHE)
    all_ids = saved["row_id"].to_numpy()
    all_tokens = tokens(all_ids)
    with np.load(DATA / "fraud_forecast_features.npz") as data:
        ids = data["row_id"]
        matched = np.searchsorted(all_ids, ids)
        valid = matched < len(all_ids)
        valid &= all_ids[np.minimum(matched, len(all_ids) - 1)] == ids
        index = matched[valid]
        season, timestral = [data[name][valid] for name in ("weekly_mean", "timestral_5m")]
    assert len(index) and len(np.unique(index)) == len(index)
    sample = saved[index]
    time, target = [sample[name].to_numpy() for name in ("minute", "fraud")]
    train, valid, test = time < TRAIN_END, (time >= TRAIN_END) & (time < minute("2018-03-15")), time >= TEST_START
    base = np.column_stack([all_tokens[index].astype("float32"),
                            sample.drop("row_id", "minute", "fraud").to_numpy().astype("float32")])
    info = {"train": int(train.sum()), "train_fraud": int(target[train].sum()),
            "validation": int(valid.sum()), "validation_fraud": int(target[valid].sum()),
            "test": int(test.sum()), "test_fraud": int(target[test].sum()), "models": {}}
    for name, values in [("baseline", base), ("plus_weekly", np.column_stack([base, season])),
                         ("plus_timestral", np.column_stack([base, timestral]))]:
        model = XGBClassifier(n_estimators=230, max_depth=5, learning_rate=.07, subsample=.8,
                              tree_method="hist", eval_metric="aucpr", n_jobs=4,
                              early_stopping_rounds=30, random_state=SEED)
        model.fit(values[train], target[train], eval_set=[(values[valid], target[valid])], verbose=False)
        p = model.predict_proba(values[test])[:, 1]
        metrics = metric(target[test], p)
        budget = metrics["at_budget"]["0.0010"]
        info["models"][name] = {"ap": metrics["ap"], "alerts": budget["alerts"], "frauds_found": budget["caught"],
                                "validation_ap": float(average_precision_score(target[valid],
                                                                               model.predict_proba(values[valid])[:, 1]))}
        print(name, info["models"][name], flush=True)
    (RESULTS / "fraud_forecast_comparison.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
