"""Pick a fraud head on validation AP, then score the selected model once on test."""
import json
from time import perf_counter

import numpy as np
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier

from tabformer import RESULTS, SEED, encode_raw, frames, raw_features, save_scores
from temporal import features


def main():
    start = perf_counter()
    parts = frames()
    y = [part.fraud.to_numpy() for part in parts]
    ids = [part.row_id.to_numpy() for part in parts]
    raw = [raw_features(part) for part in parts]
    numeric = encode_raw(raw)
    time = features(parts)
    candidates = []
    for variant, cols in (("boost_ap", numeric), ("boost_ap_time", [np.hstack(p) for p in zip(numeric, time)])):
        model = XGBClassifier(n_estimators=700, max_depth=7, learning_rate=.06, min_child_weight=10,
                              subsample=.8, colsample_bytree=.9, tree_method="hist", n_jobs=4,
                              random_state=SEED, early_stopping_rounds=40, eval_metric="aucpr")
        model.fit(cols[0], y[0], eval_set=[(cols[1], y[1])], verbose=False)
        val = average_precision_score(y[1], model.predict_proba(cols[1])[:, 1])
        candidates.append((float(val), variant, cols, model, model.best_iteration + 1))
        print(variant, round(val, 6), flush=True)

    cat_cols = ["User", "Card", "Use Chip", "Merchant Name", "Merchant City", "Merchant State", "Zip", "MCC"]
    cat_raw = [frame.assign(**{name: frame[name].astype(str).fillna("MISSING")
                               for name in cat_cols}) for frame in raw]
    model = CatBoostClassifier(iterations=650, depth=7, learning_rate=.08, thread_count=4,
                               random_seed=SEED, eval_metric="PRAUC", od_type="Iter", od_wait=40,
                               allow_writing_files=False, verbose=False)
    model.fit(cat_raw[0], y[0], eval_set=(cat_raw[1], y[1]), cat_features=cat_cols, use_best_model=True)
    val = average_precision_score(y[1], model.predict_proba(cat_raw[1])[:, 1])
    candidates.append((float(val), "catboost_native", cat_raw, model, model.tree_count_))
    print("catboost_native", round(val, 6), flush=True)

    _, variant, cols, model, trees = max(candidates, key=lambda entry: entry[0])
    (RESULTS / "head_selection.json").write_text(json.dumps(
        {"criteria": "AP on validation only", "selected": variant,
         "candidates": {name: {"val_ap": ap, "trees": n} for ap, name, _, _, n in candidates}}, indent=2))
    save_scores("selected", model, cols, y, ids, start, trees, output_prefix="head")


if __name__ == "__main__":
    main()
