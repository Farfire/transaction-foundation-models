"""Evaluate tuned CatBoost, forecasting and score stacking on the NVIDIA notebook split."""
import argparse
import json

import numpy as np
import pandas as pd
import polars as pl
from catboost import CatBoostClassifier
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier

from fraud_ensemble import as_logit, minute, tokens
from fraud_signals import CACHE, LABEL_DELAY, TRAIN_END, packed
from tabformer import DATA, RESULTS, SEED, SPLITS, measure


def historical_rates(parts, times):
    train = parts[0]
    known = [np.minimum(t - LABEL_DELAY, TRAIN_END) for t in times]
    tm = times[0]
    bad = train.fraud.to_numpy()
    rates = [[] for _ in times]
    for column, smoothing in (("Merchant Name", 50), ("MCC", 100)):
        groups = pd.factorize(pd.concat([p[column] for p in parts], ignore_index=True))[0]
        groups = np.split(groups, np.cumsum([len(p) for p in parts])[:-1])
        keys = packed(groups[0], tm)
        index, positive = np.sort(keys), np.sort(keys[bad])
        for group, cutoff, output in zip(groups, known, rates):
            lo, hi = packed(group, np.zeros_like(cutoff)), packed(group, cutoff)
            n = np.searchsorted(index, hi) - np.searchsorted(index, lo)
            k = np.searchsorted(positive, hi) - np.searchsorted(positive, lo)
            assert (k <= n).all()
            output.extend(((k + smoothing * bad.mean()) / (n + smoothing), np.log1p(n)))
    return [np.column_stack(r).astype("float32") for r in rates]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--forecast", action="store_true", help="Add forecasts after the base comparison")
    args = parser.parse_args()
    report = RESULTS / "nvidia_fraud_extension.json"
    prior_fits = json.loads(report.read_text())["fits"] if args.forecast and report.exists() else {}

    columns = ["row_id", "fraud", "Merchant Name", "MCC"]
    parts = [pd.read_parquet(DATA / f"ibm_{s}.parquet", columns=columns) for s in SPLITS]
    ids, y = ([p[c].to_numpy() for p in parts] for c in ("row_id", "fraud"))
    assert [len(a) for a in y] == [1_000_000, 100_000, 100_000]
    assert [int(a.sum()) for a in y] == [24_924, 87, 112]
    history = pl.read_parquet(CACHE)
    keys = history["row_id"].to_numpy()
    locs = [np.searchsorted(keys, ids_) for ids_ in ids]
    for loc, row_id, label in zip(locs, ids, y):
        assert np.array_equal(keys[loc], row_id)
        assert np.array_equal(history["fraud"].to_numpy()[loc], label)
    fields = [tokens(keys)[loc] for loc in locs]
    times = [history["minute"].to_numpy()[loc] for loc in locs]
    volume = [c for c in history.columns if c.startswith(("account_", "card_"))]
    volume += ["expected_1h", "excess_1h", "ratio_1h"]
    habits = ["amount", "amount_ratio", "familiarity"]
    volume = [history[loc].select(volume).to_numpy().astype("float32") for loc in locs]
    habits = [history[loc].select(habits).to_numpy().astype("float32") for loc in locs]
    rates = historical_rates(parts, times)
    del history, parts
    x_history = [np.column_stack(cols) for cols in zip(fields, volume, habits, rates)]
    early = times[1] < minute("2018-05-01")
    assert y[1][early].sum() >= 15 and y[1][~early].sum() >= 15
    print("Validation", int(early.sum()), int(y[1][early].sum()), int(y[1][~early].sum()), flush=True)

    scores = {}
    fitted = {}

    def collect(model, inputs):
        return [model.predict_proba(x)[:, 1] for x in inputs[1:]]

    def load_saved(file):
        with np.load(RESULTS / file) as saved:
            for split, i in (("val", 1), ("test", 2)):
                assert np.array_equal(saved[f"{split}_id"], ids[i])
                assert np.array_equal(saved[f"{split}_y"], y[i])
            return [saved["val_score"], saved["test_score"]]

    def cat_search(name, inputs, search):
        candidates = []
        if name in prior_fits:
            params = prior_fits[name]
            search = [(params["depth"], params["learning_rate"])]
        for depth, rate in search:
            model = CatBoostClassifier(iterations=450, depth=depth, learning_rate=rate,
                                       eval_metric="PRAUC", random_seed=SEED, thread_count=5,
                                       allow_writing_files=False)
            model.fit(inputs[0], y[0], eval_set=(inputs[1][early], y[1][early]),
                      early_stopping_rounds=50, verbose=False)
            val_ap = average_precision_score(y[1][early], model.predict_proba(inputs[1][early])[:, 1])
            candidates.append((val_ap, model, depth, rate))
        val_ap, model, depth, rate = max(candidates, key=lambda result: result[0])
        scores[name] = collect(model, inputs)
        fitted[name] = {"depth": depth, "learning_rate": rate, "trees": model.tree_count_, "early_ap": val_ap}
        print(name, fitted[name], flush=True)

    def xgb(name, inputs):
        model = XGBClassifier(n_estimators=450, max_depth=6, learning_rate=.05, subsample=.85,
                              colsample_bytree=.9, n_jobs=5, random_state=SEED, tree_method="hist",
                              eval_metric="aucpr", early_stopping_rounds=50)
        model.fit(inputs[0], y[0], eval_set=[(inputs[1][early], y[1][early])], verbose=False)
        scores[name] = collect(model, inputs)

    scores["xgb_fields"] = load_saved("ibm_shared_fields.npz")
    scores["xgb_embeddings"] = load_saved("ibm_shared_fields_combined.npz")
    scores["cat_previous"] = load_saved("nvidia_split_catboost_combined.npz")
    matrices = [np.load(DATA / f"ibm_{s}_embeddings.npy", mmap_mode="r") for s in SPLITS]
    pca = PCA(n_components=64, svd_solver="randomized", random_state=SEED)
    embeddings = [pca.fit_transform(matrices[0]), *(pca.transform(m) for m in matrices[1:])]
    search = [(5, .05), (7, .06), (8, .035)]
    cat_search("cat_fields", fields, search)
    cat_search("cat_embeddings", [np.column_stack(pair) for pair in zip(fields, embeddings)], search)
    del matrices, embeddings
    cat_search("cat_history", x_history, search)
    xgb("xgb_history", x_history)
    for name, inputs in (("volume", volume), ("habits", habits)):
        model = HistGradientBoostingClassifier(max_iter=190, learning_rate=.09, max_leaf_nodes=20,
                                               min_samples_leaf=90, early_stopping=False, random_state=SEED)
        model.fit(inputs[0], y[0])
        scores[name] = collect(model, inputs)
    for index, name in ((0, "merchant"), (2, "sector")):
        scores[name] = [r[:, index] for r in rates[1:]]

    def blend(name, members):
        v, t = [np.column_stack([as_logit(scores[m][i]) for m in members]) for i in range(2)]
        fit = LogisticRegression(C=.1, max_iter=500).fit(v[~early], y[1][~early])
        scores[name] = [fit.predict_proba(x)[:, 1] for x in (v, t)]
        fitted[name] = dict(zip(members, fit.coef_[0].tolist()))

    specialists = ["xgb_history", "cat_history", "volume", "habits", "merchant", "sector"]
    blend("strict_logistic", ["xgb_fields", "xgb_embeddings", "cat_embeddings", *specialists])
    with np.load(RESULTS / "fraud_ensemble_predictions.npz") as saved:
        where = np.searchsorted(saved["row_id"], ids[2])
        assert np.array_equal(saved["row_id"][where], ids[2])
        assert np.array_equal(saved["fraud"][where], y[2])
        frozen = measure(y[2], saved["logistic_blend"][where])

    def save():
        tests = {name: measure(y[2], test) for name, (_, test) in scores.items()}
        report.write_text(json.dumps({"test_rows": len(ids[2]), "test_fraud": int(y[2].sum()),
                                       "frozen_old_logistic": frozen, "test": tests, "fits": fitted}, indent=2))
        np.savez_compressed(report.with_suffix(".npz"), test_id=ids[2], test_y=y[2],
                            **{name: pair[1] for name, pair in scores.items()})
        print({name: round(result["ap"], 6) for name, result in tests.items()} | {"old": frozen["ap"]}, flush=True)

    if not args.forecast:
        save()
        return
    forecast = DATA / "nvidia_timestral_features.npz"
    with np.load(forecast) as saved:
        assert np.array_equal(saved["row_id"], np.concatenate(ids))
        for scale in ("24h", "4h"):
            surprise = saved[f"timestral_surprise_{scale}"]
            feats = np.column_stack([saved[f"timestral_expected_{scale}"], surprise])
            split = np.split(feats, [len(y[0]), len(y[0]) + len(y[1])])
            assert np.isfinite(split[1]).all() and np.isfinite(split[2]).all()
            direct = LogisticRegression(C=.1).fit(split[1][early], y[1][early])
            scores[f"timestral_{scale}"] = collect(direct, split)
            augmented = [np.column_stack(pair) for pair in zip(x_history, split)]
            xgb(f"xgb_history_timestral_{scale}", augmented)
            params = fitted["cat_history"]
            cat_search(f"cat_history_timestral_{scale}", augmented, [(params["depth"], params["learning_rate"])])
            forecast_members = [f"xgb_history_timestral_{scale}", f"cat_history_timestral_{scale}", f"timestral_{scale}"]
            blend(f"logistic_timestral_{scale}", ["xgb_fields", "xgb_embeddings", "cat_embeddings", *specialists,
                                                *forecast_members])
    save()


if __name__ == "__main__":
    main()
