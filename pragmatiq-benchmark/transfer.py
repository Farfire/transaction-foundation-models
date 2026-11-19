"""Retrain the IBM score-combination recipes on Pragmatiq, with local embeddings."""
import argparse
import json

import numpy as np
import pandas as pd
import polars as pl
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from xgboost import XGBClassifier

from benchmark import BEHAVIOR, CAT, HISTORY, ROOT, SEED, SPLITS, STATIC, metrics


def priors(parts, y, ids, train):
    matrices = [np.zeros((len(u), 2), dtype="float32") for u in ids]
    folds = [ids[0][train] % 4 != i for i in range(4)]
    for i, name in enumerate(("merchant", "mcc")):
        codes = pd.factorize(pd.concat([f[name].fillna("MISSING") for f in parts], ignore_index=True))[0]
        chunks = np.split(codes, np.cumsum([len(a) for a in y])[:-1])
        size = int(codes.max()) + 1
        for base in [*folds, np.ones(len(train), dtype=bool)]:
            loc = train[base]
            counts = np.bincount(chunks[0][loc], minlength=size)
            fraud = np.bincount(chunks[0][loc], weights=y[0][loc], minlength=size)
            rate = (fraud + 100*y[0][loc].mean())/(counts+100)
            if base.all():
                for j in (1, 2):
                    matrices[j][:, i] = rate[chunks[j]]
            else:
                withheld = ids[0] % 4 == (ids[0][train][~base][0] % 4)
                matrices[0][withheld, i] = rate[chunks[0][withheld]]
    return matrices


def additional(df, personal):
    if personal:
        first = df["prior_merchant"].to_numpy() == 0
        log_gbp = np.nan_to_num(df["log_gbp"].to_numpy(), nan=0)
        delta = np.nan_to_num(df["amount_delta_30d"].to_numpy(), nan=0)
        return np.column_stack((first, first*log_gbp, first*np.maximum(0, delta), first*np.maximum(0, -delta)))
    ts = df["ts"].cast(pl.Int64).to_numpy()
    features = []
    for cols in (["merchant"], ["merchant", "user_id"]):
        key = df.select(cols).hash_rows(seed=SEED).to_numpy()
        order = np.lexsort((ts, key))
        dtype = np.dtype([("key", "uint64"), ("ts", "int64")])
        values = np.empty(len(df), dtype=dtype)
        values["key"], values["ts"] = key, ts
        end = np.searchsorted(values[order], values)
        for days in (1, 7):
            earlier = values.copy()
            earlier["ts"] -= days*86_400_000_000
            features.append(end-np.searchsorted(values[order], earlier))
    result = np.column_stack((features[0]-features[2], features[1]-features[3]))
    assert (result >= 0).all()
    return np.log1p(result)


def save(scores, y, early, name):
    out = ROOT / "results"
    with np.load(out / "predictions.npz") as reference:
        assert np.array_equal(y[2], reference["test_y"])
        matched = reference["matched_100k"]
    result = {k: {"validation": metrics(y[1][~early], v[~early]),
                  "test_100k": metrics(y[2][matched], t[matched]), "test_full": metrics(y[2], t)}
              for k, (v,t) in scores.items()}
    (out / f"{name}_metrics.json").write_text(json.dumps(result, indent=2))
    np.savez_compressed(out / f"{name}_predictions.npz", test_y=y[2], matched_100k=matched,
                        **{f"test_{k}": t for k, (_,t) in scores.items()})
    print({k: round(v["test_100k"]["ap"], 4) for k, v in result.items()}, flush=True)


def save_matched_test(scores, y, early):
    out = ROOT / "results"
    ibm = json.loads((out / "cross_dataset_operating_metrics.json").read_text())
    ref = ibm["logistic_timestral_24h"]["ibm_full"]
    size = 2_000_000
    frauds = round(size * ref["frauds"] / ref["rows"])
    p, n = np.flatnonzero(y[2]), np.flatnonzero(y[2] == 0)
    rng = np.random.default_rng(87204)
    index = np.sort(np.r_[rng.choice(p, frauds, replace=False),
                          rng.choice(n, size-frauds, replace=False)])
    test_y = y[2][index]
    assert (len(test_y), int(test_y.sum())) == (size, frauds)
    result = {"seed": 87204, "test_pool_rows": len(y[2]), "test_pool_frauds": int(y[2].sum()),
              "ibm_full_rows": ref["rows"], "ibm_full_frauds": ref["frauds"], "models": {}}
    store = {}
    for key in ("refitted_4h_plus_personal", "logistic_timestral_24h"):
        v, t = scores[key]
        test_p = t[index]
        # All thresholds are derived before applying them to the fresh test.
        positive = np.sort(v[~early & (y[1] == 1)])[::-1]
        threshold = positive[int(np.ceil(.90*len(positive)))-1]
        hit = test_p >= threshold
        details = metrics(test_y, test_p)
        details.update(validation_threshold=float(threshold),
                       detected_at_validation_threshold=int(test_y[hit].sum()),
                       false_positives_at_validation_threshold=int(hit.sum()-test_y[hit].sum()))
        result["models"][key] = details
        store[key] = test_p
    (out / "pragmatiq_test_2m.json").write_text(json.dumps(result, indent=2))
    np.savez_compressed(out / "pragmatiq_test_2m_predictions.npz", row_index=index, label=test_y, **store)
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-only", action="store_true")
    parser.add_argument("--test-2m", action="store_true")
    args = parser.parse_args()
    assert not (args.raw_only and args.test_2m)
    splits = ("train", "validation", "test_2m") if args.test_2m else SPLITS
    parts = [pl.read_parquet(ROOT / "data" / f"{s}.parquet") for s in splits]
    frames = [f.to_pandas() for f in parts]
    y = [f["label"].to_numpy() for f in parts]
    ids = [f["user_id"].str.slice(2).cast(pl.Int32).to_numpy() for f in parts]
    rng = np.random.default_rng(SEED)
    p, n = np.flatnonzero(y[0]), np.flatnonzero(y[0] == 0)
    train = np.sort(np.r_[p, rng.choice(n, 500_000-len(p), replace=False)])
    users = np.unique(ids[1])
    rng.shuffle(users)
    early = np.isin(ids[1], users[::2])
    assert y[1][early].sum() and y[1][~early].sum()
    static = [f[[*CAT, *STATIC]].copy() for f in frames]
    for f in static:
        f[CAT] = f[CAT].fillna("MISSING")
    ordinal = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit(static[0][CAT].iloc[train])
    x = [np.column_stack((ordinal.transform(f[CAT]), f[STATIC])).astype("float32") for f in static]
    embeddings = []
    for part, split, uid in zip(parts, splits, ids):
        with np.load(ROOT / "data" / f"{split}_embeddings.npz") as saved:
            assert np.array_equal(saved["users"], uid)
            assert np.array_equal(saved["ts"], part["ts"].cast(pl.Int64).to_numpy())
            embeddings.append(saved["embedding"])
    scores = {}
    coefficients = {}

    def collect(name, model, vectors):
        pred = [model.predict_proba(a)[:, 1] for a in vectors[1:]]
        scores[name] = pred
        print(name, round(average_precision_score(y[1][~early], pred[0][~early]), 5), flush=True)

    def train_pair(name, inputs, cat=True, xgb=True):
        if xgb:
            model = XGBClassifier(n_estimators=330, max_depth=5, learning_rate=.08, subsample=.9,
                                  colsample_bytree=.9, tree_method="hist", n_jobs=5, random_state=SEED,
                                  eval_metric="aucpr", early_stopping_rounds=32)
            model.fit(inputs[0][train], y[0][train], eval_set=[(inputs[1][early], y[1][early])], verbose=False)
            collect("xgb_"+name, model, inputs)
        if cat:
            model = CatBoostClassifier(iterations=260, depth=6, learning_rate=.09, eval_metric="PRAUC",
                                       early_stopping_rounds=30, random_seed=SEED, thread_count=5,
                                       verbose=False, allow_writing_files=False)
            model.fit(inputs[0][train], y[0][train], eval_set=(inputs[1][early], y[1][early]))
            collect("cat_"+name, model, inputs)

    if args.raw_only:
        raw_categories = [*CAT, "merchant"]
        raw_frames = [f[raw_categories].fillna("MISSING") for f in frames]
        raw_ordinal = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit(raw_frames[0].iloc[train])
        raw_inputs = [np.column_stack((raw_ordinal.transform(c), f[["amount", "hour", "weekday"]],
                                      f["ts"].dt.month, f["ts"].dt.day)).astype("float32")
                      for c, f in zip(raw_frames, frames)]
        train_pair("raw_local", raw_inputs, cat=False)
        train_pair("raw_local_plus_embeddings", [np.column_stack(pair) for pair in zip(raw_inputs, embeddings)], cat=False)
        del raw_inputs
        save(scores, y, early, "raw_transfer")
        return
    paths = [ROOT / "data" / f"{s}_forecasts.npz" for s in splits]
    forecasts = []
    for f, uid, path in zip(parts, ids, paths):
        with np.load(path) as cached:
            assert np.array_equal(cached["users"], uid)
            assert np.array_equal(cached["ts"], f["ts"].cast(pl.Int64).to_numpy())
            forecasts.append({s: cached[s] for s in ("24h", "4h")})
    combined = [np.column_stack(pair) for pair in zip(x, embeddings)]
    rates = priors(frames, y, ids, train)
    raw_history = [f[HISTORY].to_numpy().astype("float32") for f in frames]
    history = [np.column_stack(row) for row in zip(x, raw_history, rates)]
    train_pair("fields", x, cat=not args.test_2m)
    if not args.test_2m:
        train_pair("embeddings_only", embeddings, cat=False)
    train_pair("embeddings", combined)
    del embeddings, combined
    train_pair("history", history)
    for name, columns in (("volume", [k for k in BEHAVIOR if k.startswith(("count_", "log_gap"))]),
                          ("habits", ["log_gbp", "amount_delta_30d", "prior_merchant"])):
        vectors = [f[columns].to_numpy().astype("float32") for f in frames]
        clf = HistGradientBoostingClassifier(max_iter=130, max_leaf_nodes=20, min_samples_leaf=60,
                                             early_stopping=False, random_state=SEED)
        clf.fit(vectors[0][train], y[0][train])
        collect(name, clf, vectors)
    for i, name in enumerate(("merchant", "sector")):
        scores[name] = [r[:, i] for r in rates[1:]]
    base = ["xgb_fields", "xgb_embeddings", "cat_embeddings", "xgb_history", "cat_history",
            "volume", "habits", "merchant", "sector"]

    def layer(name, members, features=(), frozen=None):
        z = [np.column_stack([logit(np.clip(scores[m][i], 1e-7, 1-1e-7)) for m in members])
             for i in range(2)]
        if features:
            scale = StandardScaler().fit(features[0][~early])
            extra = [scale.transform(f) for f in features]
            if frozen is not None:
                offset = frozen[0][~early]
                x_fit, target = extra[0][~early], y[1][~early]
                def objective(w):
                    p = offset + x_fit @ w
                    return ((np.logaddexp(0, p)-target*p).sum() + 5*(w @ w),
                            x_fit.T @ (expit(p)-target) + 10*w)
                fit = minimize(objective, np.zeros(extra[0].shape[1]), jac=True, method="L-BFGS-B")
                assert fit.success, fit.message
                scores[name] = [expit(w + x @ fit.x) for w, x in zip(frozen, extra)]
                return
            z = [np.column_stack((w,f)) for w, f in zip(z, extra)]
        fit = LogisticRegression(C=.1, max_iter=500).fit(z[0][~early], y[1][~early])
        feature_names = list(members)
        if features:
            feature_names += [f"additional_{i}" for i in range(extra[0].shape[1])]
        coefficients[name] = {"intercept": float(fit.intercept_[0]),
                              "weights": dict(zip(feature_names, fit.coef_[0].tolist()))}
        if features:
            coefficients[name]["additional_mean"] = scale.mean_.tolist()
            coefficients[name]["additional_scale"] = scale.scale_.tolist()
        collect(name, fit, [None, *z])
        return [fit.decision_function(a) for a in z]

    layer("strict_logistic", base)
    for scale in ("24h", "4h"):
        values = [f[scale] for f in forecasts]
        vectors = [np.column_stack(pair) for pair in zip(history, values)]
        train_pair("history_timestral_"+scale, vectors)
        clean = [np.nan_to_num(a, nan=0) for a in values]
        direct = LogisticRegression(C=.1).fit(clean[0][train], y[0][train])
        collect("timestral_"+scale, direct, clean)
        names = base + [f"{m}_history_timestral_{scale}" for m in ("xgb", "cat")] + ["timestral_"+scale]
        frozen = layer("logistic_timestral_"+scale, names)
    personal = [additional(p, True) for p in parts[1:]]
    if args.test_2m:
        layer("refitted_4h_plus_personal", names, personal)
        save_matched_test(scores, y, early)
        fitted = {k: coefficients[k] for k in ("refitted_4h_plus_personal", "logistic_timestral_24h")}
        (ROOT / "results" / "pragmatiq_combination_weights.json").write_text(json.dumps(fitted, indent=2))
        return
    peers = [additional(p, False) for p in parts[1:]]
    both = [np.column_stack(pair) for pair in zip(personal, peers)]
    for label, features in (("personal", personal), ("peers", peers), ("both", both)):
        layer("refitted_4h_plus_"+label, names, features)
        layer("frozen_4h_plus_"+label, names, features, frozen)
    save(scores, y, early, "transfer")


if __name__ == "__main__":
    main()
