"""Train the fraud classifiers from scratch and compare on fixed Pragmatiq cohorts."""
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import polars as pl
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent
SEED = 42
SPLITS = ("train", "validation", "test")
CAT = ["mcc", "country", "currency", "channel"]
STATIC = ["log_gbp", "hour", "weekday"]
BEHAVIOR = ["log_gap_h", "count_1h", "count_4h", "count_24h", "count_168h", "count_720h",
            "amount_delta_30d", "prior_merchant"]
HISTORY = [*BEHAVIOR, "prior_country", "prior_currency"]


def metrics(y, score):
    assert len(y) == len(score) and np.isfinite(score).all() and 0 < y.sum() < len(y)
    count = max(1, len(y) // 1000)
    top = np.argsort(-score, kind="stable")[:count]
    caught = int(y[top].sum())
    return {"rows": len(y), "frauds": int(y.sum()), "ap": float(average_precision_score(y, score)),
            "roc_auc": float(roc_auc_score(y, score)), "alerts": count, "caught": caught,
            "precision_at_budget": caught / count, "recall_at_budget": caught / int(y.sum())}


def main():
    rng = np.random.default_rng(SEED)
    parts = [pl.read_parquet(ROOT / "data" / f"{s}.parquet") for s in SPLITS]
    labels = [p["label"].to_numpy() for p in parts]
    manifests = [json.loads((ROOT / "data" / s / "manifest.json").read_text()) for s in SPLITS]
    assert len({m["config"]["seed"] for m in manifests}) == 3
    calibration = []
    for s, part, m in zip(SPLITS, parts, manifests):
        y = part["label"]
        calibration.append({"split": s, "seed": m["config"]["seed"], "rows": len(part),
                            "frauds": int(y.sum()), "clients": part["user_id"].n_unique(),
                            "fraud_clients": part.filter(pl.col("label") == 1)["user_id"].n_unique(),
                            "events_generated": m["n_events"]})
    positive, negative = np.flatnonzero(labels[0]), np.flatnonzero(labels[0] == 0)
    train = np.sort(np.r_[positive, rng.choice(negative, min(len(negative), 500_000-len(positive)), replace=False)])
    val, test = labels[1:]
    train_y = labels[0][train]
    test_mcc = parts[2]["mcc"].to_numpy()
    mcc_support = parts[0].filter(pl.col("label") == 1)["mcc"].drop_nulls().unique().to_list()
    overlap = (parts[2]["channel"].to_numpy() == "online") & np.isin(test_mcc, mcc_support)
    p, n = np.flatnonzero(test), np.flatnonzero(test == 0)
    sample = np.sort(np.r_[rng.choice(p, 112, replace=False), rng.choice(n, 99_888, replace=False)])
    assert len(sample) == 100_000 and test[sample].sum() == 112
    reports = ("validation", "test_natural", "test_100k_112", "test_online_shared_mcc")
    selections = ((val, slice(None)), (test, slice(None)), (test[sample], sample), (test[overlap], overlap))
    assert overlap.sum() and test[overlap].sum()
    chosen = [parts[0][train], *parts[1:]]
    columns = [*CAT, *STATIC, *HISTORY]
    x = [p.select(columns).with_columns(pl.col(CAT).fill_null("MISSING")).to_pandas() for p in chosen]
    scores = {}
    fits = {}

    def record(name, model, inputs):
        scores[name] = [model.predict_proba(d)[:, 1] for d in inputs[1:]]
        print(name, round(average_precision_score(val, scores[name][0]), 5), flush=True)

    for name, numeric, cats in (("transaction", STATIC, CAT), ("history", STATIC + HISTORY, CAT),
                                ("behavior_only", BEHAVIOR, [])):
        cols = [*numeric, *cats]
        X = [a[cols] for a in x]
        if name in ("history", "behavior_only"):
            encode = ColumnTransformer([
                ("numerical", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                            StandardScaler()), numeric),
                ("category", OneHotEncoder(handle_unknown="ignore"), cats),
            ])
            model = make_pipeline(encode, LogisticRegression(C=1, max_iter=350))
            model.fit(X[0], train_y)
            record(f"logistic_{name}", model, X)
        encode = ColumnTransformer([("category", OrdinalEncoder(handle_unknown="use_encoded_value",
                                                                unknown_value=-1), cats)],
                                   remainder="passthrough")
        encode.fit(X[0])
        arr = [encode.transform(a).astype("float32") for a in X]
        xgb = XGBClassifier(n_estimators=450, learning_rate=.07, max_depth=5, subsample=.9,
                            colsample_bytree=.9, tree_method="hist", eval_metric="aucpr",
                            early_stopping_rounds=35, n_jobs=6, random_state=SEED)
        xgb.fit(arr[0], train_y, eval_set=[(arr[1], val)], verbose=False)
        record(f"xgboost_{name}", xgb, arr)
        fits[f"xgboost_{name}"] = {"trees": xgb.best_iteration + 1}
        if name != "behavior_only":
            cat = CatBoostClassifier(iterations=330, depth=6, learning_rate=.09, cat_features=cats,
                                     max_ctr_complexity=1, eval_metric="PRAUC", early_stopping_rounds=35,
                                     thread_count=6, random_seed=SEED, verbose=False, allow_writing_files=False)
            cat.fit(X[0], train_y, eval_set=(X[1], val))
            record(f"catboost_{name}", cat, X)
            fits[f"catboost_{name}"] = {"trees": cat.tree_count_}
    # A fixed equal-weight comparison on each model's rank relative to validation scores.
    members = ("logistic_history", "xgboost_history", "catboost_history")
    blend = []
    for i in range(2):
        ranks = []
        for k in members:
            reference = np.sort(scores[k][0])
            rank = (np.searchsorted(reference, scores[k][i], side="left")
                    + np.searchsorted(reference, scores[k][i], side="right")) / (2 * len(reference))
            ranks.append(rank)
        blend.append(np.mean(ranks, axis=0))
    scores["rank_blend"] = blend
    winner = max(scores, key=lambda k: average_precision_score(val, scores[k][0]))
    tables = {}
    for key, (v_score, t_score) in scores.items():
        slices = [score[loc] for score, (_, loc) in zip([v_score, *[t_score]*3], selections)]
        tables[key] = {s: metrics(y, p) for s, ((y, _), p) in zip(reports, zip(selections, slices))}
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    info = {"cohorts": calibration, "training_rows_used": len(train), "training_fraud": int(train_y.sum()),
            "selected_on_validation": winner, "online_support_mcc": mcc_support,
            "versions": {p: version(p) for p in ("numpy", "scikit-learn", "xgboost", "catboost", "polars", "pragmatiq")},
            "fits": fits, "metrics": tables}
    (out / "metrics.json").write_text(json.dumps(info, indent=2))
    np.savez_compressed(out / "predictions.npz", test_y=test, val_y=val, matched_100k=sample,
                        online_shared_mcc=overlap, **{f"test_{k}": t for k, (_, t) in scores.items()},
                        **{f"val_{k}": v for k, (v, _) in scores.items()})
    print(json.dumps(calibration), "winner", winner, flush=True)


if __name__ == "__main__":
    main()
