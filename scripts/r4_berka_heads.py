"""Compare small Berka classifiers with and without fixed IBM embeddings."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

import r3_berka_foundation as berka
from r3_berka_transfer import embed_histories, load_encoder

SEED = berka.SEED


def evaluate(model, grid, x, y, folds):
    ap, roc = [], []
    for tr, te in folds:
        inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
        search = GridSearchCV(model, grid, cv=inner, scoring="average_precision")
        search.fit(x[tr], y[tr])
        score = search.predict_proba(x[te])[:, 1]
        ap.append(average_precision_score(y[te], score))
        roc.append(roc_auc_score(y[te], score))
    return {"ap": float(np.mean(ap)), "ap_fold_sd": float(np.std(ap)),
            "roc_auc": float(np.mean(roc))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transformer", type=Path, required=True)
    parser.add_argument("--gru", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    start = perf_counter()
    torch.set_num_threads(1)
    device = torch.device("cpu")
    ev, _, valid, aggregates, _, y = berka.histories_and_aggregates(*berka.read_data())
    assert len(y) == 234 and int(y.sum()) == 31
    assert not np.any(ev[..., [1, 2, 3, 4, 7, 8, 9, 10, 11]])
    inputs = {"aggregates": aggregates}
    for name, arch, path in (("transformer", "causal", args.transformer), ("gru", "gru", args.gru)):
        emb = embed_histories(load_encoder(arch, path, True, device), ev, valid, device)
        inputs[name] = np.column_stack((aggregates, emb))

    folds = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED).split(aggregates, y))
    methods = {}
    regularization = {"logisticregression__C": [.001, .01, .1, 1, 10]}
    for name, x in inputs.items():
        scores = methods[name] = {}
        logistic = LogisticRegression(class_weight="balanced", max_iter=3000)
        scores["logistic"] = evaluate(make_pipeline(StandardScaler(), logistic), regularization, x, y, folds)
        if name != "aggregates":
            # Project only the embedding. Keep the 22 aggregates as separate features.
            transform = ColumnTransformer([
                ("agg", StandardScaler(), slice(0, aggregates.shape[1])),
                ("embedding", make_pipeline(StandardScaler(), PCA(svd_solver="randomized", random_state=SEED)),
                 slice(aggregates.shape[1], None)),
            ])
            scores["pca_logistic"] = evaluate(
                make_pipeline(transform, logistic),
                {"columntransformer__embedding__pca__n_components": [4, 8],
                 "logisticregression__C": [.01, .1, 1]}, x, y, folds)
        forest = RandomForestClassifier(n_estimators=100, class_weight="balanced",
                                        random_state=SEED, n_jobs=1)
        scores["random_forest"] = evaluate(forest, {"max_depth": [2, 4], "min_samples_leaf": [5]}, x, y, folds)
        boost = XGBClassifier(n_estimators=100, learning_rate=.05, tree_method="hist",
                              random_state=SEED, n_jobs=1)
        scores["xgboost"] = evaluate(boost, {"max_depth": [1, 2]}, x, y, folds)
        print(name, scores, flush=True)

    result = {"loans": len(y), "positive_loans": int(y.sum()), "outer_folds": len(folds),
              "inner_folds": 3, "cv_seed": SEED, "checkpoint_seed": 42,
              "history": "up to eight strictly pre-loan account transactions",
              "methods": methods, "seconds": round(perf_counter() - start, 1)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
