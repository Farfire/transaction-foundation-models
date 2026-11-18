"""Compare specialists, fraud classifiers and score blends on the same future purchases."""
from datetime import datetime
import json
from time import perf_counter

from catboost import CatBoostClassifier
import numpy as np
import polars as pl
import pyarrow.parquet as pq
from scipy.optimize import minimize
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss

from fraud_signals import CACHE, STATIC, TEST_START, TRAIN_END
from nvidia_port import raw_tokens
from tabformer import DATA, RAW_PARAMS, RESULTS, SEED

FRACTIONS = (.0005, .001, .002, .005, .01)
EPS = 1e-7


def minute(date):
    return int((datetime.fromisoformat(date) - datetime(1970, 1, 1)).total_seconds() // 60)


def tokens(rows):
    path = DATA / "fraud_tokens.npy"
    if not path.exists():
        print("Encoding the twelve shared fields", flush=True)
        temp = path.with_suffix(".part")
        target = np.lib.format.open_memmap(temp, mode="w+", dtype="uint16", shape=(len(rows), 12))
        at = 0
        for part in pq.ParquetFile(STATIC).iter_batches(batch_size=75_000):
            frame = part.to_pandas()
            end = at + len(frame)
            assert np.array_equal(frame.row_id, rows[at:end])
            target[at:end] = raw_tokens(frame)[:, 1:-1]
            at = end
        assert at == len(rows)
        target.flush()
        del target
        temp.replace(path)
    matrix = np.load(path, mmap_mode="r")
    assert matrix.shape == (len(rows), 12)
    return matrix


def logistic(x, y):
    return LogisticRegression(C=1, max_iter=200).fit(x, y)


def as_logit(x):
    return logit(np.clip(x, EPS, 1 - EPS))


def positive(y):
    return int(np.count_nonzero(y))


def metric(y, score):
    order = np.argsort(-score, kind="stable")
    at_budget = {}
    for fraction in FRACTIONS:
        count = int(len(y) * fraction)
        caught = positive(y[order[:count]])
        at_budget[f"{fraction:.4f}"] = {"alerts": count, "caught": caught,
                                      "precision": caught / count, "recall": caught / positive(y)}
    return {"ap": float(average_precision_score(y, score)),
            "brier": float(brier_score_loss(y, score)), "average_p": float(score.mean()),
            "at_budget": at_budget}


def main():
    from xgboost import XGBClassifier

    start = perf_counter()
    saved = pl.read_parquet(CACHE)
    row_ids = saved["row_id"].to_numpy()
    t, y = [saved[name].to_numpy() for name in ("minute", "fraud")]
    # Original training sample has extra fraud cases. All later stages use every natural-prevalence row.
    fit_end, cal_end, blend_end = map(minute, ("2017-12-15", "2018-03-15", "2018-06-01"))
    train = t < TRAIN_END
    early = (t >= TRAIN_END) & (t < fit_end)
    cal = (t >= fit_end) & (t < cal_end)
    blend = (t >= cal_end) & (t < blend_end)
    select = (t >= blend_end) & (t < TEST_START)
    test = t >= TEST_START
    masks = {"train": train, "early_stop": early, "calibration": cal, "blend_fit": blend,
             "selection": select, "test": test}
    assert (sum(m.astype(np.int8) for m in masks.values()) == 1).all()
    assert all(y[mask].any() and (~y[mask]).any() for mask in masks.values())
    remaining = ~train
    remaining_cal, remaining_blend, remaining_select, remaining_test = [m[remaining] for m in (cal, blend, select, test)]
    whole_test_ids = row_ids[test]
    prediction = {
        "merchant": (saved["merchant_rate"].to_numpy()[remaining], True),
        "clock": (saved["clock_rate"].to_numpy()[remaining], True),
        "seasonal": (saved["ratio_1h"].to_numpy()[remaining], False),
    }

    volume = [name for name in saved.columns if name.startswith(("account_", "card_"))]
    volume += ["expected_1h", "excess_1h", "ratio_1h"]
    behavior = ["amount", "amount_ratio", "familiarity"]
    for name, columns in [("burst_model", volume), ("habits_model", behavior)]:
        print("Training", name, flush=True)
        xtr = saved.filter(train).select(columns).to_numpy().astype("float32")
        model = HistGradientBoostingClassifier(max_iter=190, learning_rate=.09, max_leaf_nodes=20,
                                               min_samples_leaf=90, early_stopping=False, random_state=SEED)
        model.fit(xtr, y[train])
        x = saved.filter(remaining).select(columns).to_numpy().astype("float32")
        prediction[name] = (model.predict_proba(x)[:, 1], True)
    del x, xtr

    shared = tokens(row_ids)
    all_features = ["hour", "weekday", *volume, *behavior,
                    "merchant_rate", "merchant_history", "sector_rate", "sector_history",
                    "clock_rate", "clock_history"]

    def combined(mask):
        return np.column_stack([shared[mask].astype("float32"),
                                saved.filter(mask).select(all_features).to_numpy().astype("float32")])

    baseline = dict(RAW_PARAMS)
    baseline["n_estimators"] = 9
    print("Training XGBoost on the twelve shared fields", flush=True)
    model = XGBClassifier(**baseline, n_jobs=4, random_state=SEED)
    model.fit(shared[train], y[train])
    prediction["xgb_fields"] = (model.predict_proba(shared[remaining])[:, 1], True)

    # The only per-model stopping decisions use the first validation subperiod.
    x_fit, x_early = combined(train), combined(early)
    for kind, model in [
        ("xgb_history", XGBClassifier(n_estimators=360, max_depth=6, learning_rate=.08,
                                     subsample=.8, colsample_bytree=.85, tree_method="hist",
                                     n_jobs=4, random_state=SEED, eval_metric="aucpr", early_stopping_rounds=35)),
        ("catboost_history", CatBoostClassifier(iterations=300, depth=6, learning_rate=.10,
                                               eval_metric="PRAUC", random_seed=SEED, thread_count=4,
                                               early_stopping_rounds=35, verbose=False, allow_writing_files=False)),
    ]:
        print("Training", kind, flush=True)
        model.fit(x_fit, y[train], eval_set=[(x_early, y[early])], verbose=False)
        scores = []
        for locs in np.array_split(np.flatnonzero(remaining), 12):
            part = saved[locs].select(all_features).to_numpy().astype("float32")
            matrix = np.column_stack([shared[locs].astype("float32"), part])
            scores.append(model.predict_proba(matrix)[:, 1])
        prediction[kind] = (np.concatenate(scores), True)
    del x_fit, x_early

    # Refit single-score probability scales on transactions with their original fraud frequency.
    calibrated = {}
    calibration_recipe = {}
    for name, (raw, prob) in prediction.items():
        x = (as_logit(raw) if prob else raw).reshape(-1, 1)
        fit = logistic(x[remaining_cal], y[cal])
        calibrated[name] = fit.predict_proba(x)[:, 1].astype("float32")
        calibration_recipe[name] = {"slope": float(fit.coef_[0, 0]), "intercept": float(fit.intercept_[0])}
    names = list(calibrated)
    matrix = np.column_stack([calibrated[name] for name in names])
    specialists = matrix[:, :5]
    calibrated["mean_specialists"] = specialists.mean(axis=1)
    calibrated["mean_all"] = matrix.mean(axis=1)

    x_blend = matrix[remaining_blend].astype("float64")
    y_blend = y[blend]
    n = len(names)
    def objective(weights):
        return log_loss(y_blend, np.clip(x_blend @ weights, EPS, 1 - EPS))
    solution = minimize(objective, np.ones(n) / n, method="SLSQP", bounds=[(0., 1.)] * n,
                        constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
                        options={"ftol": 1e-10, "maxiter": 250})
    assert solution.success, solution.message
    calibrated["weighted_mean"] = matrix @ solution.x

    reference_percentiles = np.column_stack([
        np.searchsorted(np.sort(matrix[remaining_cal, i]), matrix[:, i], side="right") / positive(cal)
        for i in range(n)
    ]).mean(axis=1)
    ranker = logistic(reference_percentiles[remaining_blend, None], y_blend)
    calibrated["percentile_mean"] = ranker.predict_proba(reference_percentiles[:, None])[:, 1]

    logits = as_logit(matrix)
    stack = logistic(logits[remaining_blend], y_blend)
    calibrated["logistic_blend"] = stack.predict_proba(logits)[:, 1]

    chosen = {
        "ap": max(calibrated, key=lambda name: average_precision_score(y[select], calibrated[name][remaining_select])),
        "alerts": max(calibrated, key=lambda name: metric(y[select], calibrated[name][remaining_select])[
            "at_budget"]["0.0010"]["caught"]),
    }
    runs = {}
    for name, p in calibrated.items():
        runs[name] = {"selection": metric(y[select], p[remaining_select]),
                      "test": metric(y[test], p[remaining_test])}
        metrics = runs[name]["test"]
        print(name, round(metrics["ap"], 6), metrics["at_budget"]["0.0010"]["caught"], flush=True)

    # Matched comparison with the previously scored NVIDIA recipes on their exact 2.34M rows.
    with np.load(RESULTS / "supplemental_holdout.npz") as old:
        older_ids, older_y = old["test_id"], old["test_y"]
        where = np.searchsorted(whole_test_ids, older_ids)
        assert np.array_equal(whole_test_ids[where], older_ids)
        assert np.array_equal(y[test][where], older_y)
        same_rows = {name: metric(older_y, p[remaining_test][where]) for name, p in calibrated.items()}
        old_match = {name: {"ap": float(average_precision_score(older_y, old[name])),
                            "at_budget": _ranks(older_y, old[name])}
                     for name in ("raw", "combined", "shared_fields", "shared_fields_combined")}
    info = {
        "splits": {key: {"rows": positive(mask), "fraud": positive(y[mask]),
                         "first_minute": int(t[mask].min()), "last_minute": int(t[mask].max())}
                   for key, mask in masks.items()},
        "chosen_on_validation": chosen, "scores": runs, "prior_nvidia_on_same_rows": old_match,
        "new_on_same_rows_as_nvidia": same_rows,
        "mean_weights": dict(zip(names, solution.x.tolist())),
        "logistic_blend_weights": dict(zip(names, stack.coef_[0].tolist())),
        "calibration": calibration_recipe,
        "library_versions": libraries(), "elapsed_seconds": round(perf_counter() - start, 2),
    }
    (RESULTS / "fraud_ensemble.json").write_text(json.dumps(info, indent=2))
    np.savez_compressed(RESULTS / "fraud_ensemble_predictions.npz", row_id=whole_test_ids, fraud=y[test],
                        **{name: value[remaining_test] for name, value in calibrated.items()})
    np.savez_compressed(RESULTS / "fraud_blend_fit.npz", fraud=y_blend,
                        **{name: calibrated[name][remaining_blend] for name in names})


def _ranks(y, scores):
    order = np.argsort(-scores, kind="stable")
    return {f"{f:.4f}": {"alerts": int(len(y) * f), "caught": positive(y[order[:int(len(y) * f)]])}
            for f in FRACTIONS}


def libraries():
    from importlib.metadata import version

    return {name: version(name) for name in ["numpy", "polars", "pyarrow", "scipy", "scikit-learn",
                                             "xgboost", "catboost", "pandas"]}


if __name__ == "__main__":
    main()
