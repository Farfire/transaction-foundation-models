"""Hourly activity forecasts and a fraud-score check on 128 IBM accounts."""
import json
from time import perf_counter

import numpy as np
import polars as pl
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, mean_absolute_error
from timestral import TimestralForecaster

from fraud_signals import DAY, TEST_START, TRAIN_END, packed
from tabformer import DATA, RESULTS, SEED

REVISION = "bdd20cfc15a3fea0e4cb5ccef37f8d3ca7aa335f"
WEEK = 168
CONTEXT = 8 * WEEK


def main():
    start = perf_counter()
    torch.set_num_threads(3)
    rows = (pl.scan_csv(DATA / "card_transaction.v1.csv", infer_schema_length=0, row_index_name="row_id")
            .with_columns(
                (pl.datetime(*(pl.col(k).cast(pl.Int16) for k in ("Year", "Month", "Day")),
                             pl.col("Time").str.slice(0, 2).cast(pl.Int8),
                             pl.col("Time").str.slice(-2, 2).cast(pl.Int8)).dt.epoch("s") // 60)
                .cast(pl.Int32).alias("time"),
                pl.col("Is Fraud?").is_in(["Yes", "1"]).alias("fraud"),
                pl.col("User").cast(pl.Int16).alias("account"),
            ).select("row_id", "time", "fraud", "account"))
    active = (rows.filter(pl.col("time").is_between(TRAIN_END - 365 * DAY, TRAIN_END, closed="left"))
              .group_by("account").len().sort(["len", "account"], descending=[True, False]).head(1000)
              .collect(engine="streaming")["account"].to_numpy())
    accounts = np.sort(np.random.default_rng(SEED).choice(active, 128, replace=False))
    first_hour = TRAIN_END // 60 - 130 * WEEK - CONTEXT
    data = (rows.filter(pl.col("account").is_in(accounts) & (pl.col("time") >= first_hour * 60))
            .collect(engine="streaming"))
    t, y, users, ids = [data[k].to_numpy() for k in ("time", "fraud", "account", "row_id")]
    indices = np.searchsorted(accounts, users)
    hours = t // 60 - first_hour
    series = np.zeros((len(accounts), int(hours.max()) + 1), dtype=np.float32)
    np.add.at(series, (indices, hours), 1)
    forecaster = TimestralForecaster.from_pretrained("mistralai/Timestral-5M", revision=REVISION)
    seasonal = np.full(series.shape, np.nan, dtype=np.float32)
    timestral = seasonal.copy()
    for i, origin in enumerate(range(CONTEXT, series.shape[1], WEEK)):
        last = min(origin + WEEK, series.shape[1])
        vec = np.arange(origin, last)
        seasonal[:, origin:last] = sum(series[:, vec - n * WEEK] for n in range(1, 5)) / 4
        history = series[:, origin - CONTEXT:origin]
        forecast = forecaster.forecast(history, prediction_length=len(vec))
        timestral[:, origin:last] = forecast.median.detach().cpu().numpy()[:, 0, :].clip(min=0)
        if i % 20 == 0:
            print(f"Forecast block {i}", flush=True)

    # Keep the date of the last event out of hourly error, as its last hours may be truncated.
    complete_test_hours = np.arange(series.shape[1]) >= TEST_START // 60 - first_hour
    complete_test_hours[-24:] = False
    real = series[:, complete_test_hours]
    live = real > 0
    past = np.sort(packed(indices, t))
    end = np.searchsorted(past, packed(indices, t))
    hour_start = np.searchsorted(past, packed(indices, t // 60 * 60))
    observed = end - hour_start + 1  # purchases before this minute plus the current purchase
    fraction = (1 + t % 60) / 60
    val = (t >= TRAIN_END) & (t < TEST_START)
    test = t >= TEST_START
    assert y[test].any()
    results = {"accounts": len(accounts), "test_rows": int(test.sum()), "test_fraud": int(y[test].sum()),
               "hour_samples": int(real.size), "active_hour_samples": int(live.sum()),
               "model_revision": REVISION, "torch": torch.__version__, "forecaster_code": "1.0.0", "scores": {}}
    scores, features = {}, {}
    for name, forecast in [("weekly_mean", seasonal), ("timestral_5m", timestral)]:
        estimated = forecast[indices, hours]
        surprise = np.log1p(observed) - np.log1p(estimated * fraction)
        features[name] = surprise.astype("float32")
        fit = LogisticRegression().fit(surprise[val, None], y[val])
        p = fit.predict_proba(surprise[test, None])[:, 1]
        scores[name] = p
        expected = forecast[:, complete_test_hours]
        top = np.argsort(-p, kind="stable")[:max(1, int(len(p) * .001))]
        results["scores"][name] = {
            "mean_abs_error": float(mean_absolute_error(real.ravel(), expected.ravel())),
            "mean_abs_error_on_active_hours": float(mean_absolute_error(real[live], expected[live])),
            "ap": float(average_precision_score(y[test], p)),
            "alerts": len(top), "frauds_found": int(y[test][top].sum()), "score_slope": float(fit.coef_[0, 0]),
        }
    results["elapsed_seconds"] = round(perf_counter() - start, 2)
    (RESULTS / "fraud_timestral.json").write_text(json.dumps(results, indent=2))
    np.savez_compressed(RESULTS / "fraud_timestral_predictions.npz", row_id=ids[test], fraud=y[test], **scores)
    usable = np.isfinite(features["weekly_mean"]) & np.isfinite(features["timestral_5m"])
    np.savez_compressed(DATA / "fraud_forecast_features.npz", row_id=ids[usable],
                        **{name: values[usable] for name, values in features.items()})
    print(results, flush=True)


if __name__ == "__main__":
    main()
