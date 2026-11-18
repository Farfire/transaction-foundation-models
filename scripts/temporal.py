"""Append cyclical and strictly prior timing features to the IBM features."""
import argparse
from time import perf_counter

from catboost import CatBoostClassifier
import numpy as np
import pandas as pd
import polars as pl

from tabformer import (DATA, RAW_PARAMS, SEED, SPLITS, encode_raw, fit_xgb, frames,
                       raw_features, save_scores)


def history():
    selection = pl.concat([pl.read_parquet(DATA / f"ibm_{name}.parquet", columns=["row_id"])
                           for name in SPLITS])
    source = (
        pl.scan_csv(DATA / "card_transaction.v1.csv", row_index_name="row_id")
        .select("row_id", "User", "Card", "Year", "Month", "Day", "Time")
        .with_columns(
            pl.datetime(
                pl.col("Year"), pl.col("Month"), pl.col("Day"),
                pl.col("Time").str.slice(0, 2).cast(pl.Int8),
                pl.col("Time").str.slice(-2, 2).cast(pl.Int8),
            ).dt.epoch("s").alias("stamp")
        )
        .select("row_id", "User", "Card", "stamp")
        .collect(engine="streaming")
    )
    scores = selection.join(source, on="row_id", how="inner")
    for keys, name in [(["User", "Card"], "card"), (["User"], "user")]:
        gap_name = f"seconds_since_{name}"
        history_times = (
            source.select([*keys, "stamp"]).unique()
            .sort([*keys, "stamp"])
            .with_columns(pl.col("stamp").diff().over(keys).alias(gap_name))
        )
        scores = scores.join(history_times, on=[*keys, "stamp"], how="left", validate="m:1")
        assert scores[gap_name].drop_nulls().min() > 0
    assert len(scores) == len(selection)
    scores.select("row_id", "seconds_since_card", "seconds_since_user").write_parquet(DATA / "ibm_history.parquet")


def features(parts):
    prior = pd.read_parquet(DATA / "ibm_history.parquet").set_index("row_id")
    out = []
    for part in parts:
        order = prior.loc[part.row_id].reset_index(drop=True)
        minutes = (part.Time.str.slice(0, 2).astype(int) * 60 + part.Time.str.slice(-2).astype(int)) / 1440
        dates = pd.to_datetime(part.date)
        week = (dates.dt.dayofweek + minutes) / 7
        year = (dates.dt.dayofyear - 1 + minutes) / (365 + dates.dt.is_leap_year.astype(int))
        clock = [f(2 * np.pi * period) for period in (minutes, week, year) for f in (np.sin, np.cos)]
        cols = np.column_stack([*clock, np.log1p(order.seconds_since_card), np.log1p(order.seconds_since_user)])
        out.append(cols)
    return out


def evaluate():
    parts = frames()
    y = [part.fraud.to_numpy() for part in parts]
    ids = [part.row_id.to_numpy() for part in parts]
    raw = encode_raw([raw_features(part) for part in parts])
    timed = [np.hstack(pair) for pair in zip(raw, features(parts))]
    fit_xgb("raw_time", timed, y, RAW_PARAMS, ids)
    start = perf_counter()
    cat = CatBoostClassifier(iterations=400, depth=8, learning_rate=.05, thread_count=4,
                             random_seed=SEED, eval_metric="AUC", od_type="Iter", od_wait=20,
                             allow_writing_files=False, verbose=False)
    cat.fit(raw[0], y[0], eval_set=(raw[1], y[1]), use_best_model=True)
    save_scores("catboost_raw", cat, raw, y, ids, start, cat.tree_count_)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=["prepare", "evaluate"])
    args = parser.parse_args()
    {"prepare": history, "evaluate": evaluate}[args.operation]()
