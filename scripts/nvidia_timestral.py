"""Past-only Timestral volume features for the exact NVIDIA notebook rows."""
import numpy as np
import pandas as pd
import polars as pl
import torch
from timestral import TimestralForecaster

from fraud_signals import DAY, counts_since, packed
from fraud_timestral import REVISION
from tabformer import DATA, SPLITS


def main():
    torch.set_num_threads(5)
    raw = pl.scan_csv(DATA / "card_transaction.v1.csv", row_index_name="row_id", infer_schema_length=0)
    rows = raw.select(
        pl.col("User").cast(pl.Int16).alias("user"),
        ((pl.datetime(*(pl.col(k).cast(pl.Int16) for k in ("Year", "Month", "Day")),
                      pl.col("Time").str.slice(0, 2).cast(pl.Int8),
                      pl.col("Time").str.slice(-2, 2).cast(pl.Int8)).dt.epoch("s")) // 60).cast(pl.Int32).alias("minute"),
    ).collect(engine="streaming")
    ids = np.concatenate([pd.read_parquet(DATA / f"ibm_{split}.parquet", columns=["row_id"]).row_id
                          for split in SPLITS])
    users, minutes = [rows[column].to_numpy() for column in ("user", "minute")]
    query_user, query_minute = users[ids], minutes[ids]
    index = np.sort(packed(users, minutes))
    end = np.searchsorted(index, packed(query_user, query_minute))
    model = TimestralForecaster.from_pretrained("mistralai/Timestral-5M", revision=REVISION, local_files_only=True)
    features = {}
    start = int(pd.Timestamp("2012-01-02").timestamp()) // 60
    for width, days in ((DAY, 28), (240, 14)):
        horizon, context = days * DAY // width, 56 * DAY // width
        first = start // width - context
        bins = minutes // width - first
        keep = bins >= 0
        series = np.zeros((int(users.max()) + 1, int(bins.max()) + 1), dtype=np.float32)
        np.add.at(series, (users[keep], bins[keep]), 1)
        positions = query_minute // width - first
        eligible = positions >= context
        estimated = np.full(len(ids), np.nan, dtype="float32")
        for origin in range(context, series.shape[1], horizon):
            stop = min(origin + horizon, series.shape[1])
            loc = np.flatnonzero((positions >= origin) & (positions < stop))
            if not len(loc):
                continue
            active, inverse = np.unique(query_user[loc], return_inverse=True)
            blocks = [model.forecast(series[batch, origin-context:origin], prediction_length=stop-origin)
                      .median.detach().cpu().numpy()[:, 0, :] for batch in np.array_split(active, (len(active)+255)//256)]
            estimated[loc] = np.maximum(0, np.concatenate(blocks)[inverse, positions[loc]-origin])
        assert np.array_equal(np.isfinite(estimated), eligible)
        assert np.isfinite(estimated[1_000_000:]).all()
        observed = counts_since(index, query_user, end, query_minute // width * width) + 1
        fraction = (1 + query_minute % width) / width
        scale = f"{width//60}h"
        features[f"timestral_expected_{scale}"] = estimated
        features[f"timestral_surprise_{scale}"] = (np.log1p(observed) - np.log1p(fraction*estimated)).astype("float32")
        print(scale, int(eligible.sum()), flush=True)
    np.savez_compressed(DATA / "nvidia_timestral_features.npz", row_id=ids, **features)


if __name__ == "__main__":
    main()
