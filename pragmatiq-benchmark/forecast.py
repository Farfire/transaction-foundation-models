"""Predict card-payment volume using only earlier blocks in each synthetic world."""
import argparse

import numpy as np
import polars as pl
import torch
from timestral import TimestralForecaster

from benchmark import ROOT, SPLITS
from prepare import DAY
from fraud_timestral import REVISION


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", nargs="?", choices=(*SPLITS, "test_2m"))
    args = parser.parse_args()
    torch.set_num_threads(5)
    model = TimestralForecaster.from_pretrained("mistralai/Timestral-5M", revision=REVISION,
                                               local_files_only=True)
    for split in ((args.split,) if args.split else SPLITS):
        df = pl.read_parquet(ROOT / "data" / f"{split}.parquet", columns=["user_id", "ts"])
        users = df["user_id"].str.slice(2).cast(pl.Int32).to_numpy()
        ts = df["ts"].cast(pl.Int64).to_numpy()
        values = {}
        for scale, width, horizon in (("4h", DAY//6, 84), ("24h", DAY, 28)):
            bins = (ts // width - (ts // width).min()).astype("int32")
            context = 56 * DAY // width
            series = np.zeros((users.max()+1, bins.max()+1), dtype=np.float32)
            np.add.at(series, (users, bins), 1)
            expected = np.full(len(df), np.nan, dtype="float32")
            for origin in range(1, series.shape[1], horizon):
                stop = min(origin + horizon, series.shape[1])
                loc = np.flatnonzero((bins >= origin) & (bins < stop))
                if not len(loc):
                    continue
                active, inv = np.unique(users[loc], return_inverse=True)
                # Late signups have a valid history of zero card payments before signup.
                batches = [model.forecast(series[batch, max(0, origin-context):origin],
                                          prediction_length=stop-origin).median.detach().cpu().numpy()[:, 0, :]
                           for batch in np.array_split(active, (len(active)+255)//256)]
                expected[loc] = np.maximum(0, np.concatenate(batches)[inv, bins[loc]-origin])
            keys = users.astype("int64") * (1 << 47)
            relative = ts - (ts.min() // width) * width
            ordered = keys + relative
            current = np.searchsorted(ordered, ordered)
            beginning = np.searchsorted(ordered, keys + relative // width * width)
            observed = current - beginning + 1
            fraction = (ts % width + 60_000_000).clip(max=width) / width
            values[scale] = np.column_stack((expected,
                np.log1p(observed) - np.log1p(expected*fraction))).astype("float32")
            assert np.isfinite(expected[bins > 0]).all()
            print(split, scale, int(np.isfinite(expected).sum()), flush=True)
        np.savez_compressed(ROOT / "data" / f"{split}_forecasts.npz", users=users, ts=ts, **values)
