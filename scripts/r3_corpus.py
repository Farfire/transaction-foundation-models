"""Pretraining corpus: every IBM event strictly before the train cutoff (2017-05-14), NVIDIA tokens + minute.

data/r3_corpus.npz: tokens (N,12) uint16, minute (N,) int64, user_order / merchant_order (row positions sorted by
group then minute) and the matching group keys, used to sample windows of consecutive events.
"""
import numpy as np
import pandas as pd
import polars as pl

import nvidia_sequence_history as nsh
from nvidia_port import raw_tokens
from tabformer import DATA

CUTOFF = 2017 * 10000 + 5 * 100 + 14


def main():
    src = pl.scan_csv(DATA / "card_transaction.v1.csv", infer_schema_length=0, row_index_name="row_id")
    src = src.filter(pl.col("Year").cast(pl.Int32) * 10000 + pl.col("Month").cast(pl.Int32) * 100 + pl.col("Day").cast(pl.Int32) < CUTOFF)
    df = src.select("row_id", *nsh.FIELDS).collect(engine="streaming")
    minute = df.select(((pl.date(*(pl.col(c).cast(pl.Int32) for c in ("Year", "Month", "Day"))).cast(pl.Int64) * 1440)
                        + pl.col("Time").str.slice(0, 2).cast(pl.Int64) * 60 + pl.col("Time").str.slice(3, 2).cast(pl.Int64)))
    minute = minute.to_series().to_numpy()
    user = df["User"].cast(pl.Int64).to_numpy()
    merchant = pd.factorize(df["Merchant Name"].to_numpy())[0].astype(np.int64)
    tokens = np.empty((len(df), 12), dtype=np.uint16)
    for i, chunk in enumerate(df.iter_slices(n_rows=500_000)):
        tokens[i * 500_000:i * 500_000 + len(chunk)] = raw_tokens(chunk.select(nsh.FIELDS).to_pandas())[:, 1:-1]
    uo = np.lexsort((minute, user))
    mo = np.lexsort((minute, merchant))
    np.savez(DATA / "r3_corpus.npz", tokens=tokens, minute=minute, user_order=uo, user_key=user[uo],
             merchant_order=mo, merchant_key=merchant[mo], row_id=df["row_id"].to_numpy())
    print(len(df), "events; users", len(np.unique(user)), "merchants", merchant.max() + 1, flush=True)


if __name__ == "__main__":
    main()
