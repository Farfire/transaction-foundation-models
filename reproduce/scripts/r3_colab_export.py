"""Compact copy of IBM TabFormer for Colab: every CSV row as 12 NVIDIA tokens + keys, plus the cohort ids.

Output data/colab/ibm_events.npz (compressed): tokens (N,12) uint16, minute int32 (minutes since 1970), user int32,
card int8, merchant int32 (factorized Merchant Name), fraud bool; btrain_id, bval_id, test_id, ext_id (CSV row
ids in the order of ibm_train / ibm_val+ibm_valx / ibm_test / ibm_extension); train_end, test_start (minutes).
"""
import numpy as np
import pandas as pd
import polars as pl

import nvidia_sequence_history as nsh
from fraud_signals import TEST_START, TRAIN_END
from nvidia_port import raw_tokens
from tabformer import DATA
from r3_common import digest

OUT = DATA / "colab"


def main():
    OUT.mkdir(exist_ok=True)
    src = pl.scan_csv(DATA / "card_transaction.v1.csv", infer_schema_length=0)
    df = src.select(*nsh.FIELDS, "Is Fraud?").collect(engine="streaming")
    tokens = np.empty((len(df), 12), dtype=np.uint16)
    for i, chunk in enumerate(df.select(nsh.FIELDS).iter_slices(n_rows=500_000)):
        tokens[i * 500_000:i * 500_000 + len(chunk)] = raw_tokens(chunk.to_pandas())[:, 1:-1]
        print("tokenized", i * 500_000 + len(chunk), flush=True)
    keys = df.select(
        (pl.datetime(*(pl.col(k).cast(pl.Int16) for k in ("Year", "Month", "Day")),
                     pl.col("Time").str.slice(0, 2).cast(pl.Int8), pl.col("Time").str.slice(-2, 2).cast(pl.Int8))
         .dt.epoch("s") // 60).cast(pl.Int32).alias("minute"),
        pl.col("User").cast(pl.Int32), pl.col("Card").cast(pl.Int8),
        pl.col("Is Fraud?").is_in(["Yes", "1"]).alias("fraud"))
    ids = lambda *names: np.concatenate([pl.read_parquet(DATA / f"ibm_{n}.parquet", columns=["row_id"])["row_id"].to_numpy() for n in names]).astype(np.uint32)
    out = {"tokens": tokens, "minute": keys["minute"].to_numpy(), "user": keys["User"].to_numpy(), "card": keys["Card"].to_numpy(),
           "merchant": pd.factorize(df["Merchant Name"].to_numpy())[0].astype(np.int32), "fraud": keys["fraud"].to_numpy(),
           "btrain_id": ids("train"), "bval_id": ids("val", "valx"), "test_id": ids("test"), "ext_id": ids("extension"),
           "train_end": np.int32(TRAIN_END), "test_start": np.int32(TEST_START)}
    # self-check: same tokens as the history files used for the Mac results
    history = DATA.parent / "results/r3/history/events_big.npz"
    if history.exists():
        with np.load(history) as ev:
            assert np.array_equal(out["tokens"][ev["row"]], ev["tokens"])
    assert len(df) == 24_386_900
    assert digest(out["test_id"]) == "6f4c13c9765df4b3"
    assert digest(np.r_[out["test_id"], out["ext_id"]]) == "aaa9fb34a6a63301"
    assert out["fraud"][out["test_id"]].sum() + out["fraud"][out["ext_id"]].sum() == 2724
    np.savez_compressed(OUT / "ibm_events.npz", **out)
    print("saved", {k: v.shape for k, v in out.items()}, flush=True)


if __name__ == "__main__":
    main()
