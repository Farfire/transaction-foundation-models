"""Enlarged validation: 400 000 extra rows of the validation period (not in ibm_val), seed 42, + their NVIDIA embeddings."""
import shutil
import sys

import numpy as np
import polars as pl

import nvidia_port
from tabformer import DATA, RESULTS, SEED


def main():
    val = pl.read_parquet(DATA / "ibm_val.parquet")
    lo, hi = val["date"].min(), val["date"].max()
    src = pl.scan_csv(DATA / "card_transaction.v1.csv", infer_schema_length=0, row_index_name="row_id").with_columns(
        pl.date(*(pl.col(c).cast(pl.Int32) for c in ("Year", "Month", "Day"))).alias("date"),
        pl.col("Is Fraud?").is_in(["Yes", "1"]).alias("fraud"))
    period = src.filter((pl.col("date") >= lo) & (pl.col("date") <= hi)).collect(engine="streaming")
    period = period.filter(~pl.col("row_id").is_in(val["row_id"]))
    pick = np.random.default_rng(SEED).choice(len(period), 400_000, replace=False)
    out = period[np.sort(pick)].select(val.columns)
    out.write_parquet(DATA / "ibm_valx.parquet")
    print("valx", len(out), int(out["fraud"].sum()), lo, hi, flush=True)
    if "--data-only" in sys.argv:
        return
    meta = RESULTS / "ibm_embeddings_meta.json"
    keep = meta.read_text()
    nvidia_port.SPLITS = ("valx",)
    nvidia_port.extract(384)
    shutil.move(meta, RESULTS / "r3" / "valx_embeddings_meta.json")
    meta.write_text(keep)


if __name__ == "__main__":
    main()
