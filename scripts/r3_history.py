"""Up to 32 strictly earlier events (earlier minute) per query for card, client and merchant contexts.

Queries: pilot train 35k, pilot val 25k, test 100k and the 2 342 795-row extension (full test = test + extension).
`--big`: the 1M train sample (split btrain) and the 500k validation rows val + valx (split bval) instead.
Outputs results/r3/history/{rows.npz,events.npz} (`--big`: rows_big.npz, events_big.npz): per query the CSV row of each prior event (-1 = none,
oldest first), and for every referenced CSV row its 12 NVIDIA tokens and its minute.
"""
import sys

import numpy as np
import pandas as pd
import polars as pl

import nvidia_sequence_history as nsh
from nvidia_port import raw_tokens
from r3_common import OUT, PILOT_TOKENS
from tabformer import DATA

nsh.HISTORY = 32
DEST = OUT / "history"


def main():
    DEST.mkdir(exist_ok=True)
    source = pl.scan_csv(DATA / "card_transaction.v1.csv", infer_schema_length=0, row_index_name="row_id")
    g = source.select(
        pl.col("User").cast(pl.Int64), pl.col("Card").cast(pl.Int64), pl.col("Merchant Name").cast(pl.Int64),
        ((pl.date(*(pl.col(c).cast(pl.Int32) for c in ("Year", "Month", "Day"))).cast(pl.Int32) * 1440)
         + pl.col("Time").str.slice(0, 2).cast(pl.Int32) * 60 + pl.col("Time").str.slice(3, 2).cast(pl.Int32)).alias("minute"),
    ).collect(engine="streaming")
    minute = g["minute"].to_numpy()
    minute = (minute - minute.min()).astype(np.uint32)
    big = "--big" in sys.argv
    ids = lambda *names: np.concatenate([pl.read_parquet(DATA / f"ibm_{n}.parquet", columns=["row_id"])["row_id"].to_numpy() for n in names]).astype(np.int64)
    if big:
        parts = {"btrain": ids("train"), "bval": ids("val", "valx")}
    else:
        with np.load(PILOT_TOKENS) as d:
            parts = {s: d[f"{s}_id"].astype(np.int64) for s in ("train", "val", "test")}
        parts["extension"] = ids("extension")
    tag = "_big" if big else ""
    queries = np.concatenate(list(parts.values()))
    assert len(np.unique(queries)) == len(queries)
    users = g["User"].to_numpy()
    groups = {"user": users, "card": users * 16 + g["Card"].to_numpy(),
              "merchant": pd.factorize(g["Merchant Name"].to_numpy())[0].astype(np.int64)}
    out = {f"{k}_id": v for k, v in parts.items()}
    hist = {}
    for name, group in groups.items():
        hist[name] = nsh.lookup(group, minute, queries).astype(np.int32)
        print(name, "ready", flush=True)
    needed = np.unique(np.concatenate([queries, *(h[h >= 0] for h in hist.values())]))
    offsets = np.cumsum([0, *(len(v) for v in parts.values())])
    for (split, _), a, b in zip(parts.items(), offsets[:-1], offsets[1:]):
        for name in groups:
            out[f"{split}_{name}"] = hist[name][a:b]
    np.savez(DEST / f"rows{tag}.npz", **out)
    sel = (source.select("row_id", *nsh.FIELDS).join(pl.DataFrame({"row_id": needed.astype(np.uint32)}).lazy(),
                                                     on="row_id", how="semi").sort("row_id").collect(engine="streaming"))
    assert np.array_equal(sel["row_id"].to_numpy(), needed)
    tokens = np.empty((len(needed), 12), dtype=np.uint16)
    for i, chunk in enumerate(sel.iter_slices(n_rows=200_000)):
        tokens[i * 200_000:i * 200_000 + len(chunk)] = raw_tokens(chunk.select(nsh.FIELDS).to_pandas())[:, 1:-1]
    assert tokens.min() >= 5
    np.savez(DEST / f"events{tag}.npz", row=needed.astype(np.int64), tokens=tokens, minute=minute[needed])
    print(len(needed), "events tokenized", {k: len(v) for k, v in parts.items()}, flush=True)


if __name__ == "__main__":
    main()
