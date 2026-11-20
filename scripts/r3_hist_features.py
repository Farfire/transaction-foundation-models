"""Explicit strictly-past activity features for card, client and merchant (earlier minutes only).

For every row of data/fraud_signals.parquet (1M train, full validation period, full test period):
<group>_n1h/_n24h/_n7d/_n30d, <group>_gap (log minutes since previous event), <group>_amt30 (log amount minus
log mean |amount| of the previous 30 days). Output data/r3_history_features.parquet keyed by row_id.
"""
import numpy as np
import polars as pl

from fraud_signals import CACHE, DAY, OFFSET, packed
from tabformer import DATA


def windows(groups, t, amount, chosen, name):
    keys = packed(groups, t)
    order = keys.argsort(kind="stable")
    index = keys[order]
    g, m = groups[chosen], t[chosen]
    end = np.searchsorted(index, packed(g, m))  # strictly earlier minutes
    first = np.searchsorted(index, packed(g, np.zeros_like(m)))
    out = {}
    for label, minutes in (("1h", 60), ("24h", DAY), ("7d", 7 * DAY), ("30d", 30 * DAY)):
        out[f"{name}_n{label}"] = (end - np.searchsorted(index, packed(g, np.maximum(0, m - minutes)))).astype("float32")
    last = index[np.maximum(end - 1, 0)] % OFFSET
    out[f"{name}_gap"] = np.where(end > first, np.log1p(m - last), np.nan).astype("float32")
    cum = np.r_[0.0, np.cumsum(np.abs(amount[order]), dtype=np.float64)]
    start = np.searchsorted(index, packed(g, np.maximum(0, m - 30 * DAY)))
    mean = (cum[end] - cum[start]) / np.maximum(1, end - start)
    out[f"{name}_amt30"] = np.where(end > start, np.log1p(np.abs(amount[chosen])) - np.log1p(mean), np.nan).astype("float32")
    return out


def main():
    raw = pl.scan_csv(DATA / "card_transaction.v1.csv", infer_schema_length=0, row_index_name="row_id")
    src = raw.select(
        (pl.datetime(*(pl.col(k).cast(pl.Int16) for k in ("Year", "Month", "Day")),
                     pl.col("Time").str.slice(0, 2).cast(pl.Int8), pl.col("Time").str.slice(-2, 2).cast(pl.Int8))
         .dt.epoch("s") // 60).cast(pl.Int32).alias("minute"),
        pl.col("User").cast(pl.Int64), pl.col("Card").cast(pl.Int64), pl.col("Merchant Name").cast(pl.Int64),
        pl.col("Amount").str.replace_all(r"[$,]", "").cast(pl.Float32),
    ).collect(engine="streaming")
    t, user, card, merchant, amount = (c.to_numpy() for c in src)
    chosen = pl.read_parquet(CACHE, columns=["row_id"])["row_id"].to_numpy().astype(np.int64)
    feats = {"row_id": chosen.astype("uint32")}
    _, mcode = np.unique(merchant, return_inverse=True)
    for name, g in (("card", user * 16 + card), ("user", user), ("merchant", mcode.astype(np.int64))):
        feats.update(windows(g, t, amount, chosen, name))
        print(name, "done", flush=True)
    pl.DataFrame(feats).write_parquet(DATA / "r3_history_features.parquet")


if __name__ == "__main__":
    main()
