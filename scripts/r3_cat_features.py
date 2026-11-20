"""Behaviour features for the home-made CatBoost (strictly earlier minutes only, no fraud labels).

For every row of data/fraud_signals.parquet (1M train, full validation period, full test period), per group
card (user*16+card), user and merchant: windowed counts over the previous 1h/24h/7d of events that were
a first visit of that user to that merchant (newm), to that city (newc), online, or carried an error;
attributes of the previous event of the card; merchant age and distinct customers so far.
Output data/r3_cat_features.parquet keyed by row_id.
"""
import numpy as np
import polars as pl

from fraud_signals import CACHE, DAY, packed
from tabformer import DATA

WINDOWS = (("1h", 60), ("24h", DAY), ("7d", 7 * DAY))


def first_visit(pair, t):
    """1 for the first event of each pair key in time order."""
    order = packed(pair, t).argsort(kind="stable")
    f = np.ones(len(pair), dtype=np.float32)
    f[order[1:]] = (pair[order[1:]] != pair[order[:-1]])
    return f


def group_features(g, t, flags, chosen, name, prev=None):
    order = packed(g, t).argsort(kind="stable")
    index = packed(g, t)[order]
    gc, m = g[chosen], t[chosen]
    end = np.searchsorted(index, packed(gc, m))  # strictly earlier minutes
    first = np.searchsorted(index, packed(gc, np.zeros_like(m)))
    out = {f"{name}_past": np.log1p(end - first).astype("float32")}
    starts = {w: np.searchsorted(index, packed(gc, np.maximum(0, m - mins))) for w, mins in WINDOWS}
    for flag, values in flags.items():
        cum = np.r_[0.0, np.cumsum(values[order], dtype=np.float64)]
        out[f"{name}_{flag}_all"] = np.log1p(cum[end] - cum[first]).astype("float32")
        for w, start in starts.items():
            out[f"{name}_{flag}_{w}"] = (cum[end] - cum[start]).astype("float32")
    if prev:
        has = end > first
        last = order[np.maximum(end - 1, 0)]
        for key, (values, current) in prev.items():
            out[f"{name}_prev_{key}"] = np.where(has, values[last] != current, np.nan).astype("float32")
    return out, end - starts["24h"]


def main():
    raw = pl.scan_csv(DATA / "card_transaction.v1.csv", infer_schema_length=0, row_index_name="row_id")
    src = raw.select(
        (pl.datetime(*(pl.col(k).cast(pl.Int16) for k in ("Year", "Month", "Day")),
                     pl.col("Time").str.slice(0, 2).cast(pl.Int8), pl.col("Time").str.slice(-2, 2).cast(pl.Int8))
         .dt.epoch("s") // 60).cast(pl.Int32).alias("minute"),
        pl.col("User").cast(pl.Int64), pl.col("Card").cast(pl.Int64), pl.col("Merchant Name").cast(pl.Int64),
        pl.col("Merchant City").cast(pl.Categorical).to_physical().cast(pl.Int64).alias("city"),
        pl.col("Merchant State").fill_null("none").cast(pl.Categorical).to_physical().cast(pl.Int64).alias("state"),
        pl.col("MCC").cast(pl.Int64),
        (pl.col("Use Chip") == "Online Transaction").cast(pl.Float32).alias("online"),
        pl.col("Errors?").is_not_null().cast(pl.Float32).alias("error"),
    ).collect(engine="streaming")
    t, user, card, merchant, city, state, mcc, online, error = (c.to_numpy() for c in src)
    chosen = pl.read_parquet(CACHE, columns=["row_id"])["row_id"].to_numpy().astype(np.int64)
    _, mcode = np.unique(merchant, return_inverse=True)
    mcode = mcode.astype(np.int64)
    newm = first_visit(user * (mcode.max() + 1) + mcode, t)
    newc = first_visit(user * (city.max() + 1) + city, t)
    flags = {"newm": newm, "newc": newc, "online": online, "error": error}
    feats = {"row_id": chosen.astype("uint32"), "cur_newm": newm[chosen], "cur_newc": newc[chosen]}
    prev = {"state": (state, state[chosen]), "mcc": (mcc, mcc[chosen]), "merchant": (mcode, mcode[chosen]),
            "online": (online, online[chosen])}
    card_out, card_n24h = group_features(user * 16 + card, t, flags, chosen, "card", prev)
    feats |= card_out
    feats |= group_features(user, t, flags, chosen, "user")[0]
    feats |= group_features(mcode, t, {"newm": newm, "error": error, "online": online}, chosen, "merch")[0]
    # self-check against the existing strictly-past counts of r3_history_features
    ref = pl.read_parquet(DATA / "r3_history_features.parquet", columns=["row_id", "card_n24h"])
    assert (ref["row_id"].to_numpy() == feats["row_id"]).all() and np.array_equal(ref["card_n24h"].to_numpy(), card_n24h.astype("float32"))
    pl.DataFrame(feats).write_parquet(DATA / "r3_cat_features.parquet")
    print("written", len(feats), "columns", flush=True)


if __name__ == "__main__":
    main()
