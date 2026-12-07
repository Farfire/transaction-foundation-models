"""Numeric per-transaction variates for the Timestral experiments (complements data/colab/ibm_events.npz, same row order).

Output data/colab/ibm_numeric.npz: amount (float32, signed dollars), online, error, newm (first visit of this user to
this merchant), newc (first visit to this city) as uint8. Flags use only the event itself and strictly earlier events.
"""
import numpy as np
import polars as pl

from r3_cat_features import first_visit
from tabformer import DATA


def main():
    src = pl.scan_csv(DATA / "card_transaction.v1.csv", infer_schema_length=0).select(
        (pl.datetime(*(pl.col(k).cast(pl.Int16) for k in ("Year", "Month", "Day")),
                     pl.col("Time").str.slice(0, 2).cast(pl.Int8), pl.col("Time").str.slice(-2, 2).cast(pl.Int8))
         .dt.epoch("s") // 60).cast(pl.Int32).alias("minute"),
        pl.col("User").cast(pl.Int64), pl.col("Merchant Name").cast(pl.Int64),
        pl.col("Merchant City").cast(pl.Categorical).to_physical().cast(pl.Int64).alias("city"),
        pl.col("Amount").str.replace_all(r"[$,]", "").cast(pl.Float32).alias("amount"),
        (pl.col("Use Chip") == "Online Transaction").cast(pl.UInt8).alias("online"),
        pl.col("Errors?").is_not_null().cast(pl.UInt8).alias("error"),
    ).collect(engine="streaming")
    t, user, merchant, city = (src[c].to_numpy() for c in ("minute", "User", "Merchant Name", "city"))
    _, mcode = np.unique(merchant, return_inverse=True)
    out = {"amount": src["amount"].to_numpy(), "online": src["online"].to_numpy(), "error": src["error"].to_numpy(),
           "newm": first_visit(user * (mcode.max() + 1) + mcode, t).astype(np.uint8),
           "newc": first_visit(user * (city.max() + 1) + city, t).astype(np.uint8)}
    ref = np.load(DATA / "colab/ibm_events.npz")
    assert len(ref["minute"]) == len(t) and np.array_equal(ref["minute"], t)
    np.savez_compressed(DATA / "colab/ibm_numeric.npz", **out)
    print({k: (v.dtype, float(v.mean())) for k, v in out.items()})


if __name__ == "__main__":
    main()
