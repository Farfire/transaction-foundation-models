"""Audit (c): recompute cat features of 20 fraud + 20 non-fraud val_late rows straight from the CSV, row by row."""
import json
import numpy as np
import polars as pl

import r3_catboost as R
from tabformer import DATA

s = R.splits(R.table())
late = s["val_late"]
rng = np.random.default_rng(42)
pick = pl.concat([late.filter(pl.col("fraud")).sample(20, seed=42), late.filter(~pl.col("fraud")).sample(20, seed=42)])
raw = (pl.scan_csv(DATA / "card_transaction.v1.csv", infer_schema_length=0, row_index_name="row_id")
       .select("row_id", "User", "Card", "Merchant Name", "Merchant City", "Merchant State", "Use Chip", "Errors?", "Year", "Month", "Day", "Time").collect(engine="streaming"))
raw = raw.with_columns(
    (pl.datetime(pl.col("Year").cast(pl.Int16), pl.col("Month").cast(pl.Int16), pl.col("Day").cast(pl.Int16),
                 pl.col("Time").str.slice(0, 2).cast(pl.Int8), pl.col("Time").str.slice(-2, 2).cast(pl.Int8)).dt.epoch("s") // 60).cast(pl.Int64).alias("minute"),
    pl.col("User").cast(pl.Int64), pl.col("Card").cast(pl.Int64))
bad = 0
for r in pick.iter_rows(named=True):
    m, u, c, mer = r["minute"], int(r["user"]), int(r["card"]), None
    cur = raw.filter(pl.col("row_id") == r["row_id"]).row(0, named=True)
    mer = cur["Merchant Name"]
    ue = raw.filter((pl.col("User") == u) & (pl.col("minute") < m)).sort("minute", "row_id")  # earlier minutes, same user
    ce = ue.filter(pl.col("Card") == c)
    # first-visit flag of each earlier user event: no earlier event (by minute,row) of the same merchant for the user
    allu = raw.filter(pl.col("User") == u).sort("minute", "row_id").with_columns(
        (pl.col("Merchant Name").cum_count().over("Merchant Name") == 1).alias("newm"))
    ue = allu.filter(pl.col("minute") < m); ce = ue.filter(pl.col("Card") == c)
    got = {
        "card_past": np.log1p(len(ce)),
        "user_past": np.log1p(len(ue)),
        "card_newm_all": np.log1p(ce["newm"].sum()),
        "card_online_all": np.log1p((ce["Use Chip"] == "Online Transaction").sum()),
        "user_error_all": np.log1p(ue["Errors?"].is_not_null().sum()),
        "card_newm_7d": float(ce.filter(pl.col("minute") >= max(0, m - 7 * 1440))["newm"].sum()),
        "card_prev_state": (float((ce.tail(1)["Merchant State"].fill_null("none")[0] != (cur["Merchant State"] or "none"))) if len(ce) else np.nan),
    }
    ms = raw.filter((pl.col("Merchant Name") == mer) & (pl.col("minute") < m))
    got["merch_past"] = np.log1p(len(ms))
    for k, v in got.items():
        ref = r[k]
        ok = (np.isnan(v) and (ref is None or np.isnan(ref))) or abs(v - ref) < 1e-4
        if not ok:
            bad += 1; print("MISMATCH", r["row_id"], k, v, ref)
print("checked", len(pick), "rows x 8 features; mismatches:", bad)
json.dump({"rows": len(pick), "features": 8, "mismatches": bad}, open(R.RES / "audit_bruteforce.json", "w"))
assert bad == 0
