"""Leakage audit for the r3 CatBoost (single-feature AP, label shuffle, brute-force recompute, burst check)."""
import json
import sys

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score

import r3_catboost as R
from tabformer import DATA

out = {}
s = R.splits(R.table())
late, early = s["val_late"], s["val_early"]
y = late["fraud"].to_numpy().astype(int)
print("base rate val_late", y.mean(), flush=True)
cols = [c for c in late.columns if c not in ("row_id", "minute", "fraud") and late.schema[c] not in (pl.String,)]
single = {}
for c in cols:
    x = late[c].to_numpy().astype(float)
    x = np.nan_to_num(x, nan=-1e9)
    single[c] = round(max(average_precision_score(y, x), average_precision_score(y, -x)), 4)
out["single_ap"] = dict(sorted(single.items(), key=lambda kv: -kv[1]))
print("single top", list(out["single_ap"].items())[:12], flush=True)

# (d) bursts: card key = user*16+card
def key(f):
    return (f["user"].cast(pl.Int64) * 16 + f["card"].cast(pl.Int64))
lf = late.with_columns(key(late).alias("k")); ef = early.with_columns(key(early).alias("k"))
tr = s["old"].with_columns(key(s["old"]).alias("k"))
ef_cards = set(ef.filter(pl.col("fraud"))["k"].to_list())
lfr = lf.filter(pl.col("fraud"))
out["val_late_frauds"] = len(lfr)
out["share_fraud_on_card_with_fraud_in_val_early"] = float(lfr["k"].is_in(list(ef_cards)).mean())
out["share_late_fraud_rows_on_cards_with_earlier_fraud_in_val_early_last30d"] = float(
    lfr.join(ef.filter(pl.col("fraud") & (pl.col("minute") >= R.CUT - 30 * 1440)).select("k").unique(), on="k", how="semi").height / len(lfr))
# previous 24h fraud on same card (uses labels, audit only): over val_early+val_late sorted
allv = pl.concat([ef.select("k", "minute", "fraud"), lf.select("k", "minute", "fraud")]).sort("k", "minute")
fm = allv.filter(pl.col("fraud"))
j = lfr.select("k", "minute").join(fm.select("k", pl.col("minute").alias("fm")), on="k", how="left")
j = j.filter(pl.col("fm") < pl.col("minute")).group_by("k", "minute").agg((pl.col("minute") - pl.col("fm")).min().alias("gap"))
gap = lfr.select("k", "minute").join(j, on=["k", "minute"], how="left")["gap"]
out["share_late_frauds_with_card_fraud_in_prev_24h"] = float((gap <= 1440).sum() / len(lfr))
out["share_late_frauds_with_card_fraud_in_prev_60min"] = float((gap <= 60).sum() / len(lfr))
# fraud episodes (gap>7d between frauds on same card) in late
epi = fm.with_columns((pl.col("minute") - pl.col("minute").shift(1).over("k")).alias("d")).filter(
    (pl.col("minute") >= R.CUT) & (pl.col("d").is_null() | (pl.col("d") > 7 * 1440)))
out["val_late_fraud_episodes"] = len(epi)
print({k: v for k, v in out.items() if k != "single_ap"}, flush=True)
json.dump(out, open(R.RES / "audit_stats.json", "w"), indent=2)
