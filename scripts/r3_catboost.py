"""Home-made CatBoost on IBM TabFormer, chronological and label-free features.

Selection: fit on the 1M train sample + validation-period rows before 2018-03-01, early stopping and variant choice
on all validation-period rows from 2018-03-01 to the test cutoff (2018-10-12). Final: refit the chosen variant on
train + the whole validation period with the selected tree count, then score the untouched test rows once
(100k = ibm_test, 2.44M = ibm_test + ibm_extension, same order and id digests as r3_trees.py).
"""
import argparse
import json
from datetime import datetime
from time import perf_counter

import numpy as np
import polars as pl
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import average_precision_score

from fraud_signals import CACHE, TEST_START, TRAIN_END
from r3_common import OUT, digest, evaluate
from tabformer import DATA, SEED

RES = OUT / "catboost"
TABLE = DATA / "r3_cat_table.parquet"
CUT = int((datetime(2018, 3, 1) - datetime(1970, 1, 1)).total_seconds() // 60)
CATS = ["mcc", "chip", "state", "zip3", "merchant_bucket", "errors", "card"]
BASE = ["amount", "hour", "weekday", "familiarity"]


def table():
    if TABLE.exists():
        return pl.read_parquet(TABLE)
    sig = pl.read_parquet(CACHE, columns=["row_id", "minute", "fraud", "familiarity"])
    raw = (pl.scan_csv(DATA / "card_transaction.v1.csv", infer_schema_length=0, row_index_name="row_id")
           .join(sig.lazy().select("row_id"), on="row_id", how="semi")
           .select("row_id",
                   pl.col("Amount").str.replace_all(r"[$,]", "").cast(pl.Float32).alias("amount"),
                   pl.col("Time").str.slice(0, 2).cast(pl.Int8).alias("hour"),
                   pl.date(pl.col("Year").cast(pl.Int32), pl.col("Month").cast(pl.Int8), pl.col("Day").cast(pl.Int8)).dt.weekday().alias("weekday"),
                   pl.col("MCC").alias("mcc"), pl.col("Use Chip").alias("chip"),
                   pl.col("Merchant State").fill_null("none").alias("state"),
                   pl.col("Zip").fill_null("none").str.slice(0, 3).alias("zip3"),
                   # shortcut: modulo bucket, not NVIDIA's exact hash; same coarse role (2000 merchant groups)
                   (pl.col("Merchant Name").cast(pl.Int64).abs() % 2000).cast(pl.Utf8).alias("merchant_bucket"),
                   pl.col("Errors?").fill_null("none").alias("errors"), pl.col("Card").alias("card"),
                   pl.col("User").alias("user"), pl.col("Merchant Name").alias("merchant"))
           .collect(engine="streaming"))
    df = (sig.join(raw, on="row_id", how="inner")
          .join(pl.read_parquet(DATA / "r3_history_features.parquet"), on="row_id", how="left")
          .join(pl.read_parquet(DATA / "r3_cat_features.parquet"), on="row_id", how="left"))
    assert len(df) == len(sig)
    df.write_parquet(TABLE)
    return df


def splits(df):
    train_ids = pl.read_parquet(DATA / "ibm_train.parquet", columns=["row_id"])["row_id"]
    test_ids = pl.concat([pl.read_parquet(DATA / f"ibm_{s}.parquet", columns=["row_id"]) for s in ("test", "extension")])
    old = df.filter(pl.col("row_id").is_in(train_ids))
    val = df.filter((pl.col("minute") >= TRAIN_END) & (pl.col("minute") < TEST_START))
    test = test_ids.join(df, on="row_id", how="left", maintain_order="left")
    assert len(old) == 1_000_000 and test["fraud"].null_count() == 0 and len(test) == 2_442_795
    return {"old": old, "val_early": val.filter(pl.col("minute") < CUT), "val_late": val.filter(pl.col("minute") >= CUT),
            "val_all": val, "test": test}


def pool(f, cols):
    x = f.select(cols).to_pandas()
    for c in [c for c in cols if c in CATS + ["user", "merchant"]]:
        x[c] = x[c].astype(str)
    return Pool(x, f["fraud"].to_numpy().astype(int), cat_features=[c for c in cols if c in CATS + ["user", "merchant"]])


def model(params, iterations):
    return CatBoostClassifier(iterations=iterations, eval_metric="PRAUC", random_seed=SEED, thread_count=10, verbose=200,
                              allow_writing_files=False, **params)


def columns(df, variant):
    hist = [c for c in df.columns if c.split("_")[0] in ("card", "user", "merchant", "merch", "cur") and c not in CATS + ["user", "merchant"]]
    old_hist = [c for c in pl.read_parquet(DATA / "r3_history_features.parquet").columns if c != "row_id"]
    return {"fields": CATS + BASE,
            "fields_oldhist": CATS + BASE + old_hist,
            "fields_allhist": CATS + BASE + hist,
            "allhist_no_bucket": [c for c in CATS if c != "merchant_bucket"] + BASE + hist,
            "allhist_raw_ids": CATS + BASE + hist + ["user", "merchant"]}[variant]


def select(s, variant, train_on, params, budget):
    path = RES / f"select_{variant}_{train_on}_{params['depth']}.json"
    if path.exists():
        return json.loads(path.read_text())
    cols = columns(s["test"], variant)
    fit = pl.concat([s["old"], s["val_early"]]) if train_on == "old_recent" else s["val_early"]
    t = perf_counter()
    m = model(params, budget)
    m.fit(pool(fit, cols), eval_set=pool(s["val_late"], cols), early_stopping_rounds=300, use_best_model=True)
    score = m.predict_proba(pool(s["val_late"], cols))[:, 1]
    imp = dict(sorted(zip(cols, m.get_feature_importance().round(2).tolist()), key=lambda kv: -kv[1])[:20])
    report = {"variant": variant, "train_on": train_on, "params": params, "best_iteration": int(m.get_best_iteration()),
              "fit_rows": len(fit), "fit_frauds": int(fit["fraud"].sum()), "val_late": evaluate(s["val_late"]["fraud"].to_numpy(), score),
              "importance_top20": imp, "seconds": round(perf_counter() - t, 1)}
    path.write_text(json.dumps(report, indent=2, default=float))
    print("SELECT", variant, train_on, params, report["best_iteration"], report["val_late"]["ap"], flush=True)
    return report


def final(s, chosen, tag):
    path = RES / f"final_{tag}.json"
    cols = columns(s["test"], chosen["variant"])
    fit = pl.concat([s["old"], s["val_all"]]) if chosen["train_on"] == "old_recent" else s["val_all"]
    iterations = int((chosen["best_iteration"] + 1) * len(fit) / chosen["fit_rows"]) if chosen["best_iteration"] > 0 else 1
    t = perf_counter()
    m = model(chosen["params"], max(iterations, 50))
    m.fit(pool(fit, cols))
    test = s["test"]
    score = m.predict_proba(pool(test, cols))[:, 1]
    y, ids = test["fraud"].to_numpy().astype(int), test["row_id"].to_numpy()
    report = {"chosen": chosen, "iterations": iterations, "columns": cols, "fit_rows": len(fit), "fit_frauds": int(fit["fraud"].sum()),
              "cohorts": {"test100k": {"rows": 100_000, "frauds": int(y[:100_000].sum()), "id_sha": digest(ids[:100_000])},
                          "test_full": {"rows": len(y), "frauds": int(y.sum()), "id_sha": digest(ids)}},
              "test": evaluate(y[:100_000], score[:100_000]), "test_full": evaluate(y, score), "seed": SEED,
              "seconds": round(perf_counter() - t, 1)}
    path.write_text(json.dumps(report, indent=2, default=float))
    np.savez_compressed(path.with_suffix(".npz"), test_id=ids, test_y=y, test_score=score)
    print("FINAL", tag, report["test"]["ap"], report["test_full"]["ap"], report["test"]["fraud_caught"], report["test_full"]["fraud_caught"], flush=True)
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("prepare", "trial", "select", "final"))
    p.add_argument("--variants", default="fields,fields_oldhist,fields_allhist,allhist_no_bucket,allhist_raw_ids")
    p.add_argument("--train-on", default="old_recent,recent")
    p.add_argument("--depths", default="6,8")
    p.add_argument("--budget", type=int, default=3000)
    a = p.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    s = splits(table())
    print({k: (len(v), int(v["fraud"].sum())) for k, v in s.items()}, flush=True)
    if a.stage == "trial":
        select(s, "fields_allhist", "recent", {"depth": 6, "learning_rate": .1}, 100)
    if a.stage == "select":
        for variant in a.variants.split(","):
            for train_on in a.train_on.split(","):
                for d in map(int, a.depths.split(",")):
                    select(s, variant, train_on, {"depth": d, "learning_rate": .08, "l2_leaf_reg": 3}, a.budget)
    if a.stage == "final":
        reports = [json.loads(q.read_text()) for q in RES.glob("select_*.json")]
        best = max(reports, key=lambda r: r["val_late"]["ap"])
        final(s, best, "best_on_validation")


if __name__ == "__main__":
    main()
