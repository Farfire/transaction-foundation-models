"""Chronological IBM TabFormer holdout used by the NVIDIA blueprint."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import polars as pl
from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder

DATA = Path("data")
RESULTS = Path("results")
SPLITS = ("train", "val", "test")
SEED = 42
FEATURES = ["User", "Card", "Year", "Month", "Day", "Hour", "Amount", "Use Chip",
            "Merchant Name", "Merchant City", "Merchant State", "Zip", "MCC"]
RAW_PARAMS = dict(n_estimators=400, max_depth=8, learning_rate=.0023,
                  colsample_bytree=.95, min_child_weight=12, subsample=.673,
                  reg_alpha=.01, reg_lambda=.001)
EMBED_PARAMS = dict(n_estimators=435, max_depth=12, learning_rate=.03774,
                    colsample_bytree=.587, min_child_weight=2.61, subsample=.569,
                    reg_alpha=.01364, reg_lambda=.000097, gamma=1.7)
COMBINED_PARAMS = dict(n_estimators=512, max_depth=12, learning_rate=.00305,
                       colsample_bytree=.768, min_child_weight=25.85, subsample=.65,
                       reg_alpha=.01, reg_lambda=.0001, gamma=4.8)


def prepare():
    source = DATA / "card_transaction.v1.csv"
    rows = pl.scan_csv(source, infer_schema_length=0, row_index_name="row_id")
    rows = rows.with_columns(
        pl.date(*(pl.col(c).cast(pl.Int32) for c in ("Year", "Month", "Day"))).alias("date"),
        pl.col("Is Fraud?").is_in(["Yes", "1"]).alias("fraud"),
    )
    labels = rows.select("row_id", "date", "fraud").collect(engine="streaming")
    days = labels.group_by("date").len().sort("date").with_columns(pl.col("len").cum_sum().alias("cum"))
    train_end, val_end = [days.filter(pl.col("cum") >= len(labels) * ratio)["date"][0] for ratio in (.8, .9)]
    ranges = (pl.col("date") < train_end,
              (pl.col("date") >= train_end) & (pl.col("date") < val_end),
              pl.col("date") >= val_end)
    details = {"full_rows": len(labels), "full_fraud": labels["fraud"].sum(),
               "train_val_cutoff": str(train_end), "val_test_cutoff": str(val_end),
               "seed": SEED, "splits": {}}
    samples = []
    for name, condition in zip(SPLITS, ranges):
        part = labels.filter(condition)
        targets = part["fraud"].to_numpy()
        if name == "train":
            rng = np.random.RandomState(SEED)
            positives = np.flatnonzero(targets)
            negatives = np.flatnonzero(~targets)
            positives = rng.choice(positives, min(len(positives), 100_000), replace=False)
            negatives = rng.choice(negatives, 1_000_000 - len(positives), replace=False)
            choice = np.r_[positives, negatives]
            rng.shuffle(choice)
        else:
            _, choice = train_test_split(np.arange(len(targets)), test_size=100_000,
                                         random_state=SEED, stratify=targets)
        ids = part["row_id"].to_numpy()[choice]
        samples.append(pl.DataFrame({"row_id": ids, "split": name, "sample_order": np.arange(len(ids))}))
        details["splits"][name] = {"source_rows": len(part), "source_fraud": int(targets.sum()),
                                   "sample_rows": len(ids), "sample_fraud": int(targets[choice].sum())}
    selection = pl.concat(samples)
    assert selection["row_id"].n_unique() == len(selection)
    # Left side is small. Preserve the notebook's sampled row ordering explicitly.
    sampled = selection.lazy().join(rows, on="row_id", how="inner").collect(engine="streaming")
    for name in SPLITS:
        part = sampled.filter(pl.col("split") == name).sort("sample_order")
        assert len(part) == details["splits"][name]["sample_rows"]
        assert part["fraud"].sum() == details["splits"][name]["sample_fraud"]
        part.drop("split", "sample_order").write_parquet(DATA / f"ibm_{name}.parquet")
    examples = pl.concat([rows.filter(~pl.col("fraud")).head(4), rows.filter(pl.col("fraud")).head(1)])
    examples.collect().drop("row_id", "date", "fraud").write_csv(RESULTS / "ibm_sample.csv")
    (RESULTS / "tabformer_protocol.json").write_text(json.dumps(details, indent=2))
    print(json.dumps(details, indent=2), flush=True)


def frames():
    return [pd.read_parquet(DATA / f"ibm_{name}.parquet") for name in SPLITS]


def prepare_extension():
    protocol = json.loads((RESULTS / "tabformer_protocol.json").read_text())
    date = int(protocol["val_test_cutoff"].replace("-", ""))
    scored = pl.scan_parquet(DATA / "ibm_test.parquet").select("row_id")
    remaining = (
        pl.scan_csv(DATA / "card_transaction.v1.csv", infer_schema_length=0, row_index_name="row_id")
        .filter(pl.col("Year").cast(pl.Int32) * 10_000 + pl.col("Month").cast(pl.Int32) * 100
                + pl.col("Day").cast(pl.Int32) >= date)
        .join(scored, on="row_id", how="anti", maintain_order="left")
        .with_columns(pl.col("Is Fraud?").is_in(["Yes", "1"]).alias("fraud"))
    )
    destination = DATA / "ibm_extension.parquet"
    remaining.sink_parquet(destination)
    part = pl.scan_parquet(destination).select(pl.len(), pl.col("fraud").sum()).collect().row(0)
    test = protocol["splits"]["test"]
    assert part == (test["source_rows"] - test["sample_rows"], test["source_fraud"] - test["sample_fraud"])
    print(f"Supplemental holdout {part[0]} rows, {part[1]} fraud", flush=True)


def raw_features(frame):
    out = frame.assign(
        Hour=frame["Time"].str.split(":").str[0].astype(int),
        Amount=frame["Amount"].str.replace(r"[$,]", "", regex=True).astype(float),
    )[FEATURES].copy()
    for name in ("User", "Card", "Year", "Month", "Day", "Merchant Name", "MCC"):
        out[name] = pd.to_numeric(out[name])
    out["Zip"] = pd.to_numeric(out["Zip"]).astype("float64")
    return out


def raw_encoder(raw_train):
    encoder = make_column_transformer(
        (OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
         make_column_selector(dtype_include=["object", "category", "string"])),
        remainder="passthrough",
    )
    return encoder.fit(raw_train)


def encode_raw(raw):
    encoder = raw_encoder(raw[0])
    return [encoder.transform(part) for part in raw]


def measure(y, scores):
    top = np.argsort(-scores, kind="stable")[:max(1, int(len(y) * .001))]
    caught = int(y[top].sum())
    return {"ap": float(average_precision_score(y, scores)), "roc_auc": float(roc_auc_score(y, scores)),
            "alert_budget": len(top), "fraud_caught": caught, "fraud_total": int(y.sum()),
            "precision_at_budget": caught / len(top), "recall_at_budget": caught / int(y.sum())}


def fit_xgb(name, x, y, params, row_ids, output_prefix="ibm"):
    start = perf_counter()
    model = train_xgb(x, y, params)
    return save_scores(name, model, x, y, row_ids, start, model.best_iteration + 1, output_prefix)


def train_xgb(x, y, params):
    from xgboost import XGBClassifier

    model = XGBClassifier(**params, random_state=SEED, n_jobs=4, scale_pos_weight=1.0, tree_method="hist",
                          device="cpu", early_stopping_rounds=20, eval_metric="auc")
    model.fit(x[0], y[0], eval_set=[(x[1], y[1])], verbose=False)
    return model


def save_scores(name, model, x, y, row_ids, start, best_trees=None, output_prefix="ibm"):
    val, test = [model.predict_proba(part)[:, 1] for part in x[1:]]
    result = {"name": name, "runtime_s": round(perf_counter() - start, 2), "best_trees": best_trees,
              "train_rows": len(y[0]), "val": measure(y[1], val), "test": measure(y[2], test)}
    base = RESULTS / f"{output_prefix}_{name}"
    base.with_suffix(".json").write_text(json.dumps(result, indent=2))
    np.savez_compressed(base.with_suffix(".npz"), val_id=row_ids[1], test_id=row_ids[2],
                        val_y=y[1], test_y=y[2], val_score=val, test_score=test)
    print(json.dumps(result), flush=True)
    return result


def baseline():
    parts = frames()
    fit_xgb("raw", encode_raw([raw_features(part) for part in parts]),
            [part.fraud.to_numpy() for part in parts], RAW_PARAMS,
            [part.row_id.to_numpy() for part in parts])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=["prepare", "baseline", "extension"])
    args = parser.parse_args()
    {"prepare": prepare, "baseline": baseline, "extension": prepare_extension}[args.operation]()
