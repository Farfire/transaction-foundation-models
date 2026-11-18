"""User-disjoint synthetic-fraud probe using the strict PRAGMATIQ checkpoint."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.compose import make_column_transformer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import OrdinalEncoder
import torch

from pragmatiq import api
from pragmatiq.training.probe import build_probe_classifier

R = Path("results")
ROOT = R / "pragmatiq_holdout_10000_400_0"
RAW = ROOT / "raw"
OUTPUT = ROOT / "fraud"


def main():
    start = perf_counter()
    torch.set_num_threads(3)
    OUTPUT.mkdir(exist_ok=True)
    cut = pl.scan_parquet(RAW / "labels/default_12m.parquet").select(pl.col("eval_ts").max()).collect().item()
    cohorts = pl.concat([
        pl.read_parquet(ROOT / split / "profiles.parquet", columns=["user_id"]).with_columns(pl.lit(split).alias("split"))
        for split in ("train", "test")
    ])
    assert cohorts["user_id"].n_unique() == len(cohorts)
    labels = (pl.scan_parquet(RAW / "labels/fraud.parquet")
              .filter(pl.col("ts") >= cut)
              .join(cohorts.lazy(), on="user_id", how="inner")
              .collect())
    assert labels.select("user_id", "ts").n_unique() == len(labels)
    events = (pl.scan_parquet(RAW / "events.parquet")
              .filter((pl.col("source") == "transaction") & (pl.col("ts") >= cut))
              .join(labels.lazy(), on=["user_id", "ts"], how="inner")
              .sort("user_id", "ts").collect(engine="streaming"))
    assert len(events) == len(labels)
    assert events.select("user_id", "ts").n_unique() == len(labels)
    data = OUTPUT / "raw"
    data.mkdir(exist_ok=True)
    rows = events.to_arrow().to_pylist()
    case_ids = [f"purchase_{i:07d}" for i in range(len(rows))]
    encoded_input = [{"user_id": case, "ts": row["ts"], "source": "transaction", "fields": row["fields"]}
                     for case, row in zip(case_ids, rows)]
    event_schema = pq.ParquetFile(RAW / "events.parquet").schema_arrow
    profile_schema = pq.ParquetFile(RAW / "profiles.parquet").schema_arrow
    pq.write_table(pa.Table.from_pylist(encoded_input, schema=event_schema), data / "events.parquet")
    pq.write_table(pa.Table.from_pylist([], schema=profile_schema), data / "profiles.parquet")
    api.tokenize(data, OUTPUT / "tokenized", tokenizer_dir=ROOT / "tokenized_train/tokenizer")
    count = api.embed(OUTPUT / "tokenized", ROOT / "runs/credit", OUTPUT / "vectors.parquet", device="cpu")
    assert count["n_users"] == len(rows)

    columns = pd.DataFrame([dict(row["fields"]) for row in rows])
    columns["amount"] = pd.to_numeric(columns["amount"], errors="coerce").fillna(0)
    date = pd.to_datetime([row["ts"] for row in rows])
    columns = columns.assign(hour=date.hour, weekday=date.dayofweek)
    cat = columns.select_dtypes(include=["object", "string"]).columns.tolist()
    columns[cat] = columns[cat].fillna("MISSING")
    vectors = pq.read_table(OUTPUT / "vectors.parquet").to_pandas().set_index("user_id")
    z = np.stack(vectors.loc[case_ids, "embedding"])
    y = np.array([row["label"] for row in rows])
    train = np.array([row["split"] == "train" for row in rows])
    assert y[train].sum() and y[~train].sum()
    enc = make_column_transformer((OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat),
                                  remainder="passthrough").fit(columns.loc[train])
    raw = enc.transform(columns)
    result = {"cutoff": str(cut), "train_rows": int(train.sum()), "train_fraud": int(y[train].sum()),
              "test_rows": int((~train).sum()), "test_fraud": int(y[~train].sum()),
              "matched_labels": len(y), "features": list(columns.columns)}
    outputs = {"y": y[~train], "users": np.array([row["user_id"] for row in rows])[~train]}
    for name, x in [("raw", raw), ("raw_plus_vector", np.hstack([raw, z]))]:
        model, _ = build_probe_classifier("gbdt", 0, 1000, 1.)
        model.fit(x[train], y[train])
        scores = model.predict_proba(x[~train])[:, 1]
        result[name] = {"ap": average_precision_score(y[~train], scores),
                        "roc_auc": roc_auc_score(y[~train], scores)}
        outputs[name] = scores
    result["runtime_s"] = round(perf_counter() - start, 2)
    (OUTPUT / "metrics.json").write_text(json.dumps(result, indent=2))
    np.savez_compressed(OUTPUT / "predictions.npz", **outputs)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
