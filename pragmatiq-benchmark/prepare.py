"""Build card-payment labels and strictly earlier transaction features."""
import argparse
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
KEYS = ("amount", "currency", "mcc", "merchant", "txn_type", "channel", "country")
FX = {"GBP": 1.0, "EUR": 1.17, "PLN": 5.05, "USD": 1.27}
DAY = 86_400_000_000


def load_transactions(raw):
    scanner = pq.ParquetFile(raw / "events.parquet")
    tables = []
    for batch in scanner.iter_batches(batch_size=65_536):
        part = batch.filter(pc.equal(batch["source"], "transaction"))
        if part.num_rows:
            fields = [pc.map_lookup(part["fields"], k, "first") for k in KEYS]
            tables.append(pa.Table.from_arrays([part["user_id"], part["ts"], *fields],
                                               names=["user_id", "ts", *KEYS]))
    return pl.from_arrow(pa.concat_tables(tables)).sort(["user_id", "ts"], maintain_order=True)


def prepare(split):
    raw = ROOT / "data" / split
    df = load_transactions(raw)
    positive = pl.read_parquet(raw / "labels/fraud.parquet").filter(pl.col("label") == 1)
    assert positive.select("user_id", "ts").n_unique() == len(positive)
    df = df.join(positive, on=["user_id", "ts"], how="left", maintain_order="left").with_columns(
        pl.col("label").fill_null(0),
        pl.col("amount").cast(pl.Float32, strict=False).abs(),
        pl.col("currency").replace_strict(FX, default=None, return_dtype=pl.Float32).alias("fx"),
        pl.col("ts").dt.hour().alias("hour"), pl.col("ts").dt.weekday().alias("weekday"),
    ).with_columns((pl.col("amount") / pl.col("fx")).log1p().alias("log_gbp"))
    assert df["label"].sum() == len(positive)
    # Tied events see identical past counts and never inform each other's history.
    user = df["user_id"].str.slice(2).cast(pl.Int64).to_numpy()
    ts = df["ts"].cast(pl.Int64).to_numpy()
    tm = ts - ts.min()
    step = 1 << 47
    assert tm.max() < step
    key = user * step + tm
    assert np.all(key[:-1] <= key[1:])
    end = np.searchsorted(key, key)
    first = np.searchsorted(key, user * step)
    assert (end >= first).all()
    last = ts[np.maximum(end - 1, 0)]
    features = {"log_gap_h": np.log1p(np.where(end > first, ts - last, np.nan) / (DAY / 24))}
    for hours in (1, 4, 24, 168, 720):
        start = np.searchsorted(key, user * step + np.maximum(tm - hours * (DAY // 24), 0))
        features[f"count_{hours}h"] = (end - start).astype("float32")
    amount = df["log_gbp"].to_numpy()
    finite = np.isfinite(amount)
    total = np.r_[0., np.cumsum(np.where(finite, amount, 0), dtype=np.float64)]
    n = np.r_[0, np.cumsum(finite)]
    count = n[end] - n[start]
    mean = np.divide(total[end] - total[start], count, out=np.full(len(ts), np.nan), where=count > 0)
    features["amount_delta_30d"] = amount - mean
    df = df.with_columns([pl.Series(k, v, dtype=pl.Float32) for k, v in features.items()])
    for name in ("merchant", "country", "currency"):
        df = df.with_columns((pl.col("ts").rank(method="min").over(["user_id", name]) - 1)
                             .cast(pl.Float32).alias(f"prior_{name}"))
    card = df.filter(pl.col("txn_type") == "card_payment").drop("fx", "txn_type")
    out = ROOT / "data" / f"{split}.parquet"
    card.write_parquet(out)
    print(split, len(card), int(card["label"].sum()), "found before card filter", len(positive), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("train", "validation", "test", "test_2m"))
    prepare(parser.parse_args().split)
