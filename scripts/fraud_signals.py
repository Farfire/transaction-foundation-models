"""Historical-only signals on IBM TabFormer, indexed by the original CSV row."""
from datetime import datetime
import numpy as np
import polars as pl

from tabformer import DATA

DAY = 1440
OFFSET = 1 << 26
TRAIN_END = int((datetime(2017, 5, 14) - datetime(1970, 1, 1)).total_seconds() // 60)
TEST_START = int((datetime(2018, 10, 12) - datetime(1970, 1, 1)).total_seconds() // 60)
LABEL_DELAY = 30 * DAY
CACHE = DATA / "fraud_signals.parquet"
STATIC = DATA / "fraud_static_inputs.parquet"


def packed(groups, minutes):
    return groups.astype(np.int64) * OFFSET + minutes


def counts_since(index, groups, end, minutes):
    start = np.searchsorted(index, packed(groups, np.maximum(0, minutes)))
    return end - start


def previous_history(groups, minutes, amounts, chosen, name):
    keys = packed(groups, minutes)
    order = keys.argsort(kind="stable")
    index = keys[order]
    group, t = groups[chosen], minutes[chosen]
    end = np.searchsorted(index, packed(group, t))
    start = np.searchsorted(index, packed(group, np.zeros_like(t)))
    result = {}
    for hours in (1, 24, 168):
        result[f"{name}_count_{hours}h"] = counts_since(index, group, end, t - hours * 60).astype("float32")
    last = index[np.maximum(end - 1, 0)] % OFFSET
    gap = np.where(end > start, t - last, np.nan)
    result[f"{name}_gap"] = np.log1p(gap).astype("float32")
    assert np.nanmin(gap) > 0
    if name == "account":
        last_weeks = np.zeros(len(t), dtype=np.float32)
        for week in range(1, 5):
            past = t - week * 7 * DAY
            earlier_end = np.searchsorted(index, packed(group, np.maximum(0, past)))
            last_weeks += counts_since(index, group, earlier_end, past - 60)
        expected = last_weeks / 4
        actual = result["account_count_1h"] + 1
        result["expected_1h"] = expected
        result["excess_1h"] = actual - expected
        result["ratio_1h"] = np.log((actual + 1) / (expected + 1))
        month_start = np.searchsorted(index, packed(group, np.maximum(0, t - 30 * DAY)))
        cumulative = np.r_[0.0, np.cumsum(np.abs(amounts[order]), dtype=np.float64)]
        previous_mean = (cumulative[end] - cumulative[month_start]) / np.maximum(1, end - month_start)
        result["amount_ratio"] = (np.log1p(np.abs(amounts[chosen])) - np.log1p(previous_mean)).astype("float32")
    return result


def older_rates(groups, minutes, fraud, chosen, available, prior, name, strength):
    # All lookup labels come from the original training era, even in the test period.
    train = minutes < TRAIN_END
    keys = packed(groups[train], minutes[train])
    index = np.sort(keys)
    bad = np.sort(keys[fraud[train]])
    group = groups[chosen]
    low = packed(group, np.zeros_like(available))
    high = packed(group, available)
    count = np.searchsorted(index, high) - np.searchsorted(index, low)
    positive = np.searchsorted(bad, high) - np.searchsorted(bad, low)
    assert (positive <= count).all()
    probability = (positive + strength * prior) / (count + strength)
    return {name + "_rate": probability.astype("float32"),
            name + "_history": np.log1p(count).astype("float32")}


def prepare():
    print("Reading IBM transactions", flush=True)
    raw = pl.scan_csv(DATA / "card_transaction.v1.csv", infer_schema_length=0, row_index_name="row_id")
    raw = raw.with_columns(
        (pl.datetime(
            *(pl.col(k).cast(pl.Int16) for k in ("Year", "Month", "Day")),
            pl.col("Time").str.slice(0, 2).cast(pl.Int8),
            pl.col("Time").str.slice(-2, 2).cast(pl.Int8),
        ).dt.epoch("s") // 60).cast(pl.Int32).alias("minute"),
        pl.col("Is Fraud?").is_in(["Yes", "1"]).alias("fraud"),
    )
    source = raw.select(
        "minute", "fraud", pl.col("User").cast(pl.Int16), pl.col("Card").cast(pl.Int8),
        pl.col("Merchant Name").cast(pl.Int64), pl.col("MCC").cast(pl.Int16),
        pl.col("Amount").str.replace_all(r"[$,]", "").cast(pl.Float32),
    ).collect(engine="streaming")
    t, y, users, cards, merchant, mcc, amount = [col.to_numpy() for col in source]
    train_ids = pl.read_parquet(DATA / "ibm_train.parquet", columns=["row_id"])["row_id"].to_numpy()
    keep = t >= TRAIN_END
    keep[train_ids] = True
    selected = np.flatnonzero(keep)
    available = np.minimum(t[selected] - LABEL_DELAY, TRAIN_END)
    assert t.min() > LABEL_DELAY and t.max() < OFFSET
    all_count = np.searchsorted(np.sort(t[t < TRAIN_END]), available)
    fraud_count = np.searchsorted(np.sort(t[y & (t < TRAIN_END)]), available)
    # Jeffreys smoothing uses no fraud labels from the future even at the first date.
    prior = (fraud_count + .5) / (all_count + 1)
    clock = (t // DAY + 3) % 7 * 24 + (t % DAY) // 60
    _, merchant_code = np.unique(merchant, return_inverse=True)
    signals = {
        "row_id": selected.astype("uint32"), "minute": t[selected],
        "fraud": y[selected], "hour": (t[selected] % DAY) // 60,
        "weekday": (t[selected] // DAY + 3) % 7, "amount": amount[selected],
    }
    for group, name, strength in [(merchant_code, "merchant", 500), (mcc, "sector", 2000), (clock, "clock", 4000)]:
        print(f"Past {name} fraud rates", flush=True)
        signals.update(older_rates(group, t, y, selected, available, prior, name, strength))
    print("Strictly past activity windows", flush=True)
    signals.update(previous_history(users, t, amount, selected, "account"))
    signals.update(previous_history(users.astype(np.int32) * 16 + cards, t, amount, selected, "card"))
    assert cards.min() >= 0 and cards.max() < 16
    pairs = users.astype(np.int64) * (merchant_code.max() + 1) + merchant_code
    pair_index = np.sort(packed(pairs, t))
    group = pairs[selected]
    before = np.searchsorted(pair_index, packed(group, t[selected]))
    first = np.searchsorted(pair_index, packed(group, np.zeros(len(group), dtype=np.int32)))
    signals["familiarity"] = np.log1p(before - first).astype("float32")
    pl.DataFrame(signals).write_parquet(CACHE)
    print("Preparing shared NVIDIA input fields", flush=True)
    saved_rows = pl.scan_parquet(CACHE).select("row_id")
    static = raw.join(saved_rows, on="row_id", how="semi", maintain_order="left")
    static.drop("Errors?", "Is Fraud?", "fraud", "minute").sink_parquet(STATIC)
    assert len(selected) == 1_000_000 + 2_435_982 + 2_442_795
    print(f"{len(selected):,} rows ready", flush=True)


if __name__ == "__main__":
    prepare()
