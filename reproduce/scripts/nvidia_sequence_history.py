"""Collect the 16 strictly earlier client and merchant events for each IBM query."""
import os

import numpy as np
import pandas as pd
import polars as pl
from sklearn.model_selection import train_test_split

from nvidia_port import raw_tokens
from tabformer import DATA, RESULTS, SEED, SPLITS

OUTPUT = RESULTS / "nvidia_sequence_history"
HISTORY = 16
FIELDS = [
    "User", "Card", "Year", "Month", "Day", "Time", "Amount", "Use Chip",
    "Merchant Name", "Merchant State", "Zip", "MCC",
]


def lookup(group, minute, queries):
    # A stable sort retains CSV order for equally dated historical rows.
    shift = int(minute.max()).bit_length()
    assert int(group.max()).bit_length() + shift < 64
    keys = (group.astype("uint64") << shift) | minute.astype("uint64")
    order = np.argsort(keys, kind="stable").astype(np.int32)
    ordered = keys[order]
    end = np.searchsorted(ordered, keys[queries], side="left")
    pos = end[:, None] - np.arange(HISTORY, 0, -1)
    candidates = order[np.maximum(pos, 0)]
    valid = (pos >= 0) & (group[candidates] == group[queries, None])
    assert np.all(~valid | (minute[candidates] < minute[queries, None]))
    assert np.all(~valid[:, :-1] | valid[:, 1:])
    assert np.all(~valid[:, :-1] | (minute[candidates[:, :-1]] <= minute[candidates[:, 1:]]))
    return np.where(valid, candidates, -1)


def save(path, values):
    temporary = path.with_suffix(".part")
    with temporary.open("wb") as handle:
        np.savez(handle, **values)
    os.replace(temporary, path)


def main():
    OUTPUT.mkdir(exist_ok=True)
    source = pl.scan_csv(DATA / "card_transaction.v1.csv", infer_schema_length=0, row_index_name="row_id")
    groups = source.select(
        pl.col("User").cast(pl.UInt16),
        pl.col("Merchant Name").cast(pl.Int64),
        (
            (pl.date(*(pl.col(c).cast(pl.Int32) for c in ("Year", "Month", "Day"))).cast(pl.Int32) * 1440)
            + pl.col("Time").str.slice(0, 2).cast(pl.Int32) * 60
            + pl.col("Time").str.slice(3, 2).cast(pl.Int32)
        ).alias("minute"),
    ).collect(engine="streaming")
    current, labels, slices = {}, {}, {}
    offset = 0
    for split, count in zip(SPLITS, (35_000, 25_000, None)):
        part = pl.read_parquet(DATA / f"ibm_{split}.parquet", columns=["row_id", "fraud"])
        ids, y = part["row_id"].to_numpy(), part["fraud"].to_numpy()
        if count is not None:
            chosen, _ = train_test_split(np.arange(len(ids)), train_size=count, random_state=SEED, stratify=y)
            ids, y = ids[chosen], y[chosen]
        current[split], labels[split] = ids.astype(np.int32), y
        slices[split] = slice(offset, offset + len(ids))
        offset += len(ids)
    queries = np.concatenate(list(current.values()))
    assert len(np.unique(queries)) == len(queries)
    minute = groups["minute"].to_numpy()
    minute = (minute - minute.min()).astype(np.uint32)
    spatial = {}
    spatial["user"] = lookup(groups["User"].to_numpy(), minute, queries)
    print("strict client histories ready", flush=True)
    merchants, _ = pd.factorize(groups["Merchant Name"].to_numpy())
    assert merchants.min() == 0
    spatial["merchant"] = lookup(merchants, minute, queries)
    del groups, minute, merchants
    print("strict merchant histories ready", flush=True)
    out = {f"{split}_{key}": item for split in SPLITS for key, item in
           (("id", current[split]), ("y", labels[split]))}
    for kind, histories in spatial.items():
        out.update({f"{split}_{kind}": histories[slices[split]] for split in SPLITS})
    save(OUTPUT / "rows.npz", out)

    needed = np.unique(np.concatenate((queries, *(h[h >= 0] for h in spatial.values()))))
    selected_ids = pl.DataFrame({"row_id": needed.astype(np.uint32)}).lazy()
    selected = (
        source.select("row_id", *FIELDS).join(selected_ids, on="row_id", how="semi")
        .sort("row_id").collect(engine="streaming")
    )
    assert np.array_equal(selected["row_id"].to_numpy(), needed)
    tokens = np.empty((len(needed), 12), dtype=np.uint16)
    start = 0
    for chunk in selected.iter_slices(n_rows=100_000):
        block = raw_tokens(chunk.select(FIELDS).to_pandas())[:, 1:-1]
        assert block.min() >= 5 and block.max() < 6251
        tokens[start:start + len(chunk)] = block
        start += len(chunk)
    assert start == len(tokens)
    del selected
    print(f"tokenized {len(needed)} unique events", flush=True)

    for split in SPLITS:
        out[f"{split}_current"] = tokens[np.searchsorted(needed, current[split])]
        for kind in spatial:
            history = out[f"{split}_{kind}"]
            result = np.zeros((*history.shape, 12), dtype=np.uint16)
            real = history >= 0
            result[real] = tokens[np.searchsorted(needed, history[real])]
            assert np.array_equal(result.any(axis=2), real)
            out[f"{split}_{kind}"] = result
        print(split, len(current[split]), int(labels[split].sum()), flush=True)
    save(OUTPUT / "tokens.npz", out)


if __name__ == "__main__":
    main()
