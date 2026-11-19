"""Train a local masked-reconstruction encoder and embed past-only card sequences."""
import argparse
from pathlib import Path

import numpy as np
import polars as pl
import torch
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn

ROOT = Path(__file__).resolve().parent
SEED = 42
SPLITS = ("train", "validation", "test")
CAT = ["mcc", "country", "currency", "channel"]
STATIC = ["log_gbp", "hour", "weekday"]
BEHAVIOR = ["log_gap_h", "count_1h", "count_4h", "count_24h", "count_168h", "count_720h",
            "amount_delta_30d", "prior_merchant"]


def encoders(frames, ids, times, train, targets):
    """Learn 64 masked-reconstruction dimensions from current and earlier card payments."""
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    num = [*STATIC, *BEHAVIOR]
    fill = SimpleImputer(strategy="median").fit(frames[0][num].iloc[train])
    a = [fill.transform(f[num]).astype("float32") for f in frames]
    scale = StandardScaler().fit(a[0][train])
    cat = OneHotEncoder(sparse_output=False, dtype="float32", handle_unknown="ignore")
    cat.fit(frames[0][CAT].iloc[train])
    base = [np.column_stack((np.clip(scale.transform(x), -8, 8), cat.transform(f[CAT]))).astype("float32")
            for x, f in zip(a, frames)]

    def context(b, u, t, loc):
        blocks = [b[loc]]
        for offset in (1, 2, 3):
            prior = np.maximum(loc-offset, 0)
            ok = (loc >= offset) & (u[prior] == u[loc]) & (t[prior] < t[loc])
            blocks.append(b[prior]*ok[:, None])
        return np.column_stack(blocks)

    sample = rng.choice(train, 200_000, replace=False)
    fit = torch.from_numpy(context(base[0], ids[0], times[0], sample))
    width = fit.shape[1]
    encoder = nn.Sequential(nn.Linear(width, 96), nn.GELU(), nn.Linear(96, 64))
    decoder = nn.Linear(64, width)
    optimizer = torch.optim.AdamW([*encoder.parameters(), *decoder.parameters()], lr=.001)
    for _ in range(8):
        for loc in torch.randperm(len(fit)).split(2048):
            x = fit[loc]
            keep = torch.rand_like(x) >= .20
            optimizer.zero_grad()
            error = (decoder(encoder(x*keep)) - x).square()
            error[~keep].mean().backward()
            optimizer.step()
    out = []
    with torch.no_grad():
        for i in targets:
            matrix, u, t = base[i], ids[i], times[i]
            out.append(np.concatenate([
                encoder(torch.from_numpy(context(matrix, u, t, loc))).numpy()
                for loc in np.array_split(np.arange(len(u)), (len(u)+16383)//16384)
            ]))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-2m", action="store_true")
    args = parser.parse_args()
    splits = ("train", "test_2m") if args.test_2m else SPLITS
    targets = [1] if args.test_2m else range(len(splits))
    columns = ["user_id", "ts", "label", *CAT, *STATIC, *BEHAVIOR]
    parts = [pl.read_parquet(ROOT / "data" / f"{s}.parquet", columns=columns) for s in splits]
    ids = [f["user_id"].str.slice(2).cast(pl.Int32).to_numpy() for f in parts]
    times = [f["ts"].cast(pl.Int64).to_numpy() for f in parts]
    y = parts[0]["label"].to_numpy()
    p, n = np.flatnonzero(y), np.flatnonzero(y == 0)
    train = np.sort(np.r_[p, np.random.default_rng(SEED).choice(n, 500_000-len(p), replace=False)])
    frames = [p.with_columns(pl.col(CAT).fill_null("MISSING")).to_pandas() for p in parts]
    z = encoders(frames, ids, times, train, targets)
    for i, embedding in zip(targets, z):
        split, user, ts = splits[i], ids[i], times[i]
        assert embedding.shape == (len(user), 64) and np.isfinite(embedding).all()
        np.savez(ROOT / "data" / f"{split}_embeddings.npz", users=user, ts=ts, embedding=embedding)
        print(split, embedding.shape, flush=True)
