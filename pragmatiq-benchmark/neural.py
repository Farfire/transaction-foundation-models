"""Train a small neural fraud detector from random weights on the same cohort."""
import json

import numpy as np
import polars as pl
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn

from benchmark import CAT, HISTORY, ROOT, SEED, SPLITS, STATIC, metrics


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    cols = [*CAT, *STATIC, *HISTORY]
    parts = [pl.read_parquet(ROOT / "data" / f"{split}.parquet", columns=[*cols, "label"]) for split in SPLITS]
    y = [p["label"].to_numpy() for p in parts]
    pos, neg = np.flatnonzero(y[0]), np.flatnonzero(y[0] == 0)
    train = np.sort(np.r_[pos, rng.choice(neg, 500_000-len(pos), replace=False)])
    parts[0] = parts[0][train]
    y[0] = y[0][train]
    frames = [p.select(cols).with_columns(pl.col(CAT).fill_null("MISSING")).to_pandas() for p in parts]
    encode = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()),
         [*STATIC, *HISTORY]),
        ("cats", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32), CAT),
    ]).fit(frames[0])
    data = [torch.from_numpy(encode.transform(frame).astype("float32")) for frame in frames]
    net = nn.Sequential(nn.Linear(data[0].shape[1], 64), nn.ReLU(), nn.Linear(64, 32),
                        nn.ReLU(), nn.Linear(32, 1))
    loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([8.]))
    optim = torch.optim.AdamW(net.parameters(), lr=.002)
    targets = torch.from_numpy(y[0].astype("float32"))
    best_ap = -1
    for epoch in range(1, 13):
        net.train()
        for at in torch.randperm(len(targets)).split(4096):
            optim.zero_grad()
            objective = loss(net(data[0][at]).squeeze(1), targets[at])
            objective.backward()
            optim.step()
        net.eval()
        with torch.no_grad():
            v = torch.cat([net(x).sigmoid().ravel() for x in data[1].split(16_384)]).numpy()
        score = average_precision_score(y[1], v)
        if score > best_ap:
            best_ap, best_epoch = score, epoch
            best = {k: p.detach().clone() for k, p in net.state_dict().items()}
    net.load_state_dict(best)
    with torch.no_grad():
        val, test = [torch.cat([net(x).sigmoid().ravel() for x in d.split(16_384)]).numpy() for d in data[1:]]
    p, n = np.flatnonzero(y[2]), np.flatnonzero(y[2] == 0)
    sample = np.sort(np.r_[rng.choice(p, 112, replace=False), rng.choice(n, 99_888, replace=False)])
    mcc = parts[0].filter(pl.col("label") == 1)["mcc"].drop_nulls().unique().to_list()
    overlap = (parts[2]["channel"].to_numpy() == "online") & np.isin(parts[2]["mcc"].to_numpy(), mcc)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    data = {"epoch": best_epoch, "validation": metrics(y[1], val), "test_natural": metrics(y[2], test),
            "test_100k_112": metrics(y[2][sample], test[sample]),
            "test_online_shared_mcc": metrics(y[2][overlap], test[overlap])}
    (out / "neural_metrics.json").write_text(json.dumps(data, indent=2))
    np.savez_compressed(out / "neural_predictions.npz", test_y=y[2], test_neural=test,
                        val_y=y[1], val_neural=val, matched_100k=sample, online_shared_mcc=overlap)
    print(json.dumps(data), flush=True)
