"""Mac vs Colab speed test, self-contained (runs unchanged on both): the GRU of r3_fm.py and the XGBoost head.

Per run: GRU pretraining (200 steps, batch 64 and 256, windows of 17 events x 12 fields), GRU embedding
inference (16 384 sequences of 9 events, batch 512), XGBoost fit (300k rows x 140 features, 200 trees, depth 8).
Synthetic inputs of the real shapes; 3 runs; prints one JSON line per run.
"""
import json
import platform
from time import perf_counter

import numpy as np
import xgboost as xgb  # before torch: on macOS the reverse order crashes (two OpenMP runtimes)
import torch
import torch.nn as nn
import torch.nn.functional as F

V = 6252
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


class GRU(nn.Module):  # copy of r3_fm.GRU
    def __init__(self, d=256):
        super().__init__()
        self.tok = nn.Embedding(V, d)
        self.rnn = nn.GRU(d, 512, num_layers=2, batch_first=True)
        self.proj = nn.Linear(512, d)
        self.field = nn.Embedding(12, d)
        self.head = nn.Linear(d, V, bias=False)

    def forward(self, ev, hidden=False):
        h, _ = self.rnn(self.tok(ev).sum(2))
        return h if hidden else self.head(self.proj(h)[:, :, None] + self.field.weight[None, None])


def sync():
    torch.cuda.synchronize() if dev == "cuda" else torch.mps.synchronize() if dev == "mps" else None


def train(bs, steps=200):
    torch.manual_seed(0)
    m = GRU().to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    ev = torch.randint(5, V, (bs, 17, 12), device=dev)
    for i in range(steps + 20):
        if i == 20:
            sync()
            t = perf_counter()
        loss = F.cross_entropy(m(ev)[:, :-1].reshape(-1, V), ev[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    sync()
    return (perf_counter() - t) / steps


def infer(n=16384, bs=512):
    m = GRU().to(dev).eval()
    ev = torch.randint(5, V, (n, 9, 12), device=dev)
    with torch.inference_mode():
        m(ev[:bs], hidden=True)
        sync()
        t = perf_counter()
        for s in range(0, n, bs):
            m(ev[s:s + bs], hidden=True)[:, -1].float().cpu()
        sync()
    return n / (perf_counter() - t)


def trees(device):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300_000, 140)).astype(np.float32)
    y = (rng.random(300_000) < .025).astype(int)
    t = perf_counter()
    xgb.XGBClassifier(n_estimators=200, max_depth=8, tree_method="hist", device=device, n_jobs=-1).fit(x, y)
    return perf_counter() - t


if __name__ == "__main__":
    name = torch.cuda.get_device_name() if dev == "cuda" else platform.processor() or platform.machine()
    for run in range(3):
        r = {"run": run + 1, "device": dev, "name": name, "train_s_per_step_b64": train(64), "train_s_per_step_b256": train(256),
             "infer_seq_per_s": infer(), "xgb_cpu_s": trees("cpu")}
        if dev == "cuda":
            r["xgb_cuda_s"] = trees("cuda")
        print(json.dumps(r), flush=True)
