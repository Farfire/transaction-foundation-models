"""P1 adaptation methods on the same pretrained small models (pilot cohorts: fit 35k, choose 25k, test 100k).

frozen heads on [client emb, merchant emb]: logistic probe, linear SVM, RBF SVM (Nystroem 2 000 + linear SVM),
LoRA (rank 8, alpha 8, on Q/K/V/O and the SwiGLU MLP as in PRAGMA) and full fine-tuning, both with a linear head
on the concatenated client and merchant embeddings, one epoch, checkpoint chosen on validation AP.
"""
import argparse
import json
from time import perf_counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

import r3_fm as fm
from r3_common import OUT, evaluate, pilot
from tabformer import DATA, SEED, SPLITS

RES = OUT / "adapt"
EMB = DATA / "r3emb"


def frozen(name):
    ids, y, _ = pilot()
    x = [np.hstack([np.load(EMB / f"fm_{name}_{c}16_target_{s}.npy").astype(np.float32) for c in ("user", "merchant")]) for s in SPLITS]
    sc = StandardScaler().fit(x[0])
    x = [sc.transform(v) for v in x]
    out = {}
    for label, make, grid in (("logistic_probe", lambda c: LogisticRegression(C=c, max_iter=3000), (.001, .01, .1, 1)),
                              ("linear_svm", lambda c: LinearSVC(C=c, max_iter=5000), (.001, .01, .1)),):
        best = max(((average_precision_score(y[1], (m := make(c).fit(x[0], y[0])).decision_function(x[1])), c, m) for c in grid),
                   key=lambda r: r[0])
        out[label] = {"C": best[1], "val": evaluate(y[1], best[2].decision_function(x[1])),
                      "test": evaluate(y[2], best[2].decision_function(x[2]))}
    best = None
    for g in (.1 / x[0].shape[1], 1 / x[0].shape[1]):
        ny = Nystroem(gamma=g, n_components=2000, random_state=SEED).fit(x[0])
        z = [ny.transform(v) for v in x]
        for c in (.01, .1):
            m = LinearSVC(C=c, max_iter=5000).fit(z[0], y[0])
            ap = average_precision_score(y[1], m.decision_function(z[1]))
            if best is None or ap > best[0]:
                best = (ap, g, c, m.decision_function(z[1]), m.decision_function(z[2]))
    out["rbf_svm_nystroem"] = {"gamma": best[1], "C": best[2], "val": evaluate(y[1], best[3]), "test": evaluate(y[2], best[4])}
    return out


class LoRA(nn.Module):
    def __init__(self, base, r=8, alpha=8):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.a = nn.Parameter(torch.randn(r, base.in_features) * .01)
        self.b = nn.Parameter(torch.zeros(base.out_features, r))

    def forward(self, x):
        return self.base(x) + (x @ self.a.T @ self.b.T) * self.scale


def add_lora(model):
    for p in model.parameters():
        p.requires_grad_(False)
    for blk in model.blocks:
        for parent, names in ((blk.mix, ("q", "k", "v", "o")), (blk, ("gate", "up", "down"))):
            for n in names:
                setattr(parent, n, LoRA(getattr(parent, n)))


def batches(seq, idx, bs):
    for s in range(0, len(idx), bs):
        loc = idx[s:s + bs]
        yield loc, [(seq[c][0][loc], seq[c][1][loc]) for c in ("user", "merchant")]


def tensors(q, prior, evd, device):
    """Fixed 17-event layout with left padding (invalid events are PAD)."""
    pos = np.searchsorted(evd["row"], np.maximum(prior, 0))
    toks = np.concatenate([evd["tokens"][pos], evd["tokens"][q][:, None]], 1).astype(np.int64)
    mins = np.concatenate([evd["minute"][pos], evd["minute"][q][:, None]], 1).astype(np.int64)
    valid = np.concatenate([prior >= 0, np.ones((len(q), 1), bool)], 1)
    toks[~valid] = 0
    return torch.from_numpy(toks).to(device), torch.from_numpy(mins).to(device), torch.from_numpy(valid).to(device)


def score(model, head, split, device, bs=256):
    seq = {c: fm.cohort_sequences(c, split)[:2] for c in ("user", "merchant")}
    evd = fm.cohort_sequences("user", split)[2]
    out = np.zeros(len(seq["user"][0]), np.float32)
    model.eval()
    with torch.inference_mode():
        for loc, pairs in batches(seq, np.arange(len(out)), bs):
            z = torch.cat([model.embed(*tensors(q, p, evd, device)) for q, p in pairs], 1)
            out[loc] = head(z).squeeze(1).float().cpu().numpy()
    return out


def tune(name, method, full):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(SEED)
    model, c = fm.load(name, device)
    assert c["arch"] == "flat"
    if method == "lora":
        add_lora(model)
        model.to(device)
    head = nn.Linear(2 * c["d"], 1).to(device)
    params = [p for p in model.parameters() if p.requires_grad] + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3 if method == "lora" else 1e-4, weight_decay=.01)
    ids, y, _ = pilot()
    seq = {cx: fm.cohort_sequences(cx, "train")[:2] for cx in ("user", "merchant")}
    evd = fm.cohort_sequences("user", "train")[2]
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(y[0]))
    t0, best, log = perf_counter(), None, []
    checks = {len(order) // 2, len(order)}
    seen = 0
    for loc, pairs in batches(seq, order, 64):
        model.train()
        z = torch.cat([model.embed(*tensors(q, p, evd, device)) for q, p in pairs], 1)
        loss = F.binary_cross_entropy_with_logits(head(z).squeeze(1), torch.from_numpy(y[0][loc]).float().to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        seen += len(loc)
        if any(seen >= k > seen - len(loc) for k in checks):
            val = score(model, head, "val", device)
            ap = average_precision_score(y[1], val)
            log.append({"rows_seen": seen, "val_ap": ap, "seconds": round(perf_counter() - t0, 1)})
            print(name, method, log[-1], flush=True)
            if best is None or ap > best[0]:
                best = (ap, {k: v.detach().clone() for k, v in model.state_dict().items()},
                        {k: v.detach().clone() for k, v in head.state_dict().items()}, val)
    model.load_state_dict(best[1])
    head.load_state_dict(best[2])
    trainable = sum(p.numel() for p in params)
    test = score(model, head, "test", device)
    r = {"trainable_parameters": trainable, "log": log, "val": evaluate(y[1], best[3]), "test": evaluate(y[2], test)}
    scores = {"val_score": best[3], "test_score": test}
    if full:
        ext = score(model, head, "extension", device)
        rows = np.load(OUT / "history" / "rows.npz")["extension_id"]
        import polars as pl
        e = pl.read_parquet(DATA / "ibm_extension.parquet", columns=["row_id", "fraud"])
        k = np.argsort(e["row_id"].to_numpy())
        ye = e["fraud"].to_numpy()[k[np.searchsorted(e["row_id"].to_numpy()[k], rows)]].astype(int)
        r["test_full"] = evaluate(np.r_[y[2], ye], np.r_[test, ext])
        scores["extension_score"] = ext
    r["seconds"] = round(perf_counter() - t0, 1)
    np.savez_compressed(RES / f"{name}_{method}.npz", val_id=ids[1], test_id=ids[2], **scores)
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--methods", nargs="+", default=["frozen", "lora", "full"])
    p.add_argument("--full-test", action="store_true")
    a = p.parse_args()
    RES.mkdir(exist_ok=True)
    path = RES / f"{a.name}.json"
    report = json.loads(path.read_text()) if path.exists() else {"model": a.name, "seed": SEED}
    for m in a.methods:
        if m in report:
            continue
        report[m] = frozen(a.name) if m == "frozen" else tune(a.name, m, a.full_test)
        path.write_text(json.dumps(report, indent=2, default=float))
        print(a.name, m, "done", flush=True)


if __name__ == "__main__":
    main()
