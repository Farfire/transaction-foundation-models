"""Overnight GPU pipeline (CUDA on Colab, MPS on the Mac): GRU pretraining at scale, end-to-end fine-tuning, probes.

Input: data/colab/ibm_events.npz (r3_colab_export.py) + the Mac baseline encoder data/r3_fm/gru.pt (1 200 steps).
Protocol, same cohorts as the Mac results: pretraining corpus = every event before the train cutoff (2017-05-14),
self-supervised next-event prediction on 17-event windows of customer and merchant streams, early stopping on the
loss of validation-period windows. Downstream: fit on the 1M train sample, choose on the 500k validation rows
(val + valx), test 100k + extension (2 442 795). Each payment = customer and merchant sequences of up to 8 strictly
earlier events + the payment itself. Selection only on validation AP; test scored for the record.
This process only runs torch; XGBoost probes and metric reports run in r3_probe.py subprocesses (in parallel).
Every stage writes into --work and is skipped when its output exists, so a rerun resumes.
Round 4: --plans name:hidden:steps[:layers[:d[:arch]]] (arch gru, or an r3_fm flat variant: causal, mlm_field);
--split group:K:F (users in K folds, fold F held out, all years) and rolling:T (fit year T-1 Jan-Oct, validate
Nov-Dec, test year T); the pretraining corpus is always restricted to events the split allows before validation.
"""
import argparse
import json
import math
import subprocess
import sys
import time
import types
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

V, EV, H = 6252, 17, 8
CUT = 25_331_040  # 2018-03-01 00:00 UTC in minutes: "recent" split, fit before / validate after (within the validation period)
DEV = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = True
try:
    import r3_fm
except ModuleNotFoundError:  # Colab: only r3_fm.py is copied; its path constants are unused here
    sys.modules["r3_common"] = types.SimpleNamespace(OUT=Path("/tmp"))
    sys.modules["tabformer"] = types.SimpleNamespace(DATA=Path("/tmp"), SEED=42)
    import r3_fm
A, JOBS = None, []


def log(msg, **kw):
    line = json.dumps({"t": time.strftime("%H:%M:%S"), "msg": msg, **kw}, default=float)
    print(line, flush=True)
    with open(A.work / "progress.log", "a") as f:
        f.write(line + "\n")


def ap(y, s):
    """Average precision (no-ties form of sklearn's), for early stopping inside the torch process."""
    yy = y[np.argsort(-s, kind="stable")]
    hits = np.cumsum(yy)
    return float((hits / np.arange(1, len(yy) + 1))[yy == 1].sum() / max(1, yy.sum()))


def spawn(mode, tag):
    cmd = [sys.executable, str(Path(__file__).with_name("r3_probe.py")), mode, tag, "--data", str(A.data), "--work", str(A.work)]
    JOBS.append(subprocess.Popen(cmd + (["--quick"] if A.quick else []), stdout=open(A.work / f"{mode}_{tag}.out", "w"), stderr=subprocess.STDOUT))


# ---------------------------------------------------------------- model (same parameter names as r3_fm.GRU)
class GRU(nn.Module):
    def __init__(self, hid=512, layers=2, d=256):
        super().__init__()
        self.out_dim = hid
        self.tok = nn.Embedding(V, d)
        self.rnn = nn.GRU(d, hid, num_layers=layers, batch_first=True)
        self.proj = nn.Linear(hid, d)
        self.field = nn.Embedding(12, d)
        self.head = nn.Linear(d, V, bias=False)

    def next_event_logits(self, ev):  # (B,N,12) -> (B,N,12,V)
        h, _ = self.rnn(self.tok(ev).sum(2))
        return self.head(self.proj(h)[:, :, None] + self.field.weight[None, None])

    def pretrain_loss(self, ev, gen=None):
        return F.cross_entropy(self.next_event_logits(ev)[:, :-1].reshape(-1, V), ev[:, 1:].reshape(-1))

    def embed(self, ev, lengths):  # left-aligned sequences, packed: same state as running the valid events only
        x = nn.utils.rnn.pack_padded_sequence(self.tok(ev).sum(2), lengths, batch_first=True, enforce_sorted=False)
        return self.rnn(x)[1][-1]


class FM(nn.Module):
    """r3_fm flat transformer (Llama-like causal decoder or field-masked encoder) behind the GRU interface."""

    def __init__(self, variant, d=256, layers=4):
        super().__init__()
        self.c = r3_fm.config(variant)
        self.c.update(d=d, layers=self.c["layers"][:1] * layers, ffn=int(d * 2.75))
        self.net, self.out_dim = r3_fm.Flat(self.c), d

    def pretrain_loss(self, ev, gen=None):
        b, n, _ = ev.shape
        valid = torch.ones(b, n, dtype=torch.bool, device=ev.device)
        return r3_fm.loss_fn(self.net, self.c, ev, torch.zeros(b, n, dtype=torch.long, device=ev.device), valid,
                             gen if gen is not None else torch.Generator())

    def embed(self, ev, lengths):  # left-aligned -> right-aligned, so the payment sits just before EOS
        b, n, _ = ev.shape
        L = lengths.to(ev.device)[:, None]
        j = torch.arange(n, device=ev.device)[None]
        valid = j >= n - L
        ev = ev.gather(1, ((j - (n - L)) % n)[..., None].expand(-1, -1, 12))
        return self.net.embed(ev, torch.zeros(b, n, dtype=torch.long, device=ev.device), valid)


def build(spec):
    return GRU(spec["hid"], spec["layers"], spec["d"]) if spec["arch"] == "gru" else FM(spec["arch"], spec["d"], spec["layers"])


class FraudNet(nn.Module):
    def __init__(self, enc):
        super().__init__()
        self.enc = enc
        self.cls = nn.Sequential(nn.Dropout(.2), nn.Linear(2 * enc.out_dim, 256), nn.GELU(), nn.Dropout(.2), nn.Linear(256, 1))

    def forward(self, eu, lu, em, lm):
        return self.cls(torch.cat([self.enc.embed(eu, lu), self.enc.embed(em, lm)], 1)).squeeze(1)


# ---------------------------------------------------------------- data
class Data:
    def __init__(self, path):
        z = np.load(path)
        self.tokens = z["tokens"]
        self.minute, fraud = z["minute"].astype(np.int64), z["fraud"]
        self.train_end, self.test_start = int(z["train_end"]), int(z["test_start"])
        self.groups = {"user": z["user"].astype(np.int64), "merchant": z["merchant"].astype(np.int64)}
        self.ids = {"train": z["btrain_id"].astype(np.int64), "val": z["bval_id"].astype(np.int64),
                    "test": np.r_[z["test_id"], z["ext_id"]].astype(np.int64)}
        if A.quick:
            rng = np.random.default_rng(0)
            self.ids = {k: np.sort(rng.choice(v, 40_000, replace=False)) if k != "test" else v[:60_000] for k, v in self.ids.items()}
        self.fit_end = self.train_end
        minute, user = self.minute, self.groups["user"]
        if A.split.startswith(("group", "rolling", "window")):
            self.ids = self.entity_or_rolling_split(fraud)
        elif A.split == "recent":  # more and more recent labelled rows: + every validation-period row before CUT
            vp = np.flatnonzero((self.minute >= self.train_end) & (self.minute < self.test_start))
            old = self.ids["train"]
            if A.old_frac < 1:  # the 1M old rows carry 24.9k enriched frauds vs ~600 recent ones: down-weight them
                old = np.sort(np.random.default_rng(42).choice(old, int(A.old_frac * len(old)), replace=False))
            self.ids["train"] = np.r_[old, vp[self.minute[vp] < CUT]]
            self.ids["val"] = vp[self.minute[vp] >= CUT]
            self.fit_end = CUT
        if not A.split.startswith(("group", "rolling", "window")):  # pretraining: events before the fit cutoff; its early stopping: validation period
            self.pre_mask, self.pre_val_mask = minute < self.fit_end, (minute >= self.fit_end) & (minute < self.test_start)
        for k, v in self.ids.items():
            np.save(A.work / f"ids_{k}.npy", v)
        self.y = {k: fraud[v].astype(int) for k, v in self.ids.items()}
        base = (self.minute - self.minute.min()).astype(np.uint64)
        shift = np.uint64(int(base.max()).bit_length())
        self.order = {}
        for g, key in self.groups.items():
            keys = (key.astype(np.uint64) << shift) | base
            o = np.argsort(keys, kind="stable")
            self.order[g] = (o, keys[o], keys)

    def entity_or_rolling_split(self, fraud):
        """group:K:F: users in K folds (fixed permutation), fold F = test (all its rows, all years); among the other users,
        every 10th is an inner-validation user. Fit = 1.5M rows of inner-train users, validation = 1M rows of
        inner-validation users. Pretraining corpus = inner-train users' events only (merchant streams too).
        rolling:T: fit = year T-1 Jan-Oct, validation = Nov-Dec of T-1, test = year T; pretraining = events before Nov T-1.
        window:T:M: as rolling:T, but fit = the M months before Nov 1 of T-1."""
        minute, user, rng = self.minute, self.groups["user"], np.random.default_rng(42)
        if A.split.startswith("group"):
            k, f = map(int, A.split.split(":")[1:])
            rank = np.empty(user.max() + 1, np.int64)
            users = np.unique(user)
            rank[rng.permutation(users)] = np.arange(len(users))
            r = rank[user]
            test, inner_val = r % k == f, (r % k != f) & ((r // k) % 10 == 0)
            inner_train = ~test & ~inner_val
            self.pre_mask, self.pre_val_mask = inner_train, inner_val
            pick = lambda m, n: np.sort(rng.choice(np.flatnonzero(m), min(n, int(m.sum())), replace=False))
            ids = {"train": pick(inner_train, 1_500_000), "val": pick(inner_val, 1_000_000), "test": np.flatnonzero(test)}
            assert not np.isin(user[ids["test"]], user[np.r_[ids["train"], ids["val"]]]).any()
        else:
            t = int(A.split.split(":")[1])
            ep = lambda y, mo: int(datetime(y, mo, 1, tzinfo=timezone.utc).timestamp() // 60)
            t0, cut, ts, te = ep(t - 1, 1), ep(t - 1, 11), ep(t, 1), ep(t + 1, 1)
            if A.split.startswith("window"):  # window:T:M: fit = the M months before Nov 1 of T-1 (same amount for every T)
                m0 = (t - 1) * 12 + 10 - int(A.split.split(":")[2])
                t0 = ep(m0 // 12, m0 % 12 + 1)
            self.pre_mask, self.pre_val_mask = minute < cut, (minute >= cut) & (minute < ts)
            ids = {"train": np.flatnonzero((minute >= t0) & (minute < cut)), "val": np.flatnonzero(self.pre_val_mask),
                   "test": np.flatnonzero((minute >= ts) & (minute < te))}
        if A.quick:
            ids = {k: np.sort(rng.choice(v, min(len(v), 40_000), replace=False)) for k, v in ids.items()}
        log("split", split=A.split, **{k: len(v) for k, v in ids.items()}, **{f"{k}_frauds": int(fraud[v].sum()) for k, v in ids.items()},
            pretrain_events=int(self.pre_mask.sum()))
        return ids

    def sequences(self, split, g):
        """(n, H+1) CSV rows, left-aligned: valid strictly-earlier events oldest first, then the payment; -1 = pad."""
        path = A.work / f"seq_{split}_{g}.npy"
        if path.exists():
            return np.load(path)
        q = self.ids[split]
        o, ordered, keys = self.order[g]
        end = np.searchsorted(ordered, keys[q], side="left")  # equal key = same minute: excluded
        pos = end[:, None] - np.arange(H, 0, -1)
        cand = o[np.maximum(pos, 0)]
        prior = np.where((pos >= 0) & (self.groups[g][cand] == self.groups[g][q, None]), cand, -1)
        nv = (prior >= 0).sum(1)
        full = np.concatenate([prior, q[:, None]], 1)
        cols = np.arange(H + 1)[None] + (H - nv)[:, None]
        rows = np.take_along_axis(full, np.minimum(cols, H), 1)
        rows[cols > H] = -1
        assert (rows[np.arange(len(q)), nv] == q).all()
        np.save(path, rows)
        return rows

    def batch(self, rows):
        ev = torch.from_numpy(self.tokens[np.maximum(rows, 0)].astype(np.int64))
        ev[torch.from_numpy(rows < 0)] = 0
        return ev.to(DEV), torch.from_numpy((rows >= 0).sum(1))

    def windows(self, mask):
        """Per group: (order restricted to the allowed events, window starts whose 17 events share a group).
        For a time-interval mask this equals the earlier [lo, hi) windows; for an entity mask, merchant streams
        are rebuilt from the allowed users' events only."""
        out = {}
        for g in self.groups:
            o = self.order[g][0]
            o = o[mask[o]]
            key = self.groups[g][o]
            out[g] = (o, np.flatnonzero(key[:-EV + 1] == key[EV - 1:]))
        return out

    def window_batch(self, starts, rng, size):
        idx = []
        for g in rng.choice(list(starts), size):
            o, st = starts[g]
            s = st[rng.integers(len(st))]
            idx.append(o[s:s + EV])
        return torch.from_numpy(self.tokens[np.stack(idx)].astype(np.int64)).to(DEV)


# ---------------------------------------------------------------- stages
def pretrain(D, name, spec, steps, bs, lr=1e-3):
    ckpt, done = A.work / f"pre_{name}.pt", A.work / f"pre_{name}_done.json"
    if done.exists():
        return
    torch.manual_seed(42)
    model = build(spec).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(.9, .95), weight_decay=.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 500) * .5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    state = {"step": 0, "best": 1e9, "bad": 0, "history": []}
    if ckpt.exists():
        c = torch.load(ckpt, map_location=DEV, weights_only=False)
        model.load_state_dict(c["model"]), opt.load_state_dict(c["opt"]), sched.load_state_dict(c["sched"])
        state = c["state"]
        log("pretrain resume", name=name, step=state["step"])
    train_w, val_w = D.windows(D.pre_mask), D.windows(D.pre_val_mask)
    vrng = np.random.default_rng(7)
    val_batches = [D.window_batch(val_w, vrng, 256) for _ in range(20)]
    rng = np.random.default_rng(42 + state["step"])
    gen = torch.Generator().manual_seed(42 + state["step"])  # masks of the masked-modeling variant
    every = max(10, steps // 40)
    t0, run = time.time(), []
    model.train()
    while state["step"] < steps:
        ev = D.window_batch(train_w, rng, bs)
        loss = model.pretrain_loss(ev, gen)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(), sched.step()
        run.append(loss.item())
        state["step"] += 1
        if state["step"] % every == 0 or state["step"] == steps:
            model.eval()
            with torch.no_grad():
                vgen = torch.Generator().manual_seed(7)
                vl = float(np.mean([model.pretrain_loss(b, vgen).item() for b in val_batches]))
            model.train()
            state["history"].append({"step": state["step"], "train_loss": float(np.mean(run)), "val_loss": vl, "min": round((time.time() - t0) / 60, 1)})
            run = []
            if vl < state["best"] - 1e-3:
                state["best"], state["bad"] = vl, 0
                torch.save(model.state_dict(), A.work / f"pre_{name}_best.pt")
            else:
                state["bad"] += 1
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "state": state}, ckpt)
            log("pretrain", name=name, **state["history"][-1], best=state["best"])
            if state["bad"] >= A.patience:
                log("pretrain early stop", name=name, step=state["step"])
                break
    done.write_text(json.dumps({"name": name, **spec, "params": sum(p.numel() for p in model.parameters()), "steps_run": state["step"], "batch": bs, "lr": lr,
                                "best_val_loss": state["best"], "history": state["history"]}, indent=1))


def embed_all(D, enc, tag):
    """Frozen embeddings for train/val/test, both streams (float16), then an XGBoost probe in a subprocess."""
    if A.no_probe or (A.work / f"result_probe_{tag}.json").exists():
        return
    for j in JOBS:  # disk: one tag of embeddings (~8 GB) at a time; the previous probe deletes its own
        j.wait()
    enc.eval()
    t0 = time.time()
    for split in ("train", "val", "test"):
        for g in ("user", "merchant"):
            path = A.work / f"emb_{tag}_{split}_{g}.npy"
            if path.exists():
                continue
            rows = D.sequences(split, g)
            z = np.zeros((len(rows), enc.out_dim), np.float16)
            with torch.no_grad():
                for s in range(0, len(rows), 4096):
                    z[s:s + 4096] = enc.embed(*D.batch(rows[s:s + 4096])).float().cpu().numpy()
            np.save(path, z)
    log("embedded", tag=tag, minutes=round((time.time() - t0) / 60, 1))
    spawn("probe", tag)


def scores(D, net, split, bs=4096):
    ru, rm = D.sequences(split, "user"), D.sequences(split, "merchant")
    out = np.zeros(len(ru), np.float32)
    net.eval()
    with torch.no_grad():
        for s in range(0, len(ru), bs):
            out[s:s + bs] = net(*D.batch(ru[s:s + bs]), *D.batch(rm[s:s + bs])).float().cpu().numpy()
    net.train()
    return out


def finetune(D, enc, tag, epochs, bs=1024):
    """End-to-end: encoder + classifier on the 1M train rows, BCE, early stopping on validation AP.
    Saves best weights, validation/test scores (metrics in an r3_probe.py report), then probes the tuned encoder."""
    best_path = A.work / f"ft_{tag}.pt"
    torch.manual_seed(A.seed)  # classifier init
    net = FraudNet(enc).to(DEV)
    if not (A.work / f"history_{tag}.json").exists():
        t0 = time.time()
        torch.manual_seed(A.seed)
        # gentle: the 1991-2016 train rows are memorised within ~1 epoch at lr 1e-4 (validation AP peaks then falls)
        opt = torch.optim.AdamW([{"params": net.enc.parameters(), "lr": 2e-5}, {"params": net.cls.parameters(), "lr": 5e-4}], weight_decay=.05)
        ru, rm = D.sequences("train", "user"), D.sequences("train", "merchant")
        y = torch.tensor(D.y["train"], dtype=torch.float32)
        rng = np.random.default_rng(A.seed)
        per_epoch = len(ru) // bs
        every = max(20, per_epoch // 8)
        best, bad, history, step, run = -1.0, 0, [], 0, []
        net.train()
        for _ in range(epochs):
            perm = rng.permutation(len(ru))
            for b in range(per_epoch):
                i = np.sort(perm[b * bs:(b + 1) * bs])
                loss = F.binary_cross_entropy_with_logits(net(*D.batch(ru[i]), *D.batch(rm[i])), y[i].to(DEV))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                run.append(loss.item())
                step += 1
                if step % every == 0:
                    sv = scores(D, net, "val").astype(np.float64)
                    v = ap(D.y["val"], sv)
                    history.append({"step": step, "epoch": round(step / per_epoch, 2), "train_loss": float(np.mean(run)),
                                    "val_loss": float(np.mean(np.logaddexp(0, sv) - D.y["val"] * sv)), "val_ap": v,
                                    "min": round((time.time() - t0) / 60, 1)})
                    run = []
                    log("finetune", tag=tag, **history[-1])
                    if v > best:
                        best, bad = v, 0
                        torch.save(net.state_dict(), best_path)
                    else:
                        bad += 1
                    if bad >= A.patience:
                        break
            if bad >= A.patience:
                break
        net.load_state_dict(torch.load(best_path, map_location=DEV))
        for split in ("val", "test"):
            np.save(A.work / f"scores_{tag}_{split}.npy", scores(D, net, split))
        (A.work / f"history_{tag}.json").write_text(json.dumps(history, indent=1))
        spawn("report", tag)
    else:
        net.load_state_dict(torch.load(best_path, map_location=DEV))
    embed_all(D, net.enc, f"{tag}_enc")


def load_encoder(path, spec):
    enc = build(spec).to(DEV)
    enc.load_state_dict(torch.load(path, map_location=DEV))
    return enc


def main():
    global A, H
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--baseline", type=Path, help="optional reference GRU checkpoint (1,200 steps)")
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--plans", default="h512:512:12000", help="name:hidden:steps,... pretrained, probed and fine-tuned in order")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--split", default="classic", help="classic | recent | group:K:F | rolling:T | window:T:M")
    p.add_argument("--old-frac", type=float, default=1.0, help="recent split: fraction of the 1M old train rows kept")
    p.add_argument("--seed", type=int, default=42, help="fine-tuning seed (classifier init and batch order)")
    p.add_argument("--hist", type=int, default=8, help="earlier events per stream")
    p.add_argument("--no-baseline", action="store_true", help="skip the stages on the 1 200-step baseline encoder")
    p.add_argument("--quick", action="store_true", help="tiny dry run")
    p.add_argument("--no-probe", action="store_true", help="skip frozen-embedding XGBoost probes")
    A = p.parse_args()
    if not A.no_baseline and A.baseline is None:
        p.error("--baseline is required unless --no-baseline is set")
    H = A.hist
    A.work.mkdir(parents=True, exist_ok=True)
    epochs = 1 if A.quick else A.epochs
    D = Data(A.data)
    log("data ready", device=DEV, split=A.split, **{k: len(v) for k, v in D.ids.items()}, **{f"{k}_frauds": int(v.sum()) for k, v in D.y.items()})
    # 1. reference encoder (Mac, 1 200 steps): retuned probe, then end-to-end fine-tuning
    if not A.no_baseline:
        ref = {"hid": 512, "layers": 2, "d": 256, "arch": "gru"}
        embed_all(D, load_encoder(A.baseline, ref), "baseline")
        finetune(D, load_encoder(A.baseline, ref), "ft2_baseline", epochs)
    # 2. long pretraining per plan (same architecture, then larger), probe, end-to-end fine-tuning
    for plan in filter(None, A.plans.split(",")):
        name, hid, steps, *shape = plan.split(":")
        layers, d, arch = shape + ["2", "256", "gru"][len(shape):]
        spec = {"hid": int(hid), "layers": int(layers), "d": int(d), "arch": arch}
        steps = 30 if A.quick else int(steps)
        pretrain(D, name, spec, steps, A.batch)
        embed_all(D, load_encoder(A.work / f"pre_{name}_best.pt", spec), f"pre_{name}")
        finetune(D, load_encoder(A.work / f"pre_{name}_best.pt", spec), f"ft2_pre_{name}", epochs)
    for j in JOBS:
        if j.wait():
            raise SystemExit("A scoring subprocess failed; see report/probe logs in --work")
    log("ALL_DONE")


if __name__ == "__main__":
    main()
