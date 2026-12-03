"""Fine-tuning Timestral (mistralai/Timestral-5M) on IBM TabFormer card transactions, leakage-aware.

Each card is a multivariate event-indexed series with 7 variates per transaction: signed log amount, log minutes
since the card's previous transaction, hour of day, online, first visit to the merchant, first visit to the city,
error. A query transaction sees only strictly earlier events of its card (up to C = 256).

F1 forecast (self-supervised, label-free): predict the next transaction's 21 quantiles per variate from the
context; train with the pinball loss in Timestral's own normalised space (asinh of the anchor-patch affine
transform). Fraud score = mean pinball loss of the real transaction (how surprising it is).
  zero-shot | head (output head only) | lora (rank 8 on attention and MLP) | full | l2sp (full + L2 to the
  pretrained weights) | leak (full, but training windows drawn from every period, the test period included).
  Point-in-time variants train on events before 2017-05-14 and early-stop on validation-period forecasts.
F2 classify (supervised): Timestral as a backbone; the forecast-query hidden state after the context that ends with
the payment, per variate, concatenated, then an MLP head; BCE; "recent" protocol of r3_colab_train.py
(fit before 2018-03-01 with 5 % of the 1991-2016 rows, validate 2018-03..10).
  head (frozen backbone, i.e. probing) | lora | full | l2sp.
Test: ibm_test (100k) then ibm_extension (2.44M in all), same order and ids as the earlier results.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from timestral import model as tmodel
from timestral.layers import TwoStreamMask
from timestral.loading import load_model

DEV = "cuda" if torch.cuda.is_available() else "cpu"  # not mps: the Timestral scaler computes in float64
torch.backends.cuda.matmul.allow_tf32 = True
C, NV = 256, 7
CUT = 25_331_040  # 2018-03-01 UTC (recent protocol)
A = None


def log(msg, **kw):
    line = json.dumps({"t": time.strftime("%H:%M:%S"), "msg": msg, **kw}, default=float)
    print(line, flush=True)
    with open(A.work / "progress.log", "a") as f:
        f.write(line + "\n")


def ap(y, s):
    yy = y[np.argsort(-s, kind="stable")]
    hits = np.cumsum(yy)
    return float((hits / np.arange(1, len(yy) + 1))[yy == 1].sum() / max(1, yy.sum()))


def metrics(y, s):
    k = len(y) // 1000
    return {"ap": ap(y, s), "fraud_caught": int(y[np.argsort(-s, kind="stable")[:k]].sum()), "fraud_total": int(y.sum())}


# ---------------------------------------------------------------- data
class Data:
    def __init__(self, events, numeric):
        z, u = np.load(events), np.load(numeric)
        self.minute, self.fraud = z["minute"].astype(np.int64), z["fraud"]
        self.train_end, self.test_start = int(z["train_end"]), int(z["test_start"])
        card = z["user"].astype(np.int64) * 16 + z["card"].astype(np.int64)
        base = (self.minute - self.minute.min()).astype(np.uint64)
        keys = (card.astype(np.uint64) << np.uint64(int(base.max()).bit_length())) | base
        self.order = np.argsort(keys, kind="stable")
        self.keys, self.sorted_keys, self.card = keys, keys[self.order], card
        o, m = self.order, self.minute[self.order]
        amt = u["amount"][o]
        gap = np.r_[np.nan, np.diff(m).astype(np.float32)]
        gap[np.r_[True, card[o][1:] != card[o][:-1]]] = np.nan  # first event of a card: unknown gap
        self.x = np.stack([np.sign(amt) * np.log1p(np.abs(amt)), np.log1p(gap), (m % 1440) / 60.0,
                           u["online"][o], u["newm"][o], u["newc"][o], u["error"][o]], 1).astype(np.float32)
        self.ids = {"test": np.r_[z["test_id"], z["ext_id"]].astype(np.int64)}
        if A.task == "classify":
            vp = np.flatnonzero((self.minute >= self.train_end) & (self.minute < self.test_start))
            old = np.sort(np.random.default_rng(42).choice(z["btrain_id"], int(.05 * len(z["btrain_id"])), replace=False))
            self.ids["train"], self.ids["val"] = np.r_[old, vp[self.minute[vp] < CUT]].astype(np.int64), vp[self.minute[vp] >= CUT]
        if A.quick:
            rng = np.random.default_rng(0)
            self.ids = {k: (v[:20_000] if k == "test" else np.sort(rng.choice(v, 20_000, replace=False))) for k, v in self.ids.items()}
        self.y = {k: self.fraud[v].astype(int) for k, v in self.ids.items()}

    def windows(self, rows, with_target):
        """(n, C) positions in the sorted event array, -1 = padding; strictly earlier events of the same card,
        then the event itself as the last step when with_target (classification) else not (forecasting)."""
        end = np.searchsorted(self.sorted_keys, self.keys[rows], side="left")  # first event of the same card-minute
        n_ctx = C - 1 if with_target else C
        pos = end[:, None] - np.arange(n_ctx, 0, -1)
        start = np.searchsorted(self.sorted_keys, (self.card[rows].astype(np.uint64) << np.uint64(int((self.minute - self.minute.min()).max()).bit_length())))
        pos = np.where(pos >= start[:, None], pos, -1)
        if with_target:
            pos = np.concatenate([pos, self.order_inv_keys()[rows][:, None]], 1)
        return pos

    def order_inv_keys(self):
        if not hasattr(self, "_inv"):
            self._inv = np.empty_like(self.order)
            self._inv[self.order] = np.arange(len(self.order))
        return self._inv

    def batch(self, pos):
        """(n, C) positions -> packed rows (n*NV, C) values, observed mask, group ids (one group per sample)."""
        v = self.x[np.maximum(pos, 0)]  # (n, C, NV)
        obs = (pos >= 0)[..., None] & ~np.isnan(v)
        v = np.where(obs, v, 0.0)
        n = len(pos)
        to = lambda a: torch.from_numpy(np.ascontiguousarray(a.transpose(0, 2, 1).reshape(n * NV, -1)))
        return to(v.astype(np.float32)).to(DEV), to(obs).to(DEV), torch.arange(n, device=DEV).repeat_interleave(NV)


# ---------------------------------------------------------------- model pieces
def hidden(m, inputs, observed, gids):
    """Forecast-query token hidden state after the context: (R, D). Mirrors TimestralModel._predict_context_only."""
    c, ps = m.config, m.config.patch_size
    rows, t = inputs.shape
    ll = t // ps
    scaled, loc, scale = m.scale(inputs, observed)
    x_enc, x_dec = m.representation(scaled, observed), m.representation.forecast_tokens(rows, 1)
    obs_pp = observed.unflatten(-1, (ll, ps)).any(dim=-1)
    kv = tmodel.compute_enc_key_validity(obs_pp, c.attend_missing_patches)
    tmask = tmodel.build_forecast_time_mask(ll, 1, kv, inputs.device)
    vmask = tmodel.build_two_stream_variate_mask(gids, kv, 1)
    uid, inv = torch.unique(gids, return_inverse=True)
    pos = tmodel.build_forecast_positions(ll, 1, tmodel.group_first_observed_patch(obs_pp, inv, uid.numel())[inv])
    mask = TwoStreamMask(mask=tmask, enc_len=ll) if c.split_context_horizon_attn else tmask
    h = m.transformer(torch.cat([x_enc, x_dec], 1), mask, vmask, pos)
    return h[:, ll, :], loc[:, -ps], scale[:, -ps]  # anchor = first step of the last context patch


def next_quantiles(m, inputs, observed, gids):
    """Normalised quantiles (R, Q) of the next step, plus the anchor loc/scale to normalise the target."""
    h, loc, scale = hidden(m, inputs, observed, gids)
    return m.head(h[:, None, :])[:, 0, :], loc, scale


def pinball(q, y, levels):
    d = y[:, None] - q
    return torch.maximum(levels * d, (levels - 1) * d).mean(-1)


class LoRA(nn.Module):
    def __init__(self, base, r=8, alpha=16):
        super().__init__()
        self.base, self.s = base, alpha / r
        self.a = nn.Parameter(torch.randn(r, base.in_features, device=base.weight.device) / math.sqrt(base.in_features))
        self.b = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))

    def forward(self, x):
        return self.base(x) + (x @ self.a.T @ self.b.T) * self.s


def prepare(m, variant):
    """Trainable parameters per variant; LoRA adapters replace attention/MLP projections in place."""
    for p in m.parameters():
        p.requires_grad_(variant in ("full", "l2sp", "leak"))
    if variant == "head":
        for p in m.head.parameters():
            p.requires_grad_(True)
    if variant == "lora":
        for blk in m.transformer.modules():
            for name in ("wQKV", "wO", "w12", "w3"):
                lin = getattr(blk, name, None)
                if isinstance(lin, nn.Linear):
                    setattr(blk, name, LoRA(lin))
        for p in m.head.parameters():
            p.requires_grad_(True)
    return [p for p in m.parameters() if p.requires_grad]


# ---------------------------------------------------------------- F1 forecasting
def forecast_eval(m, D, rows, bs=64):  # variate attention is dense over all rows of a batch: cost per event ~ bs
    """Per-event mean normalised pinball loss over observed target variates (surprise), and per-variate losses."""
    levels = torch.tensor(m.config.quantile_knots, device=DEV)
    out = np.zeros((len(rows), NV), np.float32)
    m.eval()
    with torch.no_grad():
        for s in range(0, len(rows), bs):
            r = rows[s:s + bs]
            inp, obs, g = D.batch(D.windows(r, False))
            q, loc, scale = next_quantiles(m, inp, obs, g)
            tgt = torch.from_numpy(np.nan_to_num(D.x[D.order_inv_keys()[r]].reshape(-1))).to(DEV)
            yn = torch.asinh((tgt - loc) / scale)
            out[s:s + bs] = pinball(q, yn, levels).reshape(len(r), NV).float().cpu().numpy()
    return out


def run_forecast(D, variant):
    path = A.work / f"f1_{variant}.json"
    if path.exists():
        return
    m = load_model("mistralai/Timestral-5M", device=DEV, revision="bdd20cfc15a3fea0e4cb5ccef37f8d3ca7aa335f")
    rng = np.random.default_rng(42)
    t0, hist = time.time(), []
    if variant != "zero_shot":
        params = prepare(m, variant)
        ref = [p.detach().clone() for p in params] if variant == "l2sp" else None
        opt = torch.optim.AdamW(params, lr=A.lr, weight_decay=0.0)
        pool = np.flatnonzero(D.minute < D.train_end) if variant != "leak" else np.arange(len(D.minute))
        val = np.sort(rng.choice(np.flatnonzero((D.minute >= D.train_end) & (D.minute < D.test_start)), 4_000 if A.quick else 10_000, replace=False))
        levels = torch.tensor(m.config.quantile_knots, device=DEV)
        best, bad, every = 1e9, 0, max(20, A.steps // 30)
        state = None
        for step in range(1, (30 if A.quick else A.steps) + 1):
            m.train()
            r = rng.choice(pool, A.batch)
            inp, obs, g = D.batch(D.windows(r, False))
            q, loc, scale = next_quantiles(m, inp, obs, g)
            tgt = torch.from_numpy(D.x[D.order_inv_keys()[r]].reshape(-1)).to(DEV)
            ok = torch.isfinite(tgt)
            yn = torch.asinh((torch.nan_to_num(tgt) - loc) / scale)
            loss = pinball(q, yn, levels)[ok].mean()
            if ref is not None:
                loss = loss + A.l2sp * sum(((p - p0) ** 2).sum() for p, p0 in zip(params, ref))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            if step % every == 0:
                vl = float(forecast_eval(m, D, val).mean())
                hist.append({"step": step, "train_loss": float(loss), "val_loss": vl, "min": round((time.time() - t0) / 60, 1)})
                log("f1", variant=variant, **hist[-1])
                if vl < best - 1e-4:
                    best, bad, state = vl, 0, {k: v.detach().clone() for k, v in m.state_dict().items()}
                else:
                    bad += 1
                if bad >= A.patience and variant != "leak":
                    break
        if state is not None and variant != "leak":
            m.load_state_dict(state)
    te = D.ids["test"][:100_000]  # shortcut: surprise scored on test100k only (T4 ~1k events/s), extend if it is competitive
    rng_eval = np.random.default_rng(7)
    fc = np.sort(rng_eval.choice(np.flatnonzero(D.minute >= D.test_start), 5_000 if A.quick else 100_000, replace=False))
    per = forecast_eval(m, D, fc)
    loss = forecast_eval(m, D, te)
    score = loss.mean(1)
    y = D.y["test"][:100_000]
    r = {"variant": variant, "history": hist, "test_forecast_pinball": {"mean": float(per.mean()), "per_variate": per.mean(0).tolist()},
         "fraud_surprise": {"test100k": metrics(y, score)},
         "fraud_best_single_variate": {f"v{i}": metrics(y, loss[:, i])["ap"] for i in range(NV)},
         "trainable_params": int(sum(p.numel() for p in m.parameters() if p.requires_grad)), "minutes": round((time.time() - t0) / 60, 1)}
    np.save(A.work / f"f1_{variant}_test_losses.npy", loss)
    path.write_text(json.dumps(r, indent=1))
    log("RESULT", task="forecast", variant=variant, test_pinball=r["test_forecast_pinball"]["mean"],
        ap100k=r["fraud_surprise"]["test100k"]["ap"])


# ---------------------------------------------------------------- F2 classification
class Classifier(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        d = m.config.d_model
        self.cls = nn.Sequential(nn.Dropout(.2), nn.Linear(NV * d, 256), nn.GELU(), nn.Dropout(.2), nn.Linear(256, 1))

    def forward(self, inp, obs, g):
        h, _, _ = hidden(self.m, inp, obs, g)
        return self.cls(h.reshape(-1, NV * h.shape[-1])).squeeze(1)


def scores(D, net, rows, bs=64):
    out = np.zeros(len(rows), np.float32)
    net.eval()
    with torch.no_grad():
        for s in range(0, len(rows), bs):
            out[s:s + bs] = net(*D.batch(D.windows(rows[s:s + bs], True))).float().cpu().numpy()
    return out


def run_classify(D, variant):
    path = A.work / f"f2_{variant}.json"
    if path.exists():
        return
    torch.manual_seed(42)
    m = load_model("mistralai/Timestral-5M", device=DEV, revision="bdd20cfc15a3fea0e4cb5ccef37f8d3ca7aa335f")
    params_b = prepare(m, {"head": "frozen"}.get(variant, variant))
    net = Classifier(m).to(DEV)
    ref = [p.detach().clone() for p in params_b] if variant == "l2sp" else None
    opt = torch.optim.AdamW([{"params": params_b, "lr": A.lr}, {"params": net.cls.parameters(), "lr": 5e-4}], weight_decay=.01)
    tr, y = D.ids["train"], torch.tensor(D.y["train"], dtype=torch.float32)
    rng = np.random.default_rng(42)
    per_epoch = max(1, len(tr) // A.batch)
    every = max(20, per_epoch // 8)
    best, bad, hist, step, run, t0 = -1.0, 0, [], 0, [], time.time()
    vi = np.sort(np.random.default_rng(1).choice(len(D.ids["val"]), min(200_000, len(D.ids["val"])), replace=False))
    vrows, vy = D.ids["val"][vi], D.y["val"][vi]  # fixed validation subsample for early stopping; full val at the end
    for _ in range(1 if A.quick else A.epochs):
        perm = rng.permutation(len(tr))
        for b in range(per_epoch):
            i = np.sort(perm[b * A.batch:(b + 1) * A.batch])
            net.train()
            loss = F.binary_cross_entropy_with_logits(net(*D.batch(D.windows(tr[i], True))), y[i].to(DEV))
            if ref is not None:
                loss = loss + A.l2sp * sum(((p - p0) ** 2).sum() for p, p0 in zip(params_b, ref))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
            opt.step()
            run.append(loss.item())
            step += 1
            if step % every == 0:
                sv = scores(D, net, vrows).astype(np.float64)
                v = ap(vy, sv)
                hist.append({"step": step, "epoch": round(step / per_epoch, 2), "train_loss": float(np.mean(run)),
                             "val_loss": float(np.mean(np.logaddexp(0, sv) - vy * sv)), "val_ap": v, "min": round((time.time() - t0) / 60, 1)})
                run = []
                log("f2", variant=variant, **hist[-1])
                if v > best:
                    best, bad = v, 0
                    torch.save(net.state_dict(), A.work / f"f2_{variant}.pt")
                else:
                    bad += 1
                if bad >= A.patience:
                    break
        if bad >= A.patience:
            break
    net.load_state_dict(torch.load(A.work / f"f2_{variant}.pt", map_location=DEV))
    sv, st = scores(D, net, D.ids["val"]), scores(D, net, D.ids["test"])
    np.save(A.work / f"f2_{variant}_scores_val.npy", sv), np.save(A.work / f"f2_{variant}_scores_test.npy", st)
    yt = D.y["test"]
    r = {"variant": variant, "history": hist, "val": metrics(D.y["val"], sv), "test100k": metrics(yt[:100_000], st[:100_000]),
         "test_full": metrics(yt, st), "trainable_params": int(sum(p.numel() for p in net.parameters() if p.requires_grad)),
         "minutes": round((time.time() - t0) / 60, 1)}
    path.write_text(json.dumps(r, indent=1))
    log("RESULT", task="classify", variant=variant, val=r["val"]["ap"], ap100k=r["test100k"]["ap"], ap_full=r["test_full"]["ap"],
        top100=r["test100k"]["fraud_caught"], top2442=r["test_full"]["fraud_caught"])


def self_check(D):
    """hidden() + head must reproduce TimestralModel.predict_block (normalised then denormalised)."""
    m = load_model("mistralai/Timestral-5M", device=DEV, revision="bdd20cfc15a3fea0e4cb5ccef37f8d3ca7aa335f")
    r = D.ids["test"][:64]
    assert np.array_equal(D.order[D.windows(r, True)[:, -1]], r)  # classification window ends with the payment itself
    inp, obs, g = D.batch(D.windows(r, False))
    with torch.no_grad():
        q, loc, scale = next_quantiles(m, inp, obs, g)
        ref = m.predict_block(inp, obs, g, 1)[:, 0, :]
        mine = torch.sinh(q) * scale[:, None] + loc[:, None]
    assert torch.allclose(mine, ref, rtol=1e-3, atol=1e-3), float((mine - ref).abs().max())
    log("self-check ok", max_abs_diff=float((mine - ref).abs().max()))


def main():
    global A
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("forecast", "classify"))
    p.add_argument("--variants", default="zero_shot,head,lora,full,l2sp,leak")
    p.add_argument("--events", type=Path, default=Path("data/colab/ibm_events.npz"))
    p.add_argument("--numeric", type=Path, default=Path("data/colab/ibm_numeric.npz"))
    p.add_argument("--work", type=Path, default=Path("results/timestral"))
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--l2sp", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--quick", action="store_true")
    A = p.parse_args()
    A.work.mkdir(parents=True, exist_ok=True)
    D = Data(A.events, A.numeric)
    log("data ready", device=DEV, task=A.task, **{k: len(v) for k, v in D.ids.items()})
    self_check(D)
    for v in A.variants.split(","):
        (run_forecast if A.task == "forecast" else run_classify)(D, v)
    log("ALL_DONE", task=A.task)


if __name__ == "__main__":
    main()
