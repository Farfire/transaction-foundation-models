"""Small transaction foundation models with one switch at a time (P1, P5, P6, P7).

Common: NVIDIA 12-field vocabulary (+1 MASK token), d=256, 4 blocks, windows of 17 consecutive events drawn 50/50
from client and merchant streams before 2017-05-14, batch 64, AdamW, same number of steps for every variant.

Variants (name: what changes vs `causal`):
  causal       Llama-like flat decoder, next-token prediction (RMSNorm, RoPE theta 5e5, GQA 4/2, SwiGLU)
  typed        + field-type embedding added to each token (PRAGMA key+value sum)
  mlm_field    bidirectional, 15 % token masking only
  mlm_event    bidirectional, 10 % whole-event masking only
  pragma_mask  typed + 15 % token / 10 % event / 10 % key masking (PRAGMA rates)
  pragma_time  pragma_mask + relative time: 8*ln(1+dt/8) minutes since previous event, sin/cos calendar MLP
  pragma_hier  pragma_time + hierarchy: 2-layer event encoder ([EVT]) then 2-layer history encoder ([USR])
  gru          event-level 2-layer GRU (CoLES family), next-event 12-field prediction, ~same parameters
  coles        same GRU, CoLES contrastive objective: two random 17-event crops of a 34-event window of the same
               client/merchant are positives, InfoNCE (tau 0.1) against the other entities of the batch
  gemma_local  causal with Gemma-4 local/global interleave: 3 sliding-window (26 tokens, RoPE 1e4) : 1 global (RoPE 1e6)
  lfm_conv     causal with LFM2 gated short convolutions (k=3) in blocks 1-2, GQA attention in blocks 3-4
"""
import argparse
import json
import math
from time import perf_counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from r3_common import OUT
from tabformer import DATA, SEED

V, MASK, PAD, BOS, EOS, SEP = 6252, 6251, 0, 1, 2, 3
EV = 17
CKPT = DATA / "r3_fm"
RES = OUT / "fm"
VARIANTS = {
    "causal": dict(),
    "typed": dict(typed=True),
    "mlm_field": dict(objective="mlm", mask=(.15, 0, 0)),
    "mlm_event": dict(objective="mlm", mask=(0, .10, 0)),
    "pragma_mask": dict(objective="mlm", typed=True, mask=(.15, .10, .10)),
    "pragma_time": dict(objective="mlm", typed=True, mask=(.15, .10, .10), time=True),
    "pragma_hier": dict(objective="mlm", typed=True, mask=(.15, .10, .10), time=True, arch="hier"),
    "gru": dict(arch="gru"),
    "coles": dict(arch="gru", objective="coles"),
    "gru_s1": dict(arch="gru"),  # same as gru, pretraining seed 43
    "gemma_local": dict(layers=("local", "local", "local", "attn")),
    "lfm_conv": dict(layers=("conv", "conv", "attn", "attn")),
}


def config(name):
    c = dict(objective="causal", typed=False, time=False, arch="flat", layers=("attn",) * 4, mask=(0, 0, 0),
             d=256, heads=4, kv=2, ffn=704, window=26)
    c.update(VARIANTS[name])
    return c


# ---------------------------------------------------------------- blocks
class RMS(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * self.w


def rope(x, theta):
    t = x.shape[-2]
    half = x.shape[-1] // 2
    freq = theta ** (-torch.arange(half, device=x.device, dtype=torch.float32) / half)
    ang = torch.arange(t, device=x.device, dtype=torch.float32)[:, None] * freq[None]
    cos, sin = ang.cos(), ang.sin()
    a, b = x[..., :half], x[..., half:]
    return torch.cat([a * cos - b * sin, a * sin + b * cos], -1)


class Attn(nn.Module):
    def __init__(self, c, kind):
        super().__init__()
        d, self.h, self.kv = c["d"], c["heads"], c["kv"]
        self.hd = d // self.h
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, self.kv * self.hd, bias=False)
        self.v = nn.Linear(d, self.kv * self.hd, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.kind, self.window, self.causal = kind, c["window"], c["objective"] == "causal"
        gemma = any(k == "local" for k in c["layers"])
        self.theta = (1e4 if kind == "local" else 1e6) if gemma else 5e5

    def forward(self, x, pad):
        b, t, _ = x.shape
        q = self.q(x).view(b, t, self.h, self.hd).transpose(1, 2)
        k = self.k(x).view(b, t, self.kv, self.hd).transpose(1, 2)
        v = self.v(x).view(b, t, self.kv, self.hd).transpose(1, 2)
        q, k = rope(q, self.theta), rope(k, self.theta)
        k, v = (z.repeat_interleave(self.h // self.kv, 1) for z in (k, v))
        i = torch.arange(t, device=x.device)
        allow = torch.ones(t, t, dtype=torch.bool, device=x.device)
        if self.causal:
            allow &= i[None] <= i[:, None]
        if self.kind == "local":
            allow &= (i[:, None] - i[None]).abs() < self.window
        allow = allow[None, None] & ~pad[:, None, None, :]
        allow |= torch.eye(t, dtype=torch.bool, device=x.device)[None, None]  # padded queries attend to themselves
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=allow)
        return self.o(y.transpose(1, 2).reshape(b, t, -1))


class Conv(nn.Module):
    """LFM2 gated short convolution: (B, C, h) = W x ; y = B*h ; z = depthwise_conv_k(y) ; out = W_o (C*z)."""

    def __init__(self, c):
        super().__init__()
        d = c["d"]
        self.inp = nn.Linear(d, 3 * d, bias=False)
        self.conv = nn.Conv1d(d, d, 3, groups=d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.causal = c["objective"] == "causal"

    def forward(self, x, pad):
        b_, c_, h = self.inp(x).chunk(3, -1)
        y = (b_ * h).masked_fill(pad[..., None], 0).transpose(1, 2)
        y = F.pad(y, (2, 0) if self.causal else (1, 1))
        return self.out(c_ * self.conv(y).transpose(1, 2))


class Block(nn.Module):
    def __init__(self, c, kind):
        super().__init__()
        self.n1, self.n2 = RMS(c["d"]), RMS(c["d"])
        self.mix = Conv(c) if kind == "conv" else Attn(c, kind)
        self.gate = nn.Linear(c["d"], c["ffn"], bias=False)
        self.up = nn.Linear(c["d"], c["ffn"], bias=False)
        self.down = nn.Linear(c["ffn"], c["d"], bias=False)

    def forward(self, x, pad):
        x = x + self.mix(self.n1(x), pad)
        h = self.n2(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))


# ---------------------------------------------------------------- models
def time_features(minutes, valid):
    """minutes (B,N) absolute; returns (B,N,5): soft-log gap to previous valid event and calendar sin/cos."""
    gap = torch.zeros_like(minutes, dtype=torch.float32)
    gap[:, 1:] = (minutes[:, 1:] - minutes[:, :-1]).clamp(min=0).float()
    gap[:, 1:] = torch.where(valid[:, :-1], gap[:, 1:], torch.zeros_like(gap[:, 1:]))
    soft = 8 * torch.log1p(gap / 8) / 20
    day = (minutes % 1440).float() / 1440 * 2 * math.pi
    week = ((minutes // 1440 + 3) % 7).float() / 7 * 2 * math.pi
    return torch.stack([soft, day.sin(), day.cos(), week.sin(), week.cos()], -1)


class Flat(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.tok = nn.Embedding(V, c["d"])
        self.typ = nn.Embedding(14, c["d"]) if c["typed"] else None
        self.tim = nn.Sequential(nn.Linear(5, c["d"]), nn.SiLU(), nn.Linear(c["d"], c["d"])) if c["time"] else None
        self.blocks = nn.ModuleList(Block(c, k) for k in c["layers"])
        self.norm = RMS(c["d"])
        self.head = nn.Linear(c["d"], V, bias=False)

    def layout(self, ev, minutes, valid):
        """ev (B,N,12) tokens -> flat ids (B, 2+13N), type ids, event index per position."""
        b, n, _ = ev.shape
        body = torch.cat([ev, torch.full((b, n, 1), SEP, dtype=ev.dtype, device=ev.device)], -1)
        body = torch.where(valid[..., None], body, torch.zeros_like(body))
        ids = torch.cat([torch.full((b, 1), BOS, device=ev.device, dtype=ev.dtype), body.reshape(b, -1),
                         torch.full((b, 1), EOS, device=ev.device, dtype=ev.dtype)], 1)
        typ = torch.cat([torch.zeros(1), torch.arange(1, 14).repeat(n).float(), torch.zeros(1)]).long().to(ev.device)
        return ids, typ

    def forward(self, ev, minutes, valid, hidden=False):
        ids, typ = self.layout(ev, minutes, valid)
        x = self.tok(ids)
        if self.typ is not None:
            x = x + self.typ(typ)[None]
        if self.tim is not None:
            tf = self.tim(time_features(minutes, valid))  # (B,N,d)
            x = x + torch.cat([torch.zeros_like(tf[:, :1]), tf.repeat_interleave(13, 1), torch.zeros_like(tf[:, :1])], 1)
        pad = ids == PAD
        for blk in self.blocks:
            x = blk(x, pad)
        x = self.norm(x)
        return x if hidden else self.head(x)

    def embed(self, ev, minutes, valid):
        h = self.forward(ev, minutes, valid, hidden=True)
        if self.c["objective"] == "causal":
            return h[:, -1]  # EOS state after the target payment
        return h[:, -14:-2].mean(1)  # mean of the target payment's 12 field states


class Hier(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        d = c["d"]
        self.tok = nn.Embedding(V, d)
        self.typ = nn.Embedding(14, d)
        self.evt, self.usr = nn.Parameter(torch.randn(d) * .02), nn.Parameter(torch.randn(d) * .02)
        self.tim = nn.Sequential(nn.Linear(5, d), nn.SiLU(), nn.Linear(d, d))
        self.event = nn.ModuleList(Block(c, "attn") for _ in range(2))
        self.history = nn.ModuleList(Block(c, "attn") for _ in range(2))
        self.mix = nn.Linear(3 * d, d, bias=False)
        self.norm, self.norm_e, self.norm_h = RMS(d), RMS(d), RMS(d)
        self.head = nn.Linear(d, V, bias=False)

    def forward(self, ev, minutes, valid, hidden=False):
        b, n, _ = ev.shape
        d = self.c["d"]
        x = self.tok(ev.long()) + self.typ(torch.arange(1, 13, device=ev.device))[None, None]
        x = x + self.tim(time_features(minutes, valid))[:, :, None]
        x = torch.cat([self.evt.expand(b, n, 1, d), x], 2).reshape(b * n, 13, d)
        nopad = torch.zeros(b * n, 13, dtype=torch.bool, device=ev.device)
        for blk in self.event:
            x = blk(x, nopad)
        x = self.norm_e(x).reshape(b, n, 13, d)
        h = torch.cat([self.usr.expand(b, 1, d), x[:, :, 0]], 1)
        pad = torch.cat([torch.zeros(b, 1, dtype=torch.bool, device=ev.device), ~valid], 1)
        for blk in self.history:
            h = blk(h, pad)
        h = self.norm_h(h)
        if hidden:
            return h
        z = torch.cat([x[:, :, 1:], h[:, 1:, None].expand(-1, -1, 12, -1), h[:, :1, None].expand(-1, n, 12, -1)], -1)
        return self.head(self.norm(self.mix(z)))  # (B,N,12,V)

    def embed(self, ev, minutes, valid):
        return self.forward(ev, minutes, valid, hidden=True)[:, -1]  # final [EVT] (target payment)


class GRU(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.tok = nn.Embedding(V, c["d"])
        self.rnn = nn.GRU(c["d"], 512, num_layers=2, batch_first=True)
        self.proj = nn.Linear(512, c["d"])
        self.field = nn.Embedding(12, c["d"])
        self.head = nn.Linear(c["d"], V, bias=False)

    def forward(self, ev, minutes, valid, hidden=False):
        x = self.tok(ev.long()).sum(2) * valid[..., None]
        h, _ = self.rnn(x)
        if hidden:
            return h
        q = self.proj(h)[:, :, None] + self.field.weight[None, None]
        return self.head(q)  # (B,N,12,V): next-event fields

    def embed(self, ev, minutes, valid):
        return self.forward(ev, minutes, valid, hidden=True)[:, -1]


def build(name):
    c = config(name)
    return {"flat": Flat, "hier": Hier, "gru": GRU}[c["arch"]](c), c


# ---------------------------------------------------------------- pretraining
def corpus(span=EV):
    z = np.load(DATA / "r3_corpus.npz")
    data = {k: z[k] for k in ("tokens", "minute")}
    starts = {}
    for g in ("user", "merchant"):
        order, key = z[f"{g}_order"], z[f"{g}_key"]
        ok = np.flatnonzero(key[:-span + 1] == key[span - 1:])
        starts[g] = (order, ok)
    return data, starts


def batch(data, starts, rng, size, device, span=EV):
    idx = []
    for g in rng.choice(list(starts), size):
        order, ok = starts[g]
        s = ok[rng.integers(len(ok))]
        idx.append(order[s:s + span])
    idx = np.stack(idx)
    ev = torch.from_numpy(data["tokens"][idx].astype(np.int64)).to(device)
    mins = torch.from_numpy(data["minute"][idx]).to(device)
    return ev, mins, torch.ones(ev.shape[:2], dtype=torch.bool, device=device)


def loss_fn(model, c, ev, mins, valid, gen):
    if c["objective"] == "coles":
        b = ev.shape[0]
        off = torch.randint(0, ev.shape[1] - EV + 1, (2, b), generator=gen)
        hidden_ids = ev.clone()
        hidden_ids[:, :, [1, 11]] = MASK  # merchant hash and user id would make positives trivial
        crops = [torch.stack([hidden_ids[i, o:o + EV] for i, o in enumerate(off[k].tolist())]) for k in range(2)]
        mcrop = [torch.stack([mins[i, o:o + EV] for i, o in enumerate(off[k].tolist())]) for k in range(2)]
        z = torch.cat([F.normalize(model.embed(cr, mc, torch.ones(cr.shape[:2], dtype=torch.bool, device=ev.device)), dim=1)
                       for cr, mc in zip(crops, mcrop)])
        sim = z @ z.T / .1
        sim.fill_diagonal_(-1e4)
        target = torch.cat([torch.arange(b, 2 * b), torch.arange(b)]).to(ev.device)
        return F.cross_entropy(sim, target)
    if c["arch"] == "gru":
        logits = model(ev, mins, valid)[:, :-1]
        return F.cross_entropy(logits.reshape(-1, V), ev[:, 1:].reshape(-1).long())
    if c["objective"] == "causal":
        logits = model(ev, mins, valid)
        ids, _ = model.layout(ev, mins, valid)
        return F.cross_entropy(logits[:, :-1].reshape(-1, V), ids[:, 1:].reshape(-1).long(), ignore_index=PAD)
    b, n, _ = ev.shape
    tok, evt, key = c["mask"]
    m = torch.rand(b, n, 12, generator=gen, device="cpu") < tok
    m |= (torch.rand(b, n, 1, generator=gen, device="cpu") < evt)
    m |= (torch.rand(b, 1, 12, generator=gen, device="cpu") < key)
    m = m.to(ev.device)
    m[~m.flatten(1).any(1), -1, 3] = True  # at least one target per row
    x = torch.where(m, torch.full_like(ev, MASK), ev)
    out = model(x, mins, valid)
    if c["arch"] == "flat":
        out = out[:, 1:-1].reshape(b, n, 13, V)[:, :, :12]
    per = F.cross_entropy(out.reshape(-1, V), ev.reshape(-1).long(), reduction="none")  # fixed shapes on MPS
    w = m.reshape(-1).float()
    return (per * w).sum() / w.sum()


def pretrain(name, steps, bs):
    seed = SEED + (1 if name.endswith("_s1") else 0)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model, c = build(name)
    model.to(device)
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(.9, .95), weight_decay=.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 100) * .5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    span = 2 * EV if c["objective"] == "coles" else EV
    data, starts = corpus(span)
    log, t0 = [], perf_counter()
    for step in range(steps):
        ev, mins, valid = batch(data, starts, rng, bs, device, span)
        loss = loss_fn(model, c, ev, mins, valid, gen)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0 or step == steps - 1:
            log.append({"step": step, "loss": float(loss), "seconds": round(perf_counter() - t0, 1)})
            print(name, log[-1], flush=True)
    CKPT.mkdir(exist_ok=True)
    torch.save(model.state_dict(), CKPT / f"{name}.pt")
    RES.mkdir(exist_ok=True)
    (RES / f"pretrain_{name}.json").write_text(json.dumps(
        {"variant": name, "config": c, "parameters": params, "steps": steps, "batch": bs, "events_per_window": EV,
         "corpus": "IBM events before 2017-05-14, windows 50/50 client/merchant", "seed": seed, "device": device,
         "seconds": round(perf_counter() - t0, 1), "log": log}, indent=2))


# ---------------------------------------------------------------- extraction
def load(name, device):
    model, c = build(name)
    model.load_state_dict(torch.load(CKPT / f"{name}.pt", map_location="cpu"))
    return model.to(device).eval(), c


def cohort_sequences(context, split, length=16, mode="target", window=0):
    from r3_extract import sequences

    class A:  # same history rules as the NVIDIA extraction (strictly earlier minute, left padding)
        pass
    a = A()
    a.context, a.length, a.window, a.mode = context, length, window, mode
    tag = "_big" if split in ("btrain", "bval") else ""  # r3_history.py --big cohorts
    rows, ev = np.load(OUT / "history" / f"rows{tag}.npz"), np.load(OUT / "history" / f"events{tag}.npz")
    rows = {k: rows[k] for k in (f"{split}_{context}", f"{split}_id")}
    evd = {k: ev[k] for k in ("row", "minute", "tokens")}
    q, prior = sequences(a, split, rows, evd)
    return q, prior, evd


def embed_rows(model, q, prior, evd, device, drop=(), bs=512, with_target=True):
    """Embeddings for [priors..., target] (or priors only); `drop` lists target field positions replaced by MASK."""
    n = len(q)
    out = np.zeros((n, model.c["d"] if not isinstance(model, GRU) else 512), np.float16)
    lengths = (prior >= 0).sum(1)
    with torch.inference_mode():
        for L in np.unique(lengths):
            bucket = np.flatnonzero(lengths == L)
            for s in range(0, len(bucket), bs):
                loc = bucket[s:s + bs]
                rows = np.concatenate([prior[loc, prior.shape[1] - L:], np.zeros((len(loc), 0), int)], 1) if L else np.zeros((len(loc), 0), int)
                pos = np.searchsorted(evd["row"], rows) if L else rows
                toks = np.concatenate([evd["tokens"][pos], evd["tokens"][q[loc]][:, None]], 1).astype(np.int64)
                mins = np.concatenate([evd["minute"][pos], evd["minute"][q[loc]][:, None]], 1).astype(np.int64)
                for f in drop:
                    toks[:, -1, f] = MASK
                if not with_target:
                    toks, mins = toks[:, :-1], mins[:, :-1]
                    if toks.shape[1] == 0:  # no earlier event: one all-PAD step
                        toks, mins = np.zeros((len(loc), 1, 12), np.int64), np.zeros((len(loc), 1), np.int64)
                ev = torch.from_numpy(toks).to(device)
                z = model.embed(ev, torch.from_numpy(mins).to(device), torch.ones(ev.shape[:2], dtype=torch.bool, device=device))
                out[loc] = z.float().cpu().numpy()
    return out


def extract(name, cohort, contexts, drop=(), suffix="", length=16, mode="target", window=0):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model, _ = load(name, device)
    splits = {"pilot": ("train", "val", "test"), "full": ("extension",), "big": ("btrain", "bval")}[cohort]
    info = {}
    for context in contexts:
        for split in splits:
            wtag = f"_w{window}" if window else ""
            path = DATA / "r3emb" / f"fm_{name}{suffix}_{context}{length}{wtag}_{mode}_{split}.npy"
            if path.exists():
                continue
            t0 = perf_counter()
            q, prior, evd = cohort_sequences(context, split, length, mode, window)
            z = embed_rows(model, q, prior, evd, device, drop, with_target=mode == "target")
            assert np.isfinite(z.astype(np.float32)).all()
            np.save(path, z)
            info[f"{context}_{split}"] = {"rows": len(q), "seconds": round(perf_counter() - t0, 1)}
            print(name, context, split, info[f"{context}_{split}"], flush=True)
    tag = f"{suffix}_L{length}_{mode}{'_w' + str(window) if window else ''}" if (length, mode, window) != (16, "target", 0) else suffix
    (RES / f"extract_{name}{tag}_{cohort}.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("op", choices=("pretrain", "extract", "count"))
    p.add_argument("name", choices=tuple(VARIANTS))
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--cohort", choices=("pilot", "full", "big"), default="pilot")
    p.add_argument("--contexts", nargs="+", default=["user", "merchant"])
    p.add_argument("--drop", nargs="*", type=int, default=[])
    p.add_argument("--suffix", default="")
    p.add_argument("--length", type=int, default=16)
    p.add_argument("--mode", choices=("target", "history"), default="target")
    p.add_argument("--window", type=int, default=0)
    a = p.parse_args()
    if a.op == "count":
        m, _ = build(a.name)
        print(a.name, sum(p.numel() for p in m.parameters()))
    elif a.op == "pretrain":
        pretrain(a.name, a.steps, a.batch)
    else:
        extract(a.name, a.cohort, a.contexts, tuple(a.drop), a.suffix, a.length, a.mode, a.window)
