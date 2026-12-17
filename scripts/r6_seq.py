"""Shared pieces for approach 20/21: past-only windows, a small sequence encoder, tree fits."""
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn


def past_index(group, k):
    """Rows must be sorted by (group, time). Returns [N, k] indices of the k previous rows of the
    same group (column 0 = most recent), -1 where absent."""
    n = len(group)
    idx = np.arange(n)[:, None] - np.arange(1, k + 1)[None, :]
    ok = idx >= 0
    same = np.zeros_like(ok)
    same[ok] = group[idx[ok]] == np.repeat(group[:, None], k, 1)[ok]
    return np.where(same, idx, -1)


def window_stats(values, idx, prefix):
    """Mean, std, min, max, median and count of values[idx] over each row's past window."""
    w = np.where(idx >= 0, values[np.maximum(idx, 0)], np.nan)
    with np.errstate(all='ignore'):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            out = {f'{prefix}_count': np.isfinite(w).sum(1).astype(np.float32),
                   f'{prefix}_mean': np.nanmean(w, 1), f'{prefix}_std': np.nanstd(w, 1),
                   f'{prefix}_min': np.nanmin(w, 1), f'{prefix}_max': np.nanmax(w, 1),
                   f'{prefix}_median': np.nanmedian(w, 1)}
    return {k: v.astype(np.float32) for k, v in out.items()}


class SeqEncoder(nn.Module):
    """GRU or causal Transformer over [B, T, F] event windows (oldest first, current last)."""
    def __init__(self, n_feat, d=128, layers=2, arch='gru'):
        super().__init__()
        self.arch = arch
        self.inp = nn.Sequential(nn.Linear(n_feat, d), nn.GELU(), nn.Linear(d, d))
        if arch == 'gru':
            self.core = nn.GRU(d, d, layers, batch_first=True, dropout=0.1)
        else:
            self.pos = nn.Parameter(torch.zeros(1, 512, d))
            layer = nn.TransformerEncoderLayer(d, 4, 2 * d, 0.1, batch_first=True, norm_first=True)
            self.core = nn.TransformerEncoder(layer, layers)
        self.next = nn.Linear(d, n_feat)   # self-supervised next-event head
        self.cls = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.out_dim = d

    def states(self, x, present):
        h = self.inp(x)
        if self.arch == 'gru':
            return self.core(h)[0]
        t = x.shape[1]
        mask = torch.triu(torch.ones(t, t, dtype=torch.bool, device=x.device), 1)
        # no key-padding mask: padded slots are zero inputs with presence 0 (avoids all-masked NaN rows)
        return self.core(h + self.pos[:, :t], mask=mask)

    def embed(self, x, present):
        return self.states(x, present)[:, -1]


def gather(E, idx_rows):
    """E: [N, F] tensor on GPU, idx_rows: [B, T] long (-1 = pad). Adds a presence channel."""
    present = idx_rows >= 0
    x = E[idx_rows.clamp(min=0)] * present.unsqueeze(-1)
    return torch.cat([x, present.unsqueeze(-1).float()], -1), present


def train_encoder(E, seq_idx, y, train_rows, val_rows, out, arch='gru', d=128, pretrain_epochs=4,
                  finetune_epochs=6, batch=1024, minutes=25, log=print):
    """Self-supervised next-event pretraining on training rows (no labels), then supervised
    fine-tuning; returns (pretrained embeddings for all rows, fine-tuned scores, record)."""
    dev = torch.device('cuda')
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(42); np.random.seed(42)
    E = torch.as_tensor(E, dtype=torch.float32, device=dev)
    S = torch.as_tensor(seq_idx, dtype=torch.long)
    Y = torch.as_tensor(y, dtype=torch.float32)
    model = SeqEncoder(E.shape[1] + 1, d, 2, arch).to(dev)
    start, rec = time.monotonic(), {'arch': arch, 'd': d, 'seq_len': int(seq_idx.shape[1])}

    def batches(rows, shuffle):
        rows = np.random.permutation(rows) if shuffle else rows
        for i in range(0, len(rows), batch):
            r = rows[i:i + batch]
            x, p = gather(E, S[r].to(dev))
            yield r, x, p

    # 1) pretraining: predict event t+1 from states up to t, where both exist
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=0.01)
    for ep in range(pretrain_epochs):
        model.train(); tot = 0.0; nb = 0
        for _, x, p in batches(train_rows, True):
            h = model.states(x, p)
            pred = model.next(h[:, :-1])
            m = (p[:, :-1] & p[:, 1:]).unsqueeze(-1)
            loss = (((pred - x[:, 1:]) ** 2) * m).sum() / m.sum().clamp(min=1) / x.shape[-1]
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += loss.item(); nb += 1
        rec[f'pretrain_loss_ep{ep + 1}'] = tot / max(nb, 1)
        log(f'pretrain epoch {ep + 1}: loss {tot / max(nb, 1):.4f}')
    torch.save(model.state_dict(), out / f'pretrained_{arch}.pt')

    def run(fn, rows):
        model.eval(); res = []
        with torch.no_grad():
            for _, x, p in batches(rows, False):
                res.append(fn(x, p).float().cpu().numpy())
        return np.concatenate(res)

    all_rows = np.arange(len(seq_idx))
    emb = run(model.embed, all_rows)

    # 2) supervised fine-tuning of encoder + classifier head, epoch chosen on validation AP
    pos = float(y[train_rows].mean())
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(min(10.0, (1 - pos) / pos), device=dev))
    opt = torch.optim.AdamW([{'params': model.cls.parameters(), 'lr': 1e-3},
                             {'params': [p for n, p in model.named_parameters() if not n.startswith('cls')],
                              'lr': 3e-4}], weight_decay=0.01)
    score_fn = lambda x, p: model.cls(model.embed(x, p)).squeeze(-1)
    best, best_ep = -1.0, 0
    for ep in range(finetune_epochs):
        model.train()
        for r, x, p in batches(train_rows, True):
            loss = loss_fn(score_fn(x, p), Y[r].to(dev))
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        ap = float(average_precision_score(y[val_rows], run(score_fn, val_rows)))
        rec[f'finetune_val_ap_ep{ep + 1}'] = ap
        log(f'finetune epoch {ep + 1}: val AP {ap:.4f}')
        if ap > best:
            best, best_ep = ap, ep + 1
            torch.save(model.state_dict(), out / f'finetuned_{arch}.pt')
        if time.monotonic() - start > minutes * 60:
            break
    model.load_state_dict(torch.load(out / f'finetuned_{arch}.pt', weights_only=True))
    rec.update(best_val_ap=best, best_epoch=best_ep, minutes=(time.monotonic() - start) / 60)
    return emb, run(score_fn, all_rows), rec


def fit_trees(X, y, tr, va, te, name, threads=16, configs=((63, .04, .8), (127, .03, .5))):
    """LightGBM, configuration chosen on validation AP; test scored once for the chosen one."""
    best = None
    runs = []
    for leaves, lr, col in configs:
        m = lgb.LGBMClassifier(n_estimators=3000, learning_rate=lr, num_leaves=leaves,
                               colsample_bytree=col, subsample=.8, subsample_freq=1,
                               min_child_samples=100, random_state=42, n_jobs=threads, verbosity=-1)
        m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], eval_metric='average_precision',
              callbacks=[lgb.early_stopping(100, first_metric_only=True, verbose=False)])
        s = m.predict_proba(X[va])[:, 1]
        ap = float(average_precision_score(y[va], s))
        runs.append({'num_leaves': leaves, 'lr': lr, 'colsample': col,
                     'iterations': int(m.best_iteration_), 'val_ap': ap})
        if best is None or ap > best[0]:
            best = (ap, m, s)
    ap, m, sva = best
    ste = m.predict_proba(X[te])[:, 1]
    return {'name': name, 'features': int(X.shape[1]), 'runs': runs, 'val_ap': ap,
            'val_auc': float(roc_auc_score(y[va], sva)),
            'test_ap': float(average_precision_score(y[te], ste)),
            'test_auc': float(roc_auc_score(y[te], ste))}, m, sva, ste


def fit_xgb(X, y, tr, va, te, name):
    import xgboost as xgb
    m = xgb.XGBClassifier(n_estimators=3000, learning_rate=.04, max_depth=8, subsample=.8,
                          colsample_bytree=.5, tree_method='hist', device='cuda',
                          eval_metric='aucpr', early_stopping_rounds=100, random_state=42)
    m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
    sva, ste = m.predict_proba(X[va])[:, 1], m.predict_proba(X[te])[:, 1]
    return {'name': name, 'features': int(X.shape[1]), 'val_ap': float(average_precision_score(y[va], sva)),
            'val_auc': float(roc_auc_score(y[va], sva)),
            'test_ap': float(average_precision_score(y[te], ste)),
            'test_auc': float(roc_auc_score(y[te], ste))}, sva, ste


def blend(y, va, te, a_va, a_te, b_va, b_te, name):
    """Rank average with the weight chosen on validation AP."""
    from scipy.stats import rankdata
    r = lambda s: rankdata(s) / len(s)
    best = max(((float(average_precision_score(y[va], (1 - w) * r(a_va) + w * r(b_va))), w)
                for w in np.linspace(0, 1, 11)))
    w = best[1]
    st = (1 - w) * r(a_te) + w * r(b_te)
    return {'name': name, 'weight_on_second': w, 'val_ap': best[0],
            'test_ap': float(average_precision_score(y[te], st)), 'test_auc': float(roc_auc_score(y[te], st))}


def l1_select(X, y, tr, n_sample=120_000, target=(40, 120)):
    """L1-regularized logistic regression on a training sample; returns kept column indices."""
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(42)
    rows = rng.choice(tr, min(n_sample, len(tr)), replace=False)
    Z = StandardScaler().fit_transform(SimpleImputer(strategy='median', keep_empty_features=True).fit_transform(X[rows]))
    Z = np.clip(np.nan_to_num(Z), -10, 10)
    kept = None
    for c in (0.001, 0.003, 0.01, 0.03, 0.1):
        coef = LogisticRegression(penalty='l1', C=c, solver='liblinear', max_iter=300).fit(Z, y[rows]).coef_[0]
        kept = np.flatnonzero(coef)
        if len(kept) >= target[0]:
            break
    return kept, c


class Report:
    def __init__(self, path):
        self.path, self.data = Path(path), {'results': [], 'log': []}

    def add(self, key, value):
        self.data[key] = value; self.save()

    def result(self, rec):
        self.data['results'].append(rec); self.save()
        self.log(f"RESULT {rec['name']}: val AP {rec['val_ap']:.4f} test AP {rec['test_ap']:.4f}")

    def log(self, msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True); self.data['log'].append(line); self.save()

    def save(self):
        tmp = self.path.with_suffix('.tmp')
        tmp.write_text(json.dumps(self.data, indent=2, default=float) + '\n'); tmp.replace(self.path)
