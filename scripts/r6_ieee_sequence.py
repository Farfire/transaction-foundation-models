"""Approach 20: IEEE-CIS with past-only client windows, a sequence encoder and tree heads.

Same chronological 60/20/20 split as approach 18. Every choice is made on validation AP;
the test segment (already seen in approaches 18/19) is scored once per variant.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

import r6_seq as R

EVENT_NUM = ['C1', 'C2', 'C4', 'C5', 'C6', 'C9', 'C11', 'C13', 'C14', 'dist1']
EVENT_D = ['D1', 'D2', 'D3', 'D4', 'D10', 'D11', 'D15']
WINDOW_COLS = ['C1', 'C13', 'D15', 'dist1']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, required=True, help='folder with train_transaction.csv, train_identity.csv')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--threads', type=int, default=16)
    p.add_argument('--seq-lens', default='32,128')
    p.add_argument('--part', choices=['trees', 'seq'], required=True,
                   help='trees: tabular LightGBM/XGBoost variants; seq: sequence encoders + embedding trees')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rep = R.Report(a.out / 'metrics.json')
    t0 = time.monotonic()

    df = pd.read_csv(a.data / 'train_transaction.csv', low_memory=False)
    ident = pd.read_csv(a.data / 'train_identity.csv', low_memory=False)
    assert len(df) == 590540
    df = df.sort_values(['TransactionDT', 'TransactionID'], kind='stable').reset_index(drop=True)
    y = df['isFraud'].to_numpy(np.int8)
    dt = df['TransactionDT'].to_numpy(np.int64)
    c1, c2 = np.quantile(dt, [.6, .8])
    tr, va, te = [np.flatnonzero(m) for m in (dt < c1, (dt >= c1) & (dt < c2), dt >= c2)]
    assert dt[tr].max() < dt[va].min() and dt[va].max() < dt[te].min()
    n = len(df)
    rep.add('splits', {k: {'rows': len(i), 'fraud': int(y[i].sum())} for k, i in (('train', tr), ('validation', va), ('test', te))})

    # Client proxy (no ground-truth customer ID exists): card1 + addr1 + account-start day (day - D1).
    day = dt // 86400
    parts = [df['card1'], df['addr1'], day - df['D1']]
    miss = pd.concat(parts, axis=1).isna().any(axis=1).to_numpy()
    uid = pd.factorize(pd.Series(list(zip(*[s.fillna(-1).astype(np.int64) for s in parts]))))[0]
    uid[miss] = uid.max() + 1 + np.arange(miss.sum())   # incomplete key -> no shared history
    order = np.lexsort((df['TransactionID'].to_numpy(), dt, uid))
    K = 128
    ps = R.past_index(uid[order], K)
    P = np.full((n, K), -1, dtype=np.int64)
    P[order] = np.where(ps >= 0, order[np.maximum(ps, 0)], -1)
    ties = (P >= 0) & (dt[np.maximum(P, 0)] >= dt[:, None])
    P[ties] = -1                                           # strictly earlier events only
    rep.add('client_proxy', {'definition': 'card1 + addr1 + (day - D1); rows with a missing part get no history',
                             'rows_without_key': int(miss.sum()), 'rows_with_history': int((P[:, 0] >= 0).sum()),
                             'removed_same_second_events': int(ties.sum())})
    rep.log(f'client windows built ({time.monotonic() - t0:.0f}s)')

    # ---- feature sets --------------------------------------------------------
    drop = [c for c in df.columns if c in ('TransactionID', 'isFraud', 'TransactionDT') or c.startswith('card')
            or c.startswith('addr') or c.endswith('emaildomain')]
    base = df.drop(columns=drop)
    full = df.merge(ident, on='TransactionID', how='left')
    assert (full['TransactionID'].to_numpy() == df['TransactionID'].to_numpy()).all()
    idcols = full[[c for c in ident.columns if c != 'TransactionID']].copy()
    def encode(f):
        f = f.copy()
        for c in f.select_dtypes(include=['object', 'string']).columns:
            f[c] = pd.Categorical(f[c], categories=pd.Index(f[c].iloc[tr].dropna().unique())).codes
        return f.astype(np.float32).replace([np.inf, -np.inf], np.nan)
    base, idcols = encode(base), encode(idcols)

    amt = df['TransactionAmt'].to_numpy(np.float64)
    agg = {}
    for k in (8, 32, 128):
        agg.update(R.window_stats(amt, P[:, :k], f'amt_w{k}'))
    prev_dt = np.where(P[:, 0] >= 0, dt[np.maximum(P[:, 0], 0)], np.nan)
    agg['secs_since_prev'] = (dt - prev_dt).astype(np.float32)
    past_dt = np.where(P >= 0, dt[np.maximum(P, 0)], np.nan)
    with np.errstate(invalid='ignore'):
        agg['n_past_24h'] = ((dt[:, None] - past_dt) < 86400).sum(1).astype(np.float32)
        agg['n_past_7d'] = ((dt[:, None] - past_dt) < 7 * 86400).sum(1).astype(np.float32)
        agg['amt_over_mean32'] = (amt / agg['amt_w32_mean']).astype(np.float32)
        agg['amt_minus_mean32'] = (amt - agg['amt_w32_mean']).astype(np.float32)
        agg['amt_z32'] = ((amt - agg['amt_w32_mean']) / (agg['amt_w32_std'] + 1)).astype(np.float32)
    for c in WINDOW_COLS:
        s = R.window_stats(df[c].to_numpy(np.float64), P[:, :32], f'{c}_w32')
        agg[f'{c}_w32_mean'] = s[f'{c}_w32_mean']; agg[f'{c}_w32_std'] = s[f'{c}_w32_std']
    agg = pd.DataFrame(agg)
    rep.add('aggregate_features', list(agg.columns))

    X_base = base.to_numpy(np.float32)
    X_id = np.hstack([X_base, idcols.to_numpy(np.float32)])
    X_agg = np.hstack([X_id, agg.to_numpy(np.float32)])
    names_agg = list(base.columns) + list(idcols.columns) + list(agg.columns)

    results = {}
    ONE = ((63, .04, .8),)
    def tree(X, name, configs=ONE):
        rec, m, sva, ste = R.fit_trees(X, y, tr, va, te, name, a.threads, configs)
        rep.result(rec); results[name] = (rec, sva, ste); return m
    if a.part == 'seq':
        m_agg = tree(X_agg, 'lgbm_plus_identity_plus_client_windows')
    else:
        tree(X_base, 'lgbm_transaction_only (approach 18 features)')
        tree(X_id, 'lgbm_plus_identity')
        m_agg = tree(X_agg, 'lgbm_plus_identity_plus_client_windows', ((63, .04, .8), (127, .03, .5)))
    imp = pd.Series(m_agg.booster_.feature_importance('gain'), index=names_agg).sort_values(ascending=False)
    rep.add('top_gain_features_client_windows_model', imp.head(40).round(1).to_dict())

    if a.part == 'trees':
        small_sets(rep, X_agg, y, tr, va, te, names_agg, imp, tree, results)
        return
    seq_part(a, rep, df, dt, amt, prev_dt, P, X_agg, X_id, y, tr, va, te, n, tree, results)


def small_sets(rep, X_agg, y, tr, va, te, names_agg, imp, tree, results):
    # Smaller feature sets: L1 logistic selection, and top-k by training-model gain.
    kept, c = R.l1_select(X_agg, y, tr)
    rep.add('l1_selection', {'C': c, 'kept': len(kept), 'features': [names_agg[i] for i in kept]})
    tree(X_agg[:, kept], f'lgbm_l1_selected_{len(kept)}')
    for k in (50, 120):
        cols = [names_agg.index(f) for f in imp.index[:k]]
        tree(X_agg[:, cols], f'lgbm_top{k}_gain')
    try:
        rec, sva, ste = R.fit_xgb(X_agg, y, tr, va, te, 'xgboost_plus_identity_plus_client_windows')
        rep.result(rec); results[rec['name']] = (rec, sva, ste)
    except Exception as e:  # noqa: BLE001 - optional head
        rep.log(f'xgboost skipped: {e!r}')



def seq_part(a, rep, df, dt, amt, prev_dt, P, X_agg, X_id, y, tr, va, te, n, tree, results):
    t0 = time.monotonic()
    # ---- sequence encoder ------------------------------------------------------
    hour = (dt % 86400) / 86400 * 2 * np.pi
    ev = {'log_amt': np.log1p(amt), 'log_gap': np.log1p(np.nan_to_num(dt - prev_dt, nan=0)),
          'first_event': np.isnan(prev_dt).astype(float), 'hour_sin': np.sin(hour), 'hour_cos': np.cos(hour)}
    for v in df['ProductCD'].astype(str).unique():
        ev[f'product_{v}'] = (df['ProductCD'].astype(str) == v).astype(float)
    for c in EVENT_NUM:
        ev[c] = np.log1p(df[c].clip(lower=0).to_numpy(np.float64))
    for c in EVENT_D:
        ev[c] = df[c].to_numpy(np.float64) / 365
        ev[f'{c}_missing'] = df[c].isna().to_numpy(float)
    E = pd.DataFrame(ev).to_numpy(np.float64)
    mu, sd = np.nanmean(E[tr], 0), np.nanstd(E[tr], 0) + 1e-6
    E = np.nan_to_num((E - mu) / sd).clip(-8, 8).astype(np.float32)
    rep.add('event_features', list(ev))

    best_tree = max(results.values(), key=lambda r: r[0]['val_ap'])
    for T in [int(s) for s in a.seq_lens.split(',')]:
        for arch in ('gru', 'transformer') if T == 32 else ('gru',):
            seq = np.concatenate([P[:, :T - 1][:, ::-1], np.arange(n)[:, None]], 1)  # oldest ... current
            emb, score, rec = R.train_encoder(E, seq, y, tr, va, a.out, arch=arch, log=rep.log)
            tag = f'{arch}_T{T}'
            from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc
            res = {'name': f'{tag}_finetuned_alone', 'val_ap': rec['best_val_ap'],
                   'test_ap': float(ap(y[te], score[te])), 'test_auc': float(auc(y[te], score[te])), 'train': rec}
            rep.result(res)
            rep.result(R.blend(y, va, te, best_tree[1], best_tree[2], score[va], score[te],
                               f'blend[{best_tree[0]["name"]} + {tag}_finetuned]'))
            Z = PCA(16, random_state=42).fit(emb[tr]).transform(emb).astype(np.float32)
            np.save(a.out / f'emb_pretrained_{tag}.npy', emb.astype(np.float16))
            tree(np.hstack([X_agg, Z]), f'lgbm_client_windows_plus_{tag}_pretrained_embedding16')
            tree(np.hstack([X_id, Z]), f'lgbm_plus_identity_plus_{tag}_pretrained_embedding16 (no window stats)')
    rep.log(f'all done in {(time.monotonic() - t0) / 60:.1f} min')


if __name__ == '__main__':
    main()
