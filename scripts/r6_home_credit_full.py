"""Approach 21: Home Credit 2018 with all application fields, history-table aggregates and an
installment-sequence encoder. Same stratified 60/20/20 split (seed 42) as approach 16, so scores
compare with its 0.125 AP; this split is not chronological. Choices use validation AP only."""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

import r6_seq as R

KEY = 'SK_ID_CURR'


def stats(g, col, prefix, funcs=('mean', 'std', 'min', 'max', 'median')):
    out = g[col].agg(list(funcs))
    out.columns = [f'{prefix}_{f}' for f in funcs]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--seq-len', type=int, default=64)
    p.add_argument('--skip-seq', action='store_true')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rep = R.Report(a.out / 'metrics.json')
    t0 = time.monotonic()
    rd = lambda pat: pd.concat([pd.read_parquet(f) for f in sorted(a.data.glob(pat))], ignore_index=True)

    apps = pd.read_parquet(a.data / 'apps.parquet').sort_values(KEY).reset_index(drop=True)
    assert len(apps) == 307_511
    y = apps.pop('TARGET').to_numpy(np.int8)
    ids = apps[KEY].to_numpy()
    apps = apps.drop(columns=[KEY, 'application_date'], errors='ignore')  # mirror-added date: unverified
    idx = np.arange(len(y))
    build, te = train_test_split(idx, test_size=.20, random_state=42, stratify=y)
    tr, va = train_test_split(build, test_size=.25, random_state=42, stratify=y[build])
    tr, va, te = np.sort(tr), np.sort(va), np.sort(te)
    rep.add('splits', {k: {'rows': len(i), 'positive': int(y[i].sum())} for k, i in (('train', tr), ('validation', va), ('test', te))})
    for c in apps.select_dtypes(include=['object', 'string', 'category']).columns:
        apps[c] = pd.Categorical(apps[c], categories=pd.Index(apps[c].iloc[tr].dropna().unique())).codes
    apps = apps.astype(np.float32)
    eng = pd.DataFrame({
        'credit_income': apps.AMT_CREDIT / apps.AMT_INCOME_TOTAL, 'annuity_income': apps.AMT_ANNUITY / apps.AMT_INCOME_TOTAL,
        'credit_goods': apps.AMT_CREDIT / apps.AMT_GOODS_PRICE, 'annuity_credit': apps.AMT_ANNUITY / apps.AMT_CREDIT,
        'employed_birth': apps.DAYS_EMPLOYED.where(apps.DAYS_EMPLOYED < 300000) / apps.DAYS_BIRTH,
        'ext_mean': apps[['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']].mean(1),
        'ext_std': apps[['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']].std(1),
        'ext_prod': apps.EXT_SOURCE_1 * apps.EXT_SOURCE_2 * apps.EXT_SOURCE_3})

    # Installment history (payments strictly before the application day), all and last 8/32 rows.
    ins = rd('payments*.parquet')
    ins = ins[ins.DAYS_ENTRY_PAYMENT < 0].copy()
    ins['delay'] = ins.DAYS_ENTRY_PAYMENT - ins.DAYS_INSTALMENT
    ins['paid_ratio'] = (ins.AMT_PAYMENT / ins.AMT_INSTALMENT.replace(0, np.nan)).clip(0, 3)
    ins['late'] = (ins.delay > 0).astype(float)
    ins['short'] = (ins.AMT_INSTALMENT - ins.AMT_PAYMENT).clip(lower=0)
    ins = ins.sort_values([KEY, 'DAYS_ENTRY_PAYMENT', 'SK_ID_PREV', 'NUM_INSTALMENT_NUMBER']).reset_index(drop=True)
    ins['from_end'] = ins.groupby(KEY).cumcount(ascending=False)
    parts = []
    for win in (8, 32, None):
        sub = ins if win is None else ins[ins.from_end < win]
        g, tag = sub.groupby(KEY), f'ins_{"all" if win is None else f"last{win}"}'
        parts += [stats(g, 'delay', f'{tag}_delay'), stats(g, 'paid_ratio', f'{tag}_paidratio', ('mean', 'min')),
                  stats(g, 'AMT_PAYMENT', f'{tag}_pay'), stats(g, 'late', f'{tag}_late', ('mean', 'sum')),
                  stats(g, 'short', f'{tag}_short', ('mean', 'max', 'sum'))]
    parts.append(ins.groupby(KEY).agg(ins_count=('delay', 'size'), ins_loans=('SK_ID_PREV', 'nunique'),
                                      ins_last_day=('DAYS_ENTRY_PAYMENT', 'max')))
    ins_feat = pd.concat(parts, axis=1)

    other = []
    bur = rd('bureau_*.parquet')
    if len(bur):
        bur['active'] = (bur.CREDIT_ACTIVE == 'Active').astype(float)
        g = bur.groupby(KEY)
        b = g.agg(bur_count=('SK_ID_BUREAU', 'size'), bur_active=('active', 'sum'), bur_days_mean=('DAYS_CREDIT', 'mean'),
                  bur_days_max=('DAYS_CREDIT', 'max'), bur_credit_sum=('AMT_CREDIT_SUM', 'sum'),
                  bur_debt_sum=('AMT_CREDIT_SUM_DEBT', 'sum'), bur_overdue_max=('CREDIT_DAY_OVERDUE', 'max'),
                  bur_overdue_amt=('AMT_CREDIT_SUM_OVERDUE', 'sum'), bur_prolong=('CNT_CREDIT_PROLONG', 'sum'))
        b['bur_debt_ratio'] = b.bur_debt_sum / b.bur_credit_sum.replace(0, np.nan)
        other.append(b)
    pos = rd('POS_CASH_balance_*.parquet')
    if len(pos):
        other.append(pos.groupby(KEY).agg(pos_count=('SK_ID_PREV', 'size'), pos_dpd_max=('SK_DPD', 'max'),
                                          pos_dpd_mean=('SK_DPD', 'mean'), pos_dpddef_max=('SK_DPD_DEF', 'max'),
                                          pos_future_mean=('CNT_INSTALMENT_FUTURE', 'mean')))
    cc = rd('credit_card_balance_*.parquet')
    if len(cc):
        cc['util'] = cc.AMT_BALANCE / cc.AMT_CREDIT_LIMIT_ACTUAL.replace(0, np.nan)
        other.append(cc.groupby(KEY).agg(cc_count=('SK_ID_PREV', 'size'), cc_bal_mean=('AMT_BALANCE', 'mean'),
                                         cc_util_mean=('util', 'mean'), cc_util_max=('util', 'max'),
                                         cc_dpd_max=('SK_DPD', 'max'), cc_draw_mean=('AMT_DRAWINGS_CURRENT', 'mean')))
    prev = rd('previous_application_*.parquet')
    if len(prev):
        prev['approved'] = (prev.NAME_CONTRACT_STATUS == 'Approved').astype(float)
        prev['refused'] = (prev.NAME_CONTRACT_STATUS == 'Refused').astype(float)
        other.append(prev.groupby(KEY).agg(prev_count=('SK_ID_PREV', 'size'), prev_approved=('approved', 'mean'),
                                           prev_refused=('refused', 'mean'), prev_amt_mean=('AMT_CREDIT', 'mean'),
                                           prev_days_max=('DAYS_DECISION', 'max')))
    rep.add('tables_used', {'installments': True, 'bureau': bool(len(bur)), 'pos_cash': bool(len(pos)),
                            'credit_card': bool(len(cc)), 'previous_application': bool(len(prev))})
    align = lambda f: f.reindex(ids).reset_index(drop=True).astype(np.float32)
    ins_feat = align(ins_feat)
    oth = align(pd.concat(other, axis=1)) if other else pd.DataFrame(index=range(len(y)))
    rep.log(f'features built ({time.monotonic() - t0:.0f}s)')

    sets = {'app_all_fields': apps, 'app_plus_engineered': pd.concat([apps, eng], axis=1)}
    sets['plus_installment_windows'] = pd.concat([sets['app_plus_engineered'], ins_feat], axis=1)
    sets['plus_all_history_tables'] = pd.concat([sets['plus_installment_windows'], oth], axis=1)
    results = {}
    def tree(F, name, configs=((31, .03, .5), (63, .02, .3))):
        X = F.to_numpy(np.float32) if hasattr(F, 'to_numpy') else F
        rec, m, sva, ste = R.fit_trees(np.where(np.isinf(X), np.nan, X), y, tr, va, te, name, a.threads, configs)
        rep.result(rec); results[name] = (rec, sva, ste); return m
    for name, F in sets.items():
        m = tree(F, f'lgbm_{name}')
    full = sets['plus_all_history_tables']
    names = list(full.columns)
    X_full = np.where(np.isinf(full.to_numpy(np.float32)), np.nan, full.to_numpy(np.float32))
    imp = pd.Series(m.booster_.feature_importance('gain'), index=names).sort_values(ascending=False)
    rep.add('top_gain_features', imp.head(40).round(1).to_dict())
    kept, c = R.l1_select(X_full, y, tr)
    rep.add('l1_selection', {'C': c, 'kept': len(kept), 'features': [names[i] for i in kept]})
    tree(X_full[:, kept], f'lgbm_l1_selected_{len(kept)}')
    for k in (30, 80):
        tree(X_full[:, [names.index(f) for f in imp.index[:k]]], f'lgbm_top{k}_gain')
    try:
        rec, sva, ste = R.fit_xgb(X_full, y, tr, va, te, 'xgboost_plus_all_history_tables')
        rep.result(rec); results[rec['name']] = (rec, sva, ste)
    except Exception as e:  # noqa: BLE001
        rep.log(f'xgboost skipped: {e!r}')
    if a.skip_seq:
        return

    # Installment-sequence encoder: last T paid installments per application, oldest first.
    ev = pd.DataFrame({'delay': ins.delay.clip(-60, 60) / 30, 'late': ins.late, 'paid_ratio': ins.paid_ratio.fillna(1),
                       'log_pay': np.log1p(ins.AMT_PAYMENT.clip(lower=0)), 'log_inst': np.log1p(ins.AMT_INSTALMENT.clip(lower=0)),
                       'days': ins.DAYS_ENTRY_PAYMENT / 365, 'version': ins.NUM_INSTALMENT_VERSION.clip(0, 5)})
    E = ev.to_numpy(np.float64)
    E = np.nan_to_num((E - np.nanmean(E, 0)) / (np.nanstd(E, 0) + 1e-6)).clip(-8, 8).astype(np.float32)
    T = a.seq_len
    row_of = pd.Series(np.arange(len(ids)), index=ids)
    keep = ins.from_end.to_numpy() < T
    rows = row_of.reindex(ins[KEY].to_numpy()[keep]).to_numpy()
    ok = ~np.isnan(rows)
    seq = np.full((len(y), T), -1, dtype=np.int64)
    seq[rows[ok].astype(int), T - 1 - ins.from_end.to_numpy()[keep][ok]] = np.flatnonzero(keep)[ok]
    rep.add('sequence', {'T': T, 'event_features': list(ev.columns), 'apps_with_history': int((seq[:, -1] >= 0).sum())})
    best_tree = max(results.values(), key=lambda r: r[0]['val_ap'])
    for arch in ('gru', 'transformer'):
        emb, score, rec = R.train_encoder(E, seq, y, tr, va, a.out, arch=arch, batch=512, log=rep.log)
        rep.result({'name': f'{arch}_T{T}_installments_finetuned_alone', 'val_ap': rec['best_val_ap'],
                    'test_ap': float(average_precision_score(y[te], score[te])),
                    'test_auc': float(roc_auc_score(y[te], score[te])), 'train': rec})
        rep.result(R.blend(y, va, te, best_tree[1], best_tree[2], score[va], score[te],
                           f'blend[{best_tree[0]["name"]} + {arch}_finetuned]'))
        Z = PCA(16, random_state=42).fit(emb[tr]).transform(emb).astype(np.float32)
        tree(np.hstack([X_full, Z]), f'lgbm_all_tables_plus_{arch}_pretrained_embedding16')
        tree(np.hstack([sets['app_plus_engineered'].to_numpy(np.float32), Z]),
             f'lgbm_app_plus_{arch}_pretrained_embedding16 (no installment stats)')
    rep.log(f'all done in {(time.monotonic() - t0) / 60:.1f} min')


if __name__ == '__main__':
    main()
