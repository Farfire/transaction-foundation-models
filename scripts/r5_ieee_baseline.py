"""Chronological IEEE-CIS baseline, with validation-only model selection."""
import argparse
import json
from pathlib import Path
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--transactions', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--max-minutes', type=int, default=90)
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    df = pd.read_csv(args.transactions, low_memory=False)
    assert {'TransactionID', 'TransactionDT', 'isFraud', 'TransactionAmt'} <= set(df)
    assert len(df) == 590540 and not df['TransactionID'].duplicated().any()
    df = df.sort_values(['TransactionDT', 'TransactionID'], kind='stable').reset_index(drop=True)
    y = df.pop('isFraud').to_numpy(dtype=np.int8)
    times = df.pop('TransactionDT').to_numpy()
    a, b = np.quantile(times, [.6, .8])
    train, val, test = times < a, (times >= a) & (times < b), times >= b
    assert times[train].max() < times[val].min() and times[val].max() < times[test].min()
    assert all(len(np.unique(y[s])) == 2 for s in (train, val, test))
    drop = [c for c in df.columns if c == 'TransactionID' or c.startswith('card')
            or c.startswith('addr') or c.endswith('emaildomain')]
    df.drop(columns=drop, inplace=True)
    for c in df.select_dtypes(include=['object']).columns:
        categories = pd.Index(df.loc[train, c].dropna().unique())
        df[c] = pd.Categorical(df[c], categories=categories).codes.astype(np.float32)
    X = df.astype(np.float32).replace([np.inf, -np.inf], np.nan)
    assert X.shape[0] == len(y) and 'TransactionID' not in X and 'isFraud' not in X
    metadata = {'split': 'transaction time, 60/20/20 by time quantiles; ties remain together',
                'counts': {k: {'rows': int(s.sum()), 'fraud': int(y[s].sum())}
                           for k, s in [('train', train), ('validation', val), ('test', test)]},
                'feature_count': int(X.shape[1]), 'excluded_explicit_ids': drop,
                'warning': 'anonymized features may encode identifiers or unavailable information; audit pending',
                'validation_runs': [], 'test': None}
    path = args.output_dir / 'metrics.json'
    def save():
        tmp = path.with_suffix('.tmp'); tmp.write_text(json.dumps(metadata, indent=2) + '\n'); tmp.replace(path)
    save()
    best_ap = -1
    configs = [(15, 0.04), (31, 0.04), (63, 0.04), (31, 0.02)]
    for i, (leaves, rate) in enumerate(configs):
        if i and time.monotonic() - started > args.max_minutes * 60:
            break
        model = lgb.LGBMClassifier(n_estimators=1200, learning_rate=rate, num_leaves=leaves,
                  min_child_samples=100, random_state=42, n_jobs=args.threads, verbosity=-1)
        model.fit(X.loc[train], y[train], eval_set=[(X.loc[val], y[val])], eval_metric='auc',
                  callbacks=[lgb.early_stopping(60, first_metric_only=True, verbose=False)])
        score = model.predict_proba(X.loc[val])[:, 1]
        ap = float(average_precision_score(y[val], score))
        record = {'num_leaves': leaves, 'learning_rate': rate, 'iterations': int(model.best_iteration_),
                  'average_precision': ap, 'roc_auc': float(roc_auc_score(y[val], score))}
        metadata['validation_runs'].append(record)
        if ap > best_ap:
            best_ap, best = ap, model
            best.booster_.save_model(str(args.output_dir / 'best_model.txt'))
            metadata['selected_validation_run'] = i
        save()
        print('completed validation run', i+1, 'of', len(configs), flush=True)
    score = best.predict_proba(X.loc[test])[:, 1]
    metadata['test'] = {'average_precision': float(average_precision_score(y[test], score)),
                        'roc_auc': float(roc_auc_score(y[test], score))}
    save()
    print('test complete', flush=True)


if __name__ == '__main__':
    main()
