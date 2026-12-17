"""Exploratory chronological feature selection for completed Berka loans."""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import r3_berka_foundation as berka
from r4_berka_timing import FEATURES


def bic_forward(x, y):
    """Greedy training-only BIC selection, including an intercept-only model."""
    n = len(y)
    selected = []
    p = np.full(n, np.mean(y))
    best = 2 * n * log_loss(y, p, labels=[0, 1]) + np.log(n)
    while True:
        candidates = []
        for j in range(x.shape[1]):
            if j in selected:
                continue
            columns = selected + [j]
            model = make_pipeline(StandardScaler(), LogisticRegression(penalty=None, max_iter=5000))
            model.fit(x[:, columns], y)
            pred = model.predict_proba(x[:, columns])[:, 1]
            score = 2 * n * log_loss(y, pred, labels=[0, 1]) + (len(columns) + 1) * np.log(n)
            candidates.append((float(score), j))
        score, j = min(candidates)
        if score >= best:
            return selected, float(best)
        selected.append(j)
        best = score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    tx, loans, accounts = berka.read_data()
    _, _, _, x, _, y = berka.histories_and_aggregates(tx, loans, accounts)
    dates = loans['d']
    cutoff = dates[int(.8 * len(y))]
    maturity = loans.select(pl.col('d').dt.offset_by(pl.col('duration').cast(pl.String) + pl.lit('mo')))['d']
    train = ((dates < cutoff) & (maturity < cutoff)).to_numpy()
    test = (dates >= cutoff).to_numpy()
    assert train.sum() == 77 and y[train].sum() == 9
    assert test.sum() == 47 and y[test].sum() == 3
    selected, bic = bic_forward(x[train], y[train])
    results = {}
    configs = {'loan_terms': (list(range(3)), None), 'all_22': (list(range(22)), None),
               'bic_selected': (selected, None), 'l1_fixed_C_1': (list(range(22)), 'l1'),
               'pca_fixed_4': (list(range(22)), 'pca')}
    for name, (cols, kind) in configs.items():
        if not cols:
            score = np.full(int(test.sum()), y[train].mean())
            active = []
        else:
            steps = [StandardScaler()]
            if kind == 'pca':
                steps.append(PCA(n_components=4, random_state=42))
            steps.append(LogisticRegression(penalty='l1' if kind == 'l1' else 'l2',
                         solver='liblinear', C=1, max_iter=5000, random_state=42))
            model = make_pipeline(*steps).fit(x[train][:, cols], y[train])
            score = model.predict_proba(x[test][:, cols])[:, 1]
            active = [FEATURES[cols[j]] for j in range(len(cols))
                      if kind != 'pca' and abs(model[-1].coef_[0, j]) > 1e-8]
        results[name] = {'average_precision': float(average_precision_score(y[test], score)),
                         'roc_auc': float(roc_auc_score(y[test], score)),
                         'input_features': [FEATURES[i] for i in cols], 'nonzero_features': active}
        print(name, 'complete', flush=True)
    output = {'cutoff': str(cutoff), 'train': {'loans': int(train.sum()), 'positives': int(y[train].sum())},
              'test': {'loans': int(test.sum()), 'positives': int(y[test].sum())},
              'bic_training': bic, 'results': results,
              'caveat': 'Exploratory reused holdout; maturity is only a proxy for outcome availability; no test selection.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + '\n')


if __name__ == '__main__':
    main()
