"""PaySim (Kaggle ealaxi/paysim1) as a fraud benchmark: known-issue checks + XGBoost baselines. Colab only.

Split: rows ordered by `step` (hour index), cut at step boundaries nearest the 70 % / 80 % row quantiles:
fit / validation / test. Number of trees chosen by early stopping on validation AP; test is a record.
Models: (a) raw columns with the balance columns, (b) raw columns without them, (c) (b) + account-history features
(strictly earlier steps of the same origin / destination account). The r3 GRU is not reused: its 6 252-token
TabFormer vocabulary does not fit, and most origin accounts have one transaction, so there is no sequence to read.
Usage: python paysim.py --csv PS_20174392719_1491204439457_log.csv --out /content/w4b/paysim
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score as ap

BAL = ["oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]


def history(df, key, prefix):
    """Counts / amount sums / hours since last, from strictly earlier steps of the same account (no same-hour rows)."""
    g = df.groupby(key, sort=False)
    gs = df.groupby([key, "step"], sort=False)
    n = g.cumcount() - gs.cumcount()
    amt = g.amount.cumsum() - gs.amount.cumsum()
    prev = g.step.shift()
    prev = prev.where(gs.cumcount() == 0).groupby([df[key], df.step]).transform("first")
    return pd.DataFrame({f"{prefix}_n": n, f"{prefix}_amt": amt, f"{prefix}_mean": amt / n.where(n > 0),
                         f"{prefix}_since": df.step - prev})


def fit(X, y, sp, name):
    m = xgb.XGBClassifier(n_estimators=2000, learning_rate=0.05, max_depth=8, subsample=0.8, colsample_bytree=0.8,
                          tree_method="hist", device="cuda", eval_metric="aucpr", early_stopping_rounds=100,
                          enable_categorical=True)
    m.fit(X[sp == 0], y[sp == 0], eval_set=[(X[sp == 1], y[sp == 1])], verbose=False)
    s = m.predict_proba(X)[:, 1]
    r = {"trees": int(m.best_iteration) + 1, "features": list(X.columns)}
    for k, part in ((1, "val"), (2, "test")):
        yy, ss = y[sp == k], s[sp == k]
        budget = max(1, len(yy) // 1000)
        r[part] = {"ap": float(ap(yy, ss)), "rows": int(len(yy)), "frauds": int(yy.sum()),
                   "top_0.1pct": int(yy[np.argsort(-ss, kind="stable")[:budget]].sum()), "budget": budget}
    print(name, json.dumps({k: r[k] for k in ("trees", "val", "test")}), flush=True)
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(a.csv).sort_values("step", kind="stable").reset_index(drop=True)
    y = df.isFraud.to_numpy()

    # ---------------------------------------------------------------- known issues
    fr = df[df.isFraud == 1]
    err_orig = df.oldbalanceOrg - df.amount - df.newbalanceOrig
    orig_counts, dest_counts = df.nameOrig.value_counts(), df.nameDest.value_counts()
    checks = {
        "rows": len(df), "frauds": int(y.sum()), "fraud_rate": float(y.mean()), "steps": int(df.step.max()),
        "fraud_by_type": fr.type.value_counts().to_dict(), "rows_by_type": df.type.value_counts().to_dict(),
        "isFlaggedFraud": {"flagged": int(df.isFlaggedFraud.sum()), "flagged_and_fraud": int((df.isFlaggedFraud & df.isFraud).sum()),
                           "recall": float((df.isFlaggedFraud & df.isFraud).sum() / y.sum())},
        "fraud_empties_origin": float(((fr.amount == fr.oldbalanceOrg) | (fr.newbalanceOrig == 0)).mean()),
        "legit_TRANSFER_CASHOUT_empties_origin": float((df[(df.isFraud == 0) & df.type.isin(["TRANSFER", "CASH_OUT"])].newbalanceOrig == 0).mean()),
        "fraud_dest_balances_both_zero": float(((fr.oldbalanceDest == 0) & (fr.newbalanceDest == 0) & (fr.amount > 0)).mean()),
        "legit_dest_balances_both_zero": float(((df.oldbalanceDest == 0) & (df.newbalanceDest == 0) & (df.isFraud == 0)).mean()),
        "orig_balance_error_nonzero": {"fraud": float((err_orig[df.isFraud == 1].abs() > 0.01).mean()),
                                       "legit": float((err_orig[df.isFraud == 0].abs() > 0.01).mean())},
        "origin_accounts": int(len(orig_counts)), "origin_accounts_seen_once": float((orig_counts == 1).mean()),
        "rows_whose_origin_seen_once": float(df.nameOrig.map(orig_counts).eq(1).mean()),
        "dest_accounts": int(len(dest_counts)), "rows_whose_dest_seen_more_than_once": float(df.nameDest.map(dest_counts).gt(1).mean()),
        "merchant_dest_share": float(df.nameDest.str.startswith("M").mean()),
        "frauds_per_step": {"mean": float(fr.groupby("step").size().mean()), "rows_per_step_min": int(df.groupby("step").size().min()),
                            "rows_per_step_max": int(df.groupby("step").size().max())},
    }
    print(json.dumps(checks, indent=1, default=int), flush=True)

    # ---------------------------------------------------------------- chronological split at step boundaries
    c70, c80 = (int(df.step.iloc[int(q * len(df))]) for q in (0.7, 0.8))
    sp = np.where(df.step < c70, 0, np.where(df.step < c80, 1, 2))
    checks["split"] = {"fit_steps": [1, c70 - 1], "val_steps": [c70, c80 - 1], "test_steps": [c80, int(df.step.max())],
                       **{f"{n}_rows": int((sp == k).sum()) for k, n in enumerate(("fit", "val", "test"))},
                       **{f"{n}_fraud_rate": float(y[sp == k].mean()) for k, n in enumerate(("fit", "val", "test"))}}
    print(checks["split"], flush=True)

    base = pd.DataFrame({"type": df.type.astype("category"), "amount": df.amount, "hour": df.step % 24})
    hist = pd.concat([history(df, "nameOrig", "orig"), history(df, "nameDest", "dest")], axis=1)
    res = {"checks": checks, "models": {}}
    res["models"]["isFlaggedFraud_rule"] = {"test": {"ap": float(ap(y[sp == 2], df.isFlaggedFraud[sp == 2]))}}
    for name, X in (("xgb_raw_with_balances", pd.concat([base, df[BAL]], axis=1)),
                    ("xgb_raw_no_balances", base),
                    ("xgb_no_balances_plus_history", pd.concat([base, hist], axis=1))):
        res["models"][name] = fit(X, y, sp, name)
        (a.out / "paysim_result.json").write_text(json.dumps(res, indent=1, default=int))
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
