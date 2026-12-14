"""Audit decision timing and explain held-out Berka logistic scores."""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import r3_berka_foundation as berka


FEATURES = [
    "loan amount", "loan term", "monthly payment", "prior transaction count",
    "mean balance", "minimum balance", "balance variation", "mean transaction",
    "transaction amount variation", "total inflows", "total outflows",
    "negative balance count", "last balance", "account age",
    *[f"{days}d {name}" for days in (90, 180)
      for name in ("transaction count", "inflows", "outflows", "mean balance")],
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tx, loans, accounts = berka.read_data()
    ev, _, valid, x, _, y = berka.histories_and_aggregates(tx, loans, accounts)
    assert x.shape == (234, len(FEATURES)) and y.sum() == 31
    assert (ev[..., [1, 2, 3, 4, 7, 8, 9, 10, 11]] == 0).all()
    assert np.isfinite(x).all()

    audit = loans.join(
        tx.select("account_id", pl.col("d").alias("tx_date")), on="account_id"
    ).group_by("loan_id").agg(
        (pl.col("tx_date") < pl.col("d")).sum().alias("prior"),
        (pl.col("tx_date") == pl.col("d")).sum().alias("same_day"),
    )
    prior = loans.select("loan_id").join(audit, on="loan_id", maintain_order="left")["prior"]
    np.testing.assert_array_equal(prior.to_numpy(), x[:, 3])
    dates = loans["d"]
    maturity = loans.select(pl.col("d").dt.offset_by(
        pl.col("duration").cast(pl.String) + pl.lit("mo")
    ))["d"]
    timing = {"loans_with_same_day_transactions": int((audit["same_day"] > 0).sum()),
              "same_day_transactions_excluded": int(audit["same_day"].sum()),
              "loans_with_no_history": int((x[:, 3] == 0).sum()),
              "encoder_rows_max": int(min(valid.sum(axis=(1, 2)).max(), 8)),
              "unique_linked_accounts": loans["account_id"].n_unique(),
              "chronological": {}}
    for share in (.60, .80):
        cutoff = dates[int(len(y) * share)]
        before = (dates < cutoff).to_numpy()
        mature = before & (maturity < cutoff).to_numpy()
        timing["chronological"][str(share)] = {
            "cutoff": cutoff.isoformat(),
            "before": [int(before.sum()), int(y[before].sum())],
            "scheduled_mature_before": [int(mature.sum()), int(y[mature].sum())],
            "after": [int((~before).sum()), int(y[~before].sum())],
        }
    print("Timing audit complete", flush=True)

    scores, examples = {}, []
    folds = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=5,
                                        random_state=berka.SEED).split(x, y))
    for name, data in (("loan_terms", x[:, :3]), ("all_aggregates", x)):
        metrics = []
        for f, (tr, te) in enumerate(folds):
            model = GridSearchCV(
                make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000)),
                {"logisticregression__C": [.001, .01, .1, 1, 10]},
                scoring="average_precision",
                cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=berka.SEED),
            ).fit(data[tr], y[tr])
            s = model.decision_function(data[te])
            metrics.append((average_precision_score(y[te], s), roc_auc_score(y[te], s)))
            if name == "all_aggregates" and f == 0:
                scale, logistic = model.best_estimator_.steps
                for target in (0, 1):
                    j = int(np.flatnonzero(y[te] == target)[0])
                    contribution = scale[1].transform(data[te[j:j + 1]])[0] * logistic[1].coef_[0]
                    intercept = float(logistic[1].intercept_[0])
                    assert np.isclose(intercept + contribution.sum(), s[j])
                    order = np.argsort(-np.abs(contribution))[:3]
                    examples.append({"status": "B" if target else "A", "score": float(s[j]),
                                     "intercept": intercept, "top_terms": [
                                         {"feature": FEATURES[k], "raw": float(data[te[j], k]),
                                          "log_odds_contribution": float(contribution[k])}
                                         for k in order]})
        values = np.array(metrics)
        scores[name] = {"ap": float(values[:, 0].mean()), "ap_fold_sd": float(values[:, 0].std()),
                        "roc_auc": float(values[:, 1].mean())}
        print(f"{name} complete", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"timing": timing, "scores": scores,
                                       "first_fold_examples": examples}, indent=2) + "\n")


if __name__ == "__main__":
    main()
