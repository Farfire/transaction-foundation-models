"""Chronological static baseline on Home Credit Credit Risk Model Stability."""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Only request-time numeric fields. The mirror warns that some other fields
# can reflect refreshes after the decision.
FEATURES = ["loan_amount", "annuity", "goods_price", "down_payment", "n_payments",
            "main_income", "declared_income", "loan_to_income", "annuity_to_income"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    frame = pl.read_parquet(args.data, columns=["case_id", "WEEK_NUM", "target", *FEATURES])
    assert frame.height == 1_526_659 and frame["case_id"].n_unique() == frame.height
    week, y = frame["WEEK_NUM"].to_numpy(), frame["target"].to_numpy()
    x = frame.select(FEATURES).to_numpy().astype(float)
    x[~np.isfinite(x)] = np.nan
    train, val, test = week < 64, (week >= 64) & (week < 78), week >= 78
    assert (week.min(), week.max()) == (0, 91) and set(y) == {0, 1}
    print("Cohort validated", flush=True)

    def score(split, prediction):
        labels = y[split]
        return {"ap": average_precision_score(labels, prediction),
                "roc_auc": roc_auc_score(labels, prediction)}

    candidates = {"logistic": {}, "boosting": {}}
    results = {}
    for family, options in (("logistic", [.1, 1.]), ("boosting", [7, 15])):
        for option in options:
            if family == "logistic":
                model = make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                      StandardScaler(), LogisticRegression(C=option, max_iter=500))
            else:
                model = HistGradientBoostingClassifier(max_leaf_nodes=option, max_iter=150,
                                                       early_stopping=False, random_state=42)
            model.fit(x[train], y[train])
            candidates[family][option] = (score(val, model.predict_proba(x[val])[:, 1]), model)
        chosen = max(options, key=lambda opt: candidates[family][opt][0]["ap"])
        validation, model = candidates[family][chosen]
        results[family] = {"chosen": chosen, "validation": validation,
                           "test": score(test, model.predict_proba(x[test])[:, 1])}
        print(f"{family} complete", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "features": FEATURES, "models": results,
        "splits": {name: {"weeks": [int(week[mask].min()), int(week[mask].max())],
                          "rows": int(mask.sum()), "defaults": int(y[mask].sum())}
                   for name, mask in (("train", train), ("val", val), ("test", test))},
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
