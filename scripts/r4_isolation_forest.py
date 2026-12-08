"""Fit an ID-free Isolation Forest on earlier IBM transactions and score fixed cohorts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from joblib import parallel_backend
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score


NUMERIC = ("amount", "online", "error", "newm", "newc")
FEATURES = (*NUMERIC, "hour", "weekday")


def feature_matrix(columns, minute, rows):
    time = minute[rows]
    return np.column_stack(
        [*(columns[name][rows] for name in NUMERIC),
         (time // 60) % 24, (time // 1440 + 3) % 7]
    ).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data/colab"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()

    with np.load(args.input_dir / "ibm_events.npz") as events:
        minute, fraud = events["minute"], events["fraud"]
        train_end, test_start = int(events["train_end"]), int(events["test_start"])
        test = np.concatenate((events["test_id"], events["ext_id"])).astype(np.int64)
    digest = hashlib.sha256(test.tobytes()).hexdigest()[:16]
    assert digest == "aaa9fb34a6a63301"
    assert len(test) == 2_442_795 and int(fraud[test].sum()) == 2724
    assert minute[test].min() >= test_start > train_end
    with np.load(args.input_dir / "ibm_numeric.npz") as numeric:
        columns = {name: numeric[name] for name in NUMERIC}
    assert all(len(column) == len(minute) for column in columns.values())

    train = np.flatnonzero(minute < train_end)
    fit = np.random.default_rng(args.seed).choice(train, 200_000, replace=False)
    validation = np.flatnonzero((minute >= train_end) & (minute < test_start))
    model = IsolationForest(n_estimators=100, max_samples=256, random_state=args.seed,
                            n_jobs=args.jobs)
    model.fit(feature_matrix(columns, minute, fit))

    def measure(rows):
        with parallel_backend("threading", n_jobs=args.jobs):
            scores = -model.score_samples(feature_matrix(columns, minute, rows))
        return {"rows": len(rows), "frauds": int(fraud[rows].sum()),
                "ap": average_precision_score(fraud[rows], scores),
                "roc_auc": roc_auc_score(fraud[rows], scores)}

    result = {"features": FEATURES, "fit_rows": len(fit), "seed": args.seed,
              "n_estimators": 100, "max_samples": 256, "test_digest": digest,
              "validation": measure(validation), "test": measure(test)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
