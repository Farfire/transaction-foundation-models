"""Nov 28: fixed-window walk-forward (out4b/win<T>, split window:T:24) vs the 10-month rolling-origin runs (out4a/roll<T>).
Per test year: AP, frauds caught in the top 0.1 % of rows, and first-fraud AP (each user's first fraud of the test year
is the only positive; that user's later frauds are dropped from the ranking). Reads Drive scores; no training.
Writes results/r4/window_summary.json.
"""
import json
import os
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score as ap

ROOT = Path(__file__).resolve().parents[1]
D = Path(os.environ.get("COLAB_DRIVE_DIR", Path.home() / "colab_drive"))  # synced Colab output folder


def first_fraud_mask(ids, y, user, minute):
    """True for each user's earliest fraud among ids (ties: first in id order)."""
    f = np.flatnonzero(y)
    o = f[np.lexsort((ids[f], minute[ids[f]], user[ids[f]]))]
    keep = np.zeros(len(ids), bool)
    keep[o[np.r_[True, user[ids[o]][1:] != user[ids[o]][:-1]]]] = True
    return keep


def metrics(ids, s, fraud, user, minute):
    y = fraud[ids].astype(int)
    budget = max(1, len(ids) // 1000)
    first = first_fraud_mask(ids, y, user, minute)
    k = (y == 0) | first
    return {"rows": len(ids), "frauds": int(y.sum()), "fraud_users": int(first.sum()), "ap": float(ap(y, s)),
            "top_0.1pct": int(y[np.argsort(-s, kind="stable")[:budget]].sum()), "budget": budget,
            "first_fraud_ap": float(ap(y[k], s[k]))}


def main():
    z = np.load(ROOT / "data/colab/ibm_events.npz")
    fraud, minute, user = z["fraud"], z["minute"].astype(np.int64), z["user"]
    # self-check: user 1 frauds at minutes 5, 3 -> only the minute-3 row is a first fraud
    t = first_fraud_mask(np.arange(4), np.array([1, 1, 0, 1]), np.array([1, 1, 2, 2]), np.array([5, 3, 1, 9]))
    assert t.tolist() == [False, True, False, True]
    out = {}
    for name, sub, tag in [*((f"window24_{t}", f"out4b/win{t}", "w512") for t in (2004, 2008, 2011, 2014, 2016)),
                           *((f"rolling10_{t}", f"out4a/roll{t}", "r512") for t in (2008, 2011, 2014, 2016))]:
        p = D / sub
        sc = p / f"scores_ft2_pre_{tag}_test.npy"
        if not sc.exists():
            print(name, "missing")
            continue
        e = metrics(np.load(p / "ids_test.npy"), np.load(sc), fraud, user, minute)
        e["val_ap"] = json.loads((p / f"result_ft2_pre_{tag}.json").read_text())["val"]["ap"]
        e["fit_rows"], e["fit_frauds"] = len(ids := np.load(p / "ids_train.npy")), int(fraud[ids].sum())
        out[name] = e
        print(f"{name:16s} fit {e['fit_rows']:>9,}/{e['fit_frauds']:>5}  val {e['val_ap']:.3f}  test {e['rows']:>9,}/{e['frauds']:>5} "
              f"AP {e['ap']:.3f}  top0.1% {e['top_0.1pct']}/{e['budget']}  first-fraud AP {e['first_fraud_ap']:.3f} ({e['fraud_users']} users)")
    (ROOT / "results/r4/window_summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
