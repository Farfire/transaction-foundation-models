"""Rank-average ensembles of the end-to-end fine-tuned models of the "recent" protocol (same validation and test rows).

Candidates: every out/<run>/scores_<tag>_{val,test}.npy of a recent-split run in the Colab output synced to Drive.
Greedy forward selection (with replacement) on validation AP only; test reported for the record.
Writes results/r3/overnight_ensemble.json.
"""
import os
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

OUT = Path(os.environ.get("COLAB_DRIVE_DIR", Path.home() / "colab_drive")) / "out"  # synced Colab output folder
DATA = Path(__file__).resolve().parents[1] / "data/colab/ibm_events.npz"
CUT = 25_331_040  # 2018-03-01 UTC, as in r3_colab_train.py
LATE = 25_506_720  # 2018-07-01 UTC: second half of validation, the slice closest to the test period


def metrics(y, s):
    k = len(y) // 1000
    return {"ap": float(average_precision_score(y, s)), "fraud_caught": int(y[np.argsort(-s, kind="stable")[:k]].sum())}


def main(runs):
    z = np.load(DATA)
    m, f = z["minute"], z["fraud"]
    vp = np.flatnonzero((m >= int(z["train_end"])) & (m < int(z["test_start"])))
    val_ids = vp[m[vp] >= CUT]
    y_val = f[val_ids].astype(int)
    late = m[val_ids] >= LATE
    y_test = f[np.r_[z["test_id"], z["ext_id"]]].astype(int)
    cands = {}
    for run in runs:
        for p in sorted((OUT / run).glob("scores_*_val.npy")):
            tag = p.name[len("scores_"):-len("_val.npy")]
            sv, st = np.load(p), np.load(p.with_name(f"scores_{tag}_test.npy"))
            assert len(sv) == len(y_val) and len(st) == len(y_test)
            cands[f"{run}/{tag}"] = (rankdata(sv) / len(sv), rankdata(st) / len(st))
    single = {k: {"val": metrics(y_val, v[0]), "val_late": metrics(y_val[late], v[0][late]), "test100k": metrics(y_test[:100_000], v[1][:100_000]), "test_full": metrics(y_test, v[1])}
              for k, v in cands.items()}
    out = {"single_models": single}
    for name, mask in (("full_validation", np.ones_like(late)), ("late_validation", late)):
        chosen, best = [], -1.0
        for _ in range(8):  # greedy forward selection (with replacement) on validation AP
            scores = {k: average_precision_score(y_val[mask], np.mean([cands[c][0][mask] for c in chosen + [k]], 0)) for k in cands}
            k = max(scores, key=scores.get)
            if scores[k] <= best + 1e-4:
                break
            chosen.append(k)
            best = scores[k]
        sv, st = (np.mean([cands[c][i] for c in chosen], 0) for i in (0, 1))
        out[f"ensemble_{name}"] = {"members": chosen, "val": metrics(y_val, sv), "val_late": metrics(y_val[late], sv[late]),
                                   "test100k": metrics(y_test[:100_000], st[:100_000]), "test_full": metrics(y_test, st)}
    (Path(__file__).resolve().parents[1] / "results/r3/overnight_ensemble.json").write_text(json.dumps(out, indent=1))
    for k, v in sorted(single.items(), key=lambda kv: -kv[1]["val_late"]["ap"]):
        print(f"{k:42s} val {v['val']['ap']:.4f}  val_late {v['val_late']['ap']:.4f}  100k {v['test100k']['ap']:.4f}  2.44M {v['test_full']['ap']:.4f}  top2442 {v['test_full']['fraud_caught']}")
    for name in ("full_validation", "late_validation"):
        e = out[f"ensemble_{name}"]
        print("ENSEMBLE", name, sorted(set(e["members"])), {k: round(e[k]["ap"], 4) for k in ("val", "val_late", "test100k", "test_full")},
              "top100", e["test100k"]["fraud_caught"], "top2442", e["test_full"]["fraud_caught"])


if __name__ == "__main__":
    main(sys.argv[1:] or sorted(p.name for p in OUT.glob("recent*") if p.is_dir()))
