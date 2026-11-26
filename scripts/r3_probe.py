"""XGBoost probe and score reports for r3_colab_train.py, run in its own process without torch (macOS OpenMP clash).

probe TAG: 12 fields + PCA-64 of each stream embedding (emb_TAG_*), XGBoost grid lr {.03,.1} x depth {6,8},
early stopping and choice on validation AP. report TAG: metrics of saved end-to-end scores (scores_TAG_*).
Writes WORK/result_*.json with validation, test 100k and test 2.44M metrics.
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, roc_auc_score

SPLITS = ("train", "val", "test")


def metrics(y, s):
    k = len(y) // 1000  # alert budget 0.1 %: 100 on 100k, 2 442 on 2.44M
    return {"ap": float(average_precision_score(y, s)), "roc_auc": float(roc_auc_score(y, s)),
            "fraud_caught": int(y[np.argsort(-s, kind="stable")[:k]].sum()), "alert_budget": k, "fraud_total": int(y.sum())}


def scored(y, s_val, s_test):
    return {"val": metrics(y["val"], s_val), "test100k": metrics(y["test"][:100_000], s_test[:100_000]), "test_full": metrics(y["test"], s_test)}


def log(work, msg, **kw):
    line = json.dumps({"t": time.strftime("%H:%M:%S"), "msg": msg, **kw}, default=float)
    print(line, flush=True)
    with open(work / "progress.log", "a") as f:
        f.write(line + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("probe", "report"))
    p.add_argument("tag")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    t0 = time.time()
    z = np.load(a.data)
    ids = {s: np.load(a.work / f"ids_{s}.npy") for s in SPLITS}
    y = {s: z["fraud"][ids[s]].astype(int) for s in SPLITS}
    if a.mode == "report":
        s = {sp: np.load(a.work / f"scores_{a.tag}_{sp}.npy") for sp in ("val", "test")}
        hist = json.loads((a.work / f"history_{a.tag}.json").read_text())
        r = {"candidate": a.tag, "history": hist, **scored(y, s["val"], s["test"])}
    else:
        tokens = z["tokens"]
        blocks = {s: [tokens[ids[s]].astype(np.float32)] for s in SPLITS}
        for g in ("user", "merchant"):
            emb = {s: np.load(a.work / f"emb_{a.tag}_{s}_{g}.npy", mmap_mode="r") for s in SPLITS}
            pca = PCA(64, random_state=42).fit(np.asarray(emb["train"][::4], np.float32))
            for s in SPLITS:
                e = emb[s]
                blocks[s].append(np.vstack([pca.transform(np.asarray(e[i:i + 500_000], np.float32)) for i in range(0, len(e), 500_000)]))
        x = {s: np.hstack(b) for s, b in blocks.items()}
        # Train (1991-2016) and validation (2017-18) differ: strong boosting overfits the old period (stops at 1 tree),
        # so the grid is weak learners + a random forest, with and without the user-id field (index 11, memorisable).
        dev = "cuda" if shutil.which("nvidia-smi") else "cpu"
        boost = {"raw_like": dict(learning_rate=.002, max_depth=8, subsample=.67, colsample_bytree=.95, min_child_weight=12),
                 "slow_wide": dict(learning_rate=.01, max_depth=6, subsample=.5, colsample_bytree=.5, min_child_weight=50)}
        trials, best = [], None
        for fset, keep in (("all_fields", slice(None)), ("no_user_id", [c for c in range(x["train"].shape[1]) if c != 11])):
            xs = {s: v[:, keep] for s, v in x.items()}
            models = {k: xgb.XGBClassifier(n_estimators=60 if a.quick else 3000, tree_method="hist", device=dev, eval_metric="aucpr",
                                           early_stopping_rounds=100, random_state=42, **v) for k, v in boost.items()}
            models["forest"] = xgb.XGBRFClassifier(n_estimators=30 if a.quick else 300, max_depth=10, subsample=.5, colsample_bynode=.5,
                                                   min_child_weight=20, tree_method="hist", device=dev, random_state=42)
            for name, m in models.items():
                kw = {} if name == "forest" else {"eval_set": [(xs["val"], y["val"])], "verbose": False}
                try:
                    m.fit(xs["train"], y["train"], **kw)
                except xgb.core.XGBoostError:  # GPU shared with training processes: out of memory -> CPU
                    m.set_params(device="cpu")
                    m.fit(xs["train"], y["train"], **kw)
                ap = average_precision_score(y["val"], m.predict_proba(xs["val"])[:, 1])
                trials.append({"model": name, "fields": fset, "trees": int(getattr(m, "best_iteration", m.n_estimators - 1)) + 1, "val_ap": ap})
                log(a.work, "probe trial", tag=a.tag, **trials[-1])
                if best is None or ap > best[0]:
                    best = (ap, m, xs)
        _, m, xs = best
        r = {"candidate": f"probe_{a.tag}", "trials": trials, "chosen": max(trials, key=lambda t: t["val_ap"]),
             **scored(y, m.predict_proba(xs["val"])[:, 1], m.predict_proba(xs["test"])[:, 1])}
    r["minutes"] = round((time.time() - t0) / 60, 1)
    (a.work / f"result_{r['candidate']}.json").write_text(json.dumps(r, indent=1, default=float))
    if a.mode == "probe":  # embeddings are ~8 GB per tag; the encoder checkpoint can regenerate them
        for f in a.work.glob(f"emb_{a.tag}_*.npy"):
            f.unlink()
    log(a.work, "RESULT", candidate=r["candidate"], val=r["val"]["ap"], test100k=r["test100k"]["ap"], test_full=r["test_full"]["ap"],
        top100=r["test100k"]["fraud_caught"], top2442=r["test_full"]["fraud_caught"])


if __name__ == "__main__":
    main()
