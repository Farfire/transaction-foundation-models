"""P3: candidate explanations for a CatBoost AP around 0.35 (the reference protocol is not available).

H1 random row split instead of the chronological split (bursts of fraud on the same card leak across the split);
H2 test prevalence enriched like the NVIDIA 1M training sample (2.5 % instead of 0.11 %);
H3 another metric (best F1, precision at 100 alerts, ROC-AUC) read as "0.35";
H4 the 'Errors?' column (stage D of r3_trees.py).
Library-default CatBoost (native categories) and XGBoost (ordinal codes), the setup a notebook would most likely use.
"""
import json

import numpy as np
import pandas as pd
import polars as pl
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from r3_common import OUT
from r3_trees import CATS, RAW, RES as TREES
from tabformer import DATA, SEED


def metrics(y, s):
    p, r, _ = precision_recall_curve(y, s)
    f1 = (2 * p * r / np.maximum(p + r, 1e-12)).max()
    top = np.argsort(-s)[:100]
    return {"ap": float(average_precision_score(y, s)), "roc_auc": float(roc_auc_score(y, s)), "best_f1": float(f1),
            "precision_at_100": float(y[top].mean()), "rows": int(len(y)), "frauds": int(y.sum())}


def enriched(y, s, rate=.025, reps=20):
    """AP after down-sampling legitimate payments so that frauds make up `rate` of the test set."""
    rng = np.random.default_rng(SEED)
    pos, neg = np.flatnonzero(y), np.flatnonzero(~y.astype(bool))
    keep = int(len(pos) * (1 - rate) / rate)
    aps = [average_precision_score(y[i], s[i]) for i in (np.r_[pos, rng.choice(neg, keep, replace=False)] for _ in range(reps))]
    return {"prevalence": rate, "ap_mean": float(np.mean(aps)), "ap_std": float(np.std(aps))}


def fit_default(kind, xtr, ytr):
    if kind == "cat":
        return CatBoostClassifier(random_seed=SEED, thread_count=8, verbose=False, allow_writing_files=False,
                                  cat_features=[c for c in xtr.columns if c in CATS + ["Errors?"]]).fit(xtr, ytr)
    x = xtr.copy()
    return XGBClassifier(random_state=SEED, n_jobs=8, tree_method="hist").fit(x, ytr)


def encode(frames, kind):
    out = []
    for f in frames:
        g = f.copy()
        for c in [c for c in g.columns if c in CATS + ["Errors?"]]:
            g[c] = g[c].astype(str) if kind == "cat" else pd.Categorical(g[c].astype(str), categories=frames[0][c].astype(str).unique()).codes
        out.append(g)
    return out


def main():
    report = {}
    # H1: random split on a 2M-row random sample of the whole file
    src = pl.scan_csv(DATA / "card_transaction.v1.csv", infer_schema_length=0, row_index_name="row_id")
    n = 24_386_900
    pick = np.sort(np.random.default_rng(SEED).choice(n, 2_000_000, replace=False)).astype(np.uint32)
    df = src.join(pl.DataFrame({"row_id": pick}).lazy(), on="row_id", how="semi").collect(engine="streaming")
    df = df.with_columns(pl.col("Amount").str.replace_all(r"[$,]", "").cast(pl.Float32),
                         pl.col("Time").str.slice(0, 2).cast(pl.Int8).alias("Hour"),
                         pl.date(pl.col("Year").cast(pl.Int32), pl.col("Month").cast(pl.Int8), pl.col("Day").cast(pl.Int8)).dt.weekday().alias("Weekday"),
                         pl.col("Errors?").fill_null("none"), pl.col("Is Fraud?").is_in(["Yes", "1"]).alias("fraud")).to_pandas()
    y = df.fraud.to_numpy().astype(int)
    tr, te = train_test_split(np.arange(len(df)), test_size=.2, random_state=SEED, stratify=y)
    for cols, tag in ((RAW, "raw"), (RAW + ["Errors?"], "raw_errors")):
        for kind in ("cat", "xgb"):
            xtr, xte = encode([df.iloc[tr][cols], df.iloc[te][cols]], kind)
            m = fit_default(kind, xtr, y[tr])
            report[f"H1_random_split_{tag}_{kind}_default"] = metrics(y[te], m.predict_proba(xte)[:, 1])
            print(tag, kind, report[f"H1_random_split_{tag}_{kind}_default"], flush=True)
    # H2/H3 on the chronological models already fitted in stage A (scores saved with ids)
    for path in sorted(TREES.glob("A_*.npz")) + sorted(TREES.glob("D_*.npz")):
        z = np.load(path)
        yt, st = z["test_y"][:100_000], z["test_score"][:100_000]
        report[f"H2H3_{path.stem}_test100k"] = metrics(yt, st) | {"enriched": enriched(yt, st)}
        report[f"H2H3_{path.stem}_val"] = metrics(z["val_y"], z["val_score"])
    report["note"] = ("H1 sample: 2 000 000 rows drawn uniformly from the 24 386 900 (seed 42), 80/20 stratified random split; "
                      "library defaults: CatBoost 1000 iterations auto learning rate, XGBoost 100 trees depth 6 lr 0.3.")
    (OUT / "catboost_hypotheses.json").write_text(json.dumps(report, indent=2, default=float))


if __name__ == "__main__":
    main()
