"""Matched Home Credit 2018 models on paid installments observed before application."""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from r3_berka_transfer import embed_histories, load_encoder

KEY = "SK_ID_CURR"
STATIC = ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE"]
HISTORY = ["n_events", "mean_paid", "std_paid", "mean_delay", "late_share",
           "paid_to_due", "latest_payment_day"]
SEED = 42


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--sample-size", type=int)
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(2)
    apps = pl.read_parquet(args.data / "apps.parquet", columns=[KEY, "TARGET", *STATIC]).sort(KEY)
    assert apps.height == apps[KEY].n_unique() and apps.height == 307_511
    if args.sample_size is not None:
        apps = apps.sample(n=args.sample_size, seed=SEED).sort(KEY)
    raw = pl.scan_parquet(str(args.data / "payments*.parquet")).select(
        KEY, "SK_ID_PREV", "NUM_INSTALMENT_NUMBER", "DAYS_ENTRY_PAYMENT",
        "DAYS_INSTALMENT", "AMT_PAYMENT", "AMT_INSTALMENT"
    )
    raw = raw.join(apps.select(KEY).lazy(), on=KEY, how="semi")
    timing = raw.select(
        pl.len().alias("raw_rows"),
        pl.col("DAYS_ENTRY_PAYMENT").is_null().sum().alias("missing_payment_day"),
        (pl.col("DAYS_ENTRY_PAYMENT") >= 0).sum().alias("application_day_or_later"),
    ).collect().row(0, named=True)
    recent = raw.filter(
        (pl.col("DAYS_ENTRY_PAYMENT") < 0) & pl.col("AMT_PAYMENT").is_finite()
        & pl.col("DAYS_INSTALMENT").is_finite() & pl.col("AMT_INSTALMENT").is_finite()
    ).sort([KEY, "DAYS_ENTRY_PAYMENT", "SK_ID_PREV", "NUM_INSTALMENT_NUMBER"]).group_by(
        KEY, maintain_order=True
    ).tail(8).collect()
    assert recent["DAYS_ENTRY_PAYMENT"].max() < 0
    history = recent.with_columns(
        (pl.col("DAYS_ENTRY_PAYMENT") - pl.col("DAYS_INSTALMENT")).alias("delay")
    ).group_by(KEY, maintain_order=True).agg(
        pl.len().alias("n_events"),
        pl.col("AMT_PAYMENT").mean().alias("mean_paid"),
        pl.col("AMT_PAYMENT").std(ddof=0).alias("std_paid"),
        pl.col("delay").mean().alias("mean_delay"),
        (pl.col("delay") > 0).mean().alias("late_share"),
        (pl.col("AMT_PAYMENT").sum() / pl.col("AMT_INSTALMENT").sum())
        .alias("paid_to_due"),
        pl.col("DAYS_ENTRY_PAYMENT").max().alias("latest_payment_day"),
        (pl.col("AMT_PAYMENT").rank(method="max") / pl.len()).alias("ranks"),
    )
    frame = apps.join(history, on=KEY, how="left", maintain_order="left")
    y = frame["TARGET"].to_numpy()
    static = frame.select(STATIC).to_numpy()
    agg = frame.select(HISTORY).to_numpy().astype(float)
    agg[~np.isfinite(agg)] = np.nan
    agg[:, 0] = np.nan_to_num(agg[:, 0])
    timing["applications_with_history"] = history.height
    timing["used_payment_rows"] = recent.height
    print(f"Timing and feature audit complete: {timing}", flush=True)

    device = torch.device(args.device)
    if args.device == "cuda":
        assert torch.cuda.is_available()
    encoder = load_encoder("causal", args.checkpoint, True, device)
    eligible = np.flatnonzero(agg[:, 0])
    ranks = frame["ranks"].to_list()
    ev = np.zeros((len(eligible), 8, 12), dtype=np.int64)
    valid = np.zeros((len(eligible), 8), dtype=bool)
    for i, row in enumerate(eligible):
        rank = ranks[row]
        ev[i, :len(rank), 0] = 5 + np.minimum((np.asarray(rank) * 7).astype(int), 6)
        valid[i, :len(rank)] = True
    z = np.zeros((len(y), encoder.out_dim), dtype=np.float32)
    for start in range(0, len(eligible), 8192):
        section = slice(start, start + 8192)
        z[eligible[section]] = embed_histories(encoder, ev[section], valid[section], device, 256)
        if start == 0:
            print("First embedding block complete", flush=True)

    build, te = train_test_split(np.arange(len(y)), test_size=.20, random_state=SEED, stratify=y)
    tr, va = train_test_split(build, test_size=.25, random_state=SEED, stratify=y[build])
    assert len(set(tr) | set(va) | set(te)) == len(y)
    summaries = np.column_stack((static, agg))
    raw_pipeline = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
    results, test_scores = {}, {}
    for name, x in (("application", static), ("plus_history", summaries),
                    ("plus_embedding", np.column_stack((summaries, z)))):
        if name == "plus_embedding":
            prep = ColumnTransformer([
                ("numeric", raw_pipeline, slice(0, summaries.shape[1])),
                ("embedding", make_pipeline(PCA(n_components=8, random_state=SEED),
                                            StandardScaler()), slice(summaries.shape[1], None)),
            ])
        else:
            prep = raw_pipeline
        train = prep.fit_transform(x[tr])
        val, test = prep.transform(x[va]), prep.transform(x[te])
        candidates = []
        for c in (.01, .1, 1.):
            model = LogisticRegression(C=c, max_iter=500).fit(train, y[tr])
            candidates.append((average_precision_score(y[va], model.decision_function(val)), c, model))
        ap, c, model = max(candidates, key=lambda row: row[0])
        score = model.decision_function(test)
        test_scores[name] = score
        results[name] = {"c": c, "val_ap": ap, "test_ap": average_precision_score(y[te], score),
                         "test_roc_auc": roc_auc_score(y[te], score)}
        print(f"{name} complete: {results[name]}", flush=True)

    # Paired bootstrap: each model sees the same sampled test cases.
    rng = np.random.default_rng(SEED)
    diffs = []
    for _ in range(200):
        take = rng.integers(len(te), size=len(te))
        a, b = [average_precision_score(y[te][take], test_scores[k][take])
                for k in ("plus_embedding", "plus_history")]
        diffs.append(a - b)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "timing": timing, "device": args.device, "sample_size": args.sample_size,
        "static_features": STATIC, "history_features": HISTORY,
        "splits": {k: {"rows": len(i), "positive": int(y[i].sum())}
                   for k, i in (("train", tr), ("validation", va), ("test", te))},
        "models": results, "embedding_minus_history_ap_bootstrap_95": np.quantile(diffs, [.025, .975]).tolist(),
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
