"""P3: CatBoost vs XGBoost on the reference IBM protocol with equal tuning budgets.

train = data/ibm_train (1M, 24 924 frauds), val = data/ibm_val (100k, 87) + data/ibm_valx (400k, 328) from the same
validation period, test = ibm_test (100k, 112) and full test = ibm_test + ibm_extension (2 442 795, 2 724).
Equal budget: the same number of random configurations per model, tree count included in the search, no early stopping.
Configs chosen on validation AP only.
"""
import argparse
import json
from time import perf_counter

import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import average_precision_score

from fraud_signals import CACHE
from r3_common import OUT, digest, evaluate
from tabformer import DATA, SEED

RES = OUT / "trees"
CATS = ["User", "Card", "Use Chip", "Merchant Name", "Merchant City", "Merchant State", "Zip", "MCC"]
RAW = CATS + ["Amount", "Hour", "Weekday"]
GROUPS = {
    "card": [f"card_{s}" for s in ("n1h", "n24h", "n7d", "n30d", "gap", "amt30")],
    "user": [f"user_{s}" for s in ("n1h", "n24h", "n7d", "n30d", "gap", "amt30")],
    "merchant": [f"merchant_{s}" for s in ("n1h", "n24h", "n7d", "n30d", "gap", "amt30")],
    "novelty": ["familiarity"],
    "rates": ["merchant_rate", "merchant_history", "sector_rate", "sector_history", "clock_rate", "clock_history"],
}
EMB = [f"e{i}" for i in range(64)]
TOK = [f"t_{n}" for n in ("amount_bin", "merchant_hash", "industry", "mcc", "hour", "weekday", "month", "card", "chip",
                          "zip3", "state", "user")]


def add_tokens(df):
    """The 12 NVIDIA-encoded fields (the 0.2256 / 0.2433 reference inputs), split by split in table order."""
    cache = DATA / "r3_tokens.npy"
    if not cache.exists():
        from nvidia_port import raw_tokens
        parts = [raw_tokens(pd.read_parquet(DATA / f"ibm_{s}.parquet"))[:, 1:-1] for s in ("train", "val", "valx", "test", "extension")]
        np.save(cache, np.vstack(parts).astype(np.int16))
    t = np.load(cache)
    assert len(t) == len(df)
    for i, n in enumerate(TOK):
        df[n] = t[:, i]
    return df


def load():
    cache = DATA / "r3_tables.parquet"
    if cache.exists():
        return pl.read_parquet(cache).to_pandas()
    parts = []
    for split in ("train", "val", "valx", "test", "extension"):
        f = pl.read_parquet(DATA / f"ibm_{split}.parquet").with_columns(pl.lit(split).alias("split"))
        parts.append(f.select("row_id", "split", "fraud", "User", "Card", "Year", "Month", "Day", "Time", "Amount",
                              "Use Chip", "Merchant Name", "Merchant City", "Merchant State", "Zip", "MCC", "Errors?"))
    df = pl.concat(parts)
    df = df.with_columns(
        pl.col("Amount").str.replace_all(r"[$,]", "").cast(pl.Float32),
        pl.col("Time").str.slice(0, 2).cast(pl.Int8).alias("Hour"),
        pl.date(pl.col("Year").cast(pl.Int32), pl.col("Month").cast(pl.Int8), pl.col("Day").cast(pl.Int8)).dt.weekday().alias("Weekday"),
        pl.col("Errors?").fill_null("none"),
    )
    hist = pl.read_parquet(DATA / "r3_history_features.parquet")
    sig = pl.read_parquet(CACHE, columns=["row_id", *GROUPS["novelty"], *GROUPS["rates"]])
    df = df.join(hist, on="row_id", how="left").join(sig, on="row_id", how="left")
    assert df["card_n30d"].null_count() == 0
    # Current-payment NVIDIA embedding, PCA 64 fitted on the 1M training rows only.
    from r3_common import pca64
    mats = [np.load(DATA / f"ibm_{s}_embeddings.npy", mmap_mode="r") for s in ("train", "val", "valx", "test")]
    from sklearn.decomposition import PCA
    pca = PCA(n_components=64, svd_solver="randomized", random_state=SEED).fit(mats[0])
    ext = np.load(DATA / "ibm_extension_embeddings.npy", mmap_mode="r")
    z = [pca.transform(m) for m in mats] + [np.vstack([pca.transform(ext[i:i + 500_000]) for i in range(0, len(ext), 500_000)])]
    df = df.with_columns(pl.DataFrame(np.vstack(z).astype(np.float32), schema=EMB))
    df.write_parquet(cache)
    return df.to_pandas()


def matrix(df, cols, cats):
    x = df[cols].copy()
    if cats == "native":
        for c in [c for c in cols if c in TOK]:
            x[c] = x[c].astype(str)
    for c in [c for c in cols if c in CATS + ["Errors?"]]:
        if cats == "native":
            x[c] = x[c].astype(str)
        else:  # ordinal codes learned on train categories, unknown = -1
            x[c] = pd.Categorical(x[c].astype(str), categories=TRAIN_CATS[c]).codes.astype(np.int32)
    return x


def space(model, rng):
    if model == "xgb":
        return dict(n_estimators=int(rng.choice([3, 10, 30, 100, 300])), max_depth=int(rng.choice([4, 6, 8, 10])),
                    learning_rate=float(np.exp(rng.uniform(np.log(.003), np.log(.2)))),
                    min_child_weight=float(rng.choice([1, 5, 20])), subsample=float(rng.uniform(.6, 1)),
                    colsample_bytree=float(rng.uniform(.5, 1)), reg_lambda=float(rng.choice([.1, 1, 10])))
    return dict(iterations=int(rng.choice([3, 10, 30, 100, 300])), depth=int(rng.choice([4, 6, 8])),
                learning_rate=float(np.exp(rng.uniform(np.log(.003), np.log(.2)))),
                l2_leaf_reg=float(rng.choice([1, 3, 10])), random_strength=float(rng.choice([.5, 1, 2])))


def fit(model, cats, params, x, y):
    if model == "xgb":
        from xgboost import XGBClassifier
        m = XGBClassifier(**params, tree_method="hist", enable_categorical=cats == "native", max_cat_to_onehot=1,
                          random_state=SEED, n_jobs=8)
        m.fit(x[0], y[0], verbose=False)
        return m, params["n_estimators"]
    from catboost import CatBoostClassifier
    cf = [c for c in x[0].columns if x[0][c].dtype == object] if cats == "native" else []
    m = CatBoostClassifier(**params, random_seed=SEED, thread_count=8, verbose=False, allow_writing_files=False, cat_features=cf)
    m.fit(x[0], y[0])
    return m, params["iterations"]


def run(name, model, cats, cols, budget, df, fixed=None):
    path = RES / f"{name}.json"
    if path.exists():
        return json.loads(path.read_text())
    t0 = perf_counter()
    parts = [df[df.split.isin(s)] for s in (["train"], ["val", "valx"], ["test"], ["extension"])]
    y = [p.fraud.to_numpy().astype(int) for p in parts]
    x = [matrix(p, cols, cats) for p in parts]
    if model == "xgb" and cats == "native":  # pandas categories fixed on train, unseen values -> missing
        for c in [c for c in cols if c in TRAIN_CATS]:
            for p in x:
                p[c] = pd.Categorical(p[c], categories=TRAIN_CATS[c])
    rng = np.random.default_rng(SEED)
    trials, best = [], None
    configs = [fixed] if fixed else [space(model, rng) for _ in range(budget)]
    for params in configs:
        t = perf_counter()
        m, trees = fit(model, cats, params, x[:2], y[:2])
        ap = average_precision_score(y[1], m.predict_proba(x[1])[:, 1])
        trials.append({"params": params, "trees": trees, "val_ap": ap, "seconds": round(perf_counter() - t, 1)})
        print(name, trials[-1], flush=True)
        if best is None or ap > best[0]:
            best = (ap, m, params, trees)
    _, m, params, trees = best
    s = [m.predict_proba(p)[:, 1] for p in x[1:]]
    full_y, full_s = np.r_[y[2], y[3]], np.r_[s[1], s[2]]
    ids = [p.row_id.to_numpy() for p in parts]
    report = {"name": name, "model": model, "categories": cats, "columns": cols, "budget": len(configs),
              "chosen": {"params": params, "trees": trees}, "trials": trials,
              "cohorts": {k: {"rows": len(a), "frauds": int(a.sum()), "id_sha": digest(i)} for k, a, i in
                          zip(("train", "val", "test100k", "test_full"), (y[0], y[1], y[2], full_y), (ids[0], ids[1], ids[2], np.r_[ids[2], ids[3]]))},
              "val": evaluate(y[1], s[0]), "test": evaluate(y[2], s[1]), "test_full": evaluate(full_y, full_s),
              "seed": SEED, "seconds": round(perf_counter() - t0, 1)}
    path.write_text(json.dumps(report, indent=2, default=float))
    np.savez_compressed(path.with_suffix(".npz"), val_id=ids[1], val_y=y[1], val_score=s[0],
                        test_id=np.r_[ids[2], ids[3]], test_y=full_y, test_score=full_s)
    print("RESULT", name, report["val"]["ap"], report["test"]["ap"], report["test_full"]["ap"], report["test"]["fraud_caught"],
          report["test_full"]["fraud_caught"], flush=True)
    return report


TRAIN_CATS = {}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("prepare", "probe", "A", "B", "C", "D", "E", "F", "G", "H"))
    p.add_argument("--budget", type=int, default=16)
    a = p.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    df = load()
    if a.stage == "prepare":
        return
    tr = df[df.split == "train"]
    for c in CATS + ["Errors?"]:
        TRAIN_CATS[c] = pd.Index(tr[c].astype(str).unique())
    sets = {"S0_raw": RAW, "S1_raw_emb": RAW + EMB, "S2_all": RAW + EMB + sum(GROUPS.values(), [])}
    plans = {"xgb": "ordinal", "cat": "native"}
    if a.stage == "probe":
        for model, cats in plans.items():
            run(f"probe_{model}", model, cats, RAW, 1, df)
    if a.stage == "A":
        for fs, cols in sets.items():
            for model, cats in plans.items():
                run(f"A_{fs}_{model}_{cats}", model, cats, cols, a.budget, df)
    if a.stage == "B":  # swap category treatment, keep the tuned config of stage A
        for fs in ("S0_raw", "S1_raw_emb"):
            for model, cats, ref in (("xgb", "native", "ordinal"), ("cat", "ordinal", "native")):
                chosen = json.loads((RES / f"A_{fs}_{model}_{ref}.json").read_text())["chosen"]["params"]
                run(f"B_{fs}_{model}_{cats}", model, cats, sets[fs], 1, df, fixed=chosen)
    if a.stage == "C":  # add one group to S1 / remove one group from S2, tuned S2 config
        for model, cats in plans.items():
            chosen = json.loads((RES / f"A_S2_all_{model}_{cats}.json").read_text())["chosen"]["params"]
            for g, cols in GROUPS.items():
                run(f"C_S1_plus_{g}_{model}", model, cats, RAW + EMB + cols, 1, df, fixed=chosen)
                run(f"C_S2_minus_{g}_{model}", model, cats, [c for c in sets["S2_all"] if c not in cols], 1, df, fixed=chosen)
    if a.stage == "D":  # CatBoost hypotheses: the 'Errors?' column
        for fs in ("S0_raw", "S2_all"):
            for model, cats in plans.items():
                chosen = json.loads((RES / f"A_{fs}_{model}_{cats}.json").read_text())["chosen"]["params"]
                run(f"D_{fs}_errors_{model}", model, cats, sets[fs] + ["Errors?"], 1, df, fixed=chosen)

    if a.stage == "F":  # NVIDIA-encoded fields, same budget; CatBoost treats every token as a category
        df = add_tokens(df)
        hist = sum(GROUPS.values(), [])
        for fs, cols in (("T0_tokens", TOK), ("T1_tokens_emb", TOK + EMB), ("T2_tokens_all", TOK + EMB + hist)):
            for model, cats in plans.items():
                run(f"F_{fs}_{model}_{cats}", model, cats, cols, a.budget, df)
            run(f"F_{fs}_cat_ordinal", "cat", "ordinal", cols, a.budget, df)
    if a.stage == "G":  # prior configurations, not tuned here: NVIDIA RAW_PARAMS (no early stop) / CatBoost library defaults
        df = add_tokens(df)
        nv = dict(n_estimators=400, max_depth=8, learning_rate=.0023, colsample_bytree=.95, min_child_weight=12,
                  subsample=.673, reg_alpha=.01, reg_lambda=.001)
        cb = dict(iterations=1000, depth=6)
        hist = sum(GROUPS.values(), [])
        for fs, cols in (("T0_tokens", TOK), ("T1_tokens_emb", TOK + EMB), ("T2_tokens_all", TOK + EMB + hist),
                         ("S0_raw", RAW), ("S1_raw_emb", RAW + EMB)):
            run(f"G_{fs}_xgb_nvidia_params", "xgb", "ordinal", cols, 1, df, fixed=nv)
            run(f"G_{fs}_cat_defaults_native", "cat", "native", cols, 1, df, fixed=cb)
            run(f"G_{fs}_cat_defaults_ordinal", "cat", "ordinal", cols, 1, df, fixed=cb)
    if a.stage == "H":  # controlled history ablation on the encoded fields, tuned T2 config of each model fixed
        df = add_tokens(df)
        hist = sum(GROUPS.values(), [])
        for model, cats in plans.items():
            chosen = json.loads((RES / f"F_T2_tokens_all_{model}_{cats}.json").read_text())["chosen"]["params"]
            run(f"H_T0_plus_history_{model}", model, cats, TOK + hist, 1, df, fixed=chosen)
            for g, cols in GROUPS.items():
                run(f"H_T1_plus_{g}_{model}", model, cats, TOK + EMB + cols, 1, df, fixed=chosen)
                run(f"H_T2_minus_{g}_{model}", model, cats, [c for c in TOK + EMB + hist if c not in cols], 1, df, fixed=chosen)
    if a.stage == "E":  # identifiers removed (User, Merchant Name), same tuning budget as stage A
        for fs in ("S0_raw", "S1_raw_emb"):
            cols = [c for c in sets[fs] if c not in ("User", "Merchant Name")]
            for model, cats in plans.items():
                run(f"E_{fs}_noid_{model}_{cats}", model, cats, cols, a.budget, df)


if __name__ == "__main__":
    main()
