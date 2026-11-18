"""Select fraud tree models by validation AP on fixed chronological IBM splits."""
from __future__ import annotations

import argparse
import json
from time import perf_counter

import numpy as np
import pandas as pd
import polars as pl
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier

from fraud_signals import CACHE, DAY, packed
from nvidia_port import ALL_STATES, raw_tokens
from tabformer import DATA, RAW_PARAMS, RESULTS, SEED, SPLITS, frames, measure, save_scores

OUT = RESULTS / "nvidia_catboost_sweep"
TOKEN_NAMES = (
    "amount_bin", "merchant_hash", "industry", "mcc_token", "hour", "weekday",
    "month", "card", "chip", "zip3", "state_token", "user",
)


def features(parts, ids):
    base, rich = [], []
    for frame in parts:
        tokens = pd.DataFrame(raw_tokens(frame)[:, 1:-1].astype("int32"), columns=TOKEN_NAMES)
        amount = frame["Amount"].str.replace("$", "", regex=False).astype("float32")
        state = frame["Merchant State"].fillna("UNKNOWN")
        country = state.where(~state.isin(ALL_STATES), "US")
        country = country.where(~state.isin(["ONLINE", "UNKNOWN", "XX"]), "UNKNOWN")
        zip_code = pd.to_numeric(frame["Zip"], errors="coerce").astype("float32")
        location = pd.DataFrame({
            "amount": amount,
            "minute_of_hour": frame["Time"].str[-2:].astype("int32"),
            "day_of_month": frame["Day"].astype("int32"),
            "country": country,
            "foreign": (country != "US").astype("int32"),
            "zip_missing": zip_code.isna().astype("int32"),
        })
        base.append(tokens)
        rich.append(pd.concat([tokens, location], axis=1))

    records = pl.scan_parquet(CACHE)
    cols = [c for c in records.collect_schema().names() if c not in ("minute", "fraud", "hour", "weekday", "amount")]
    past = records.select(cols).collect()
    lookup = pd.Index(past["row_id"].to_numpy())
    history = past.drop("row_id").to_pandas()
    historic = []
    for frame, split_ids in zip(rich, ids):
        matches = lookup.get_indexer(split_ids)
        assert (matches >= 0).all()
        earlier = history.iloc[matches].reset_index(drop=True)
        historic.append(pd.concat([frame, earlier], axis=1))
    return {"tokens": base, "geo": rich, "history": historic}


def geographic_history(frames, ids):
    source = pl.scan_csv(DATA / "card_transaction.v1.csv", infer_schema_length=0)
    past = source.select(
        pl.col("User").cast(pl.Int16).alias("user"),
        pl.col("Card").cast(pl.Int8).alias("card"),
        pl.col("Merchant State").fill_null("UNKNOWN").cast(pl.Categorical).to_physical().alias("state"),
        pl.concat_str(pl.col("Merchant State").fill_null("UNKNOWN"), pl.col("Merchant City").fill_null("UNKNOWN"))
        .cast(pl.Categorical).to_physical().alias("city"),
        (pl.datetime(
            *(pl.col(c).cast(pl.Int16) for c in ("Year", "Month", "Day")),
            pl.col("Time").str.slice(0, 2).cast(pl.Int8), pl.col("Time").str.slice(-2, 2).cast(pl.Int8),
        ).dt.epoch("s") // 60).cast(pl.Int32).alias("ts"),
    ).collect(engine="streaming")
    user, card, state, city, time = [c.to_numpy() for c in past]
    print("Indexed geographic events", len(time), flush=True)
    assert time.max() < (1 << 26)
    chosen = np.concatenate(ids)
    ts = time[chosen]

    def counts(kind, group):
        keys = np.sort(packed(group, time))
        at = group[chosen]
        before = np.searchsorted(keys, packed(at, ts))
        ever = before - np.searchsorted(keys, packed(at, np.zeros_like(ts)))
        recent = before - np.searchsorted(keys, packed(at, np.maximum(0, ts - 30 * DAY)))
        return {f"{kind}_ever": np.log1p(ever).astype("float32"),
                f"{kind}_30d": np.log1p(recent).astype("float32")}

    extra = {}
    extra.update(counts("account_country", user.astype(np.int64) * (int(state.max()) + 1) + state))
    extra.update(counts("account_city", user.astype(np.int64) * (int(city.max()) + 1) + city))
    card_group = user.astype(np.int64) * 16 + card
    assert card.min() >= 0 and card.max() < 16
    extra.update(counts("card_country", card_group * (int(state.max()) + 1) + state))

    start = 0
    result = []
    for frame in frames:
        end = start + len(frame)
        result.append(pd.concat([frame, pd.DataFrame({column: value[start:end] for column, value in extra.items()})],
                                axis=1))
        start = end
    return result


def cat_candidate(inputs, labels, depth, rate, rounds, policy, categorical, pos_weight, sample_weight):
    candidates = [Pool(x, y, cat_features=categorical, thread_count=4, weight=weight)
                  for x, y, weight in zip(inputs, labels, (sample_weight, None, None))]
    params = dict(iterations=rounds, depth=depth, learning_rate=rate, random_seed=SEED,
                  thread_count=4, eval_metric="PRAUC", grow_policy=policy,
                  one_hot_max_size=12, max_ctr_complexity=1, scale_pos_weight=pos_weight,
                  allow_writing_files=False, verbose=False)
    if policy == "Lossguide":
        params["max_leaves"] = 64
    start = perf_counter()
    model = CatBoostClassifier(**params)
    model.fit(candidates[0], eval_set=candidates[1], use_best_model=False)
    best_ap, best_trees = -1., 0
    for trees, prob in enumerate(model.staged_predict_proba(candidates[1], eval_period=2, thread_count=4), start=1):
        ap = average_precision_score(labels[1], prob[:, 1])
        if ap > best_ap:
            best_ap, best_trees = ap, min(rounds, trees * 2)
    if policy == "SymmetricTree":
        model.shrink(best_trees)
    elif best_trees != rounds:
        model = CatBoostClassifier(**(params | {"iterations": best_trees}))
        model.fit(candidates[0])
    ap = average_precision_score(labels[1], model.predict_proba(candidates[1])[:, 1])
    assert np.isclose(ap, best_ap, rtol=1e-6)
    return model, candidates, start, best_trees, params


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--novelty-only", action="store_true")
    mode.add_argument("--recency-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    parts = frames()
    ids = [p.row_id.to_numpy() for p in parts]
    y = [p.fraud.to_numpy() for p in parts]
    assert [(len(a), int(a.sum())) for a in y] == [(1_000_000, 24_924), (100_000, 87), (100_000, 112)]
    with np.load(RESULTS / "ibm_shared_fields_combined.npz") as baseline:
        for idx, split in enumerate(SPLITS[1:], start=1):
            assert np.array_equal(ids[idx], baseline[f"{split}_id"])
            assert np.array_equal(y[idx], baseline[f"{split}_y"])
    sets = features(parts, ids)
    sample_weight = None
    if args.recency_only:
        train_day = parts[0]["date"].to_numpy(dtype="datetime64[D]").astype(np.int32)
        sample_weight = (0.02 + np.exp2((train_day - train_day.max()) / 545.)).astype("float32")
        sets = {"history": sets["history"]}
    del parts
    if args.novelty_only:
        sets = {"novelty": geographic_history(sets["history"], ids)}
    print("Prepared token, raw geography, and strict historical inputs", flush=True)
    categories = {}
    for group, items in sets.items():
        if "country" in items[0]:
            cat = sorted(items[0]["country"].unique())
            mapping = {v: i for i, v in enumerate(cat)}
            for a in items:
                a["country"] = a["country"].map(mapping).fillna(-1).astype("int32")
        categories[group] = [c for c in ("country", "chip", "state_token", "mcc_token") if c in items[0]]

    selection = {}
    configs = (
        ("tokens_depth6", "tokens", 6, .05, 80, "SymmetricTree", False, 1.),
        ("geo_depth6", "geo", 6, .06, 100, "SymmetricTree", False, 1.),
        ("geo_depth8", "geo", 8, .04, 100, "SymmetricTree", False, 1.),
        ("geo_native", "geo", 6, .06, 100, "SymmetricTree", True, 1.),
        ("history_depth6", "history", 6, .05, 100, "SymmetricTree", False, 1.),
        ("history_native", "history", 7, .06, 100, "SymmetricTree", True, 1.),
        ("geo_lossguide", "geo", 7, .06, 70, "Lossguide", False, 1.),
        ("geo_upweight", "geo", 6, .05, 100, "SymmetricTree", False, 3.),
    )
    if args.novelty_only:
        configs = (
            ("novelty_depth6", "novelty", 6, .06, 100, "SymmetricTree", False, 1.),
            ("novelty_depth8", "novelty", 8, .04, 100, "SymmetricTree", False, 1.),
            ("novelty_lossguide", "novelty", 7, .06, 75, "Lossguide", False, 1.),
        )
    if args.recency_only:
        configs = (
            ("recent_depth3", "history", 3, .075, 120, "SymmetricTree", False, 1.),
            ("recent_depth6", "history", 6, .055, 120, "SymmetricTree", False, 1.),
            ("recent_depth8", "history", 8, .05, 80, "SymmetricTree", False, 1.),
        )
    prefix = "novelty_" if args.novelty_only else "recency_" if args.recency_only else ""
    best = None
    for name, group, depth, rate, rounds, policy, native, weight in configs:
        model, matrices, start, trees, params = cat_candidate(
            sets[group], y, depth, rate, rounds, policy, categories[group] if native else [], weight, sample_weight,
        )
        val_score = average_precision_score(y[1], model.predict_proba(matrices[1])[:, 1])
        selection[name] = {"val_ap": val_score, "trees": trees, "group": group,
                           "params": params, "categorical": native}
        print(name, "validation AP", val_score, "trees", trees, flush=True)
        (OUT / f"{prefix}validation.json").write_text(json.dumps(selection, indent=2))
        if best is None or val_score > best[0]:
            best = (val_score, name, group, model, matrices, start, trees)
    _, name, group, model, matrices, start, trees = best
    cat = save_scores(name, model, matrices, y, ids, start, trees, f"nvidia_catboost_sweep/{prefix}cat")
    chosen = [a.to_numpy(dtype="float32") for a in sets[group]]
    start = perf_counter()
    other = XGBClassifier(**(RAW_PARAMS | {"n_estimators": 150, "learning_rate": .05}),
                          random_state=SEED, n_jobs=4, tree_method="hist", early_stopping_rounds=20,
                          eval_metric="aucpr")
    other.fit(chosen[0], y[0], sample_weight=sample_weight, eval_set=[(chosen[1], y[1])], verbose=False)
    xgb = save_scores(group, other, chosen, y, ids, start, other.best_iteration + 1, f"nvidia_catboost_sweep/{prefix}xgb")
    result = {"winner": name, "features": list(sets[group][0].columns), "catboost": cat, "xgboost": xgb}
    if args.recency_only:
        result["recency_weights"] = {"calendar_half_life_days": 545, "weight_floor": 0.02}
    (OUT / f"{prefix}summary.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
