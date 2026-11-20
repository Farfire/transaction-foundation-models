"""P4: which history helps? Fixed pilot heads on the pilot cohorts (35k fit / 25k val / 100k test).

Each variant = 12 NVIDIA field tokens + PCA-64 (fit on the 35k train rows) of each embedding branch, optionally
scalar cosine / PCA-64 difference between the current-payment and history-only embeddings, optionally explicit
history features. Heads: XGBoost RAW_PARAMS (pilot) and CatBoost (pilot config). Full test (2 442 795) is scored
when every branch has extension embeddings.
"""
import argparse
import json
from time import perf_counter

import numpy as np
import polars as pl
from catboost import CatBoostClassifier
from sklearn.decomposition import PCA

from r3_common import OUT, SEQ, digest, evaluate, pilot
from tabformer import DATA, RAW_PARAMS, SEED, SPLITS, train_xgb

EMB = DATA / "r3emb"
RES = OUT / "sequences"
HIST = ["card_n1h", "card_n24h", "card_n7d", "card_n30d", "card_gap", "card_amt30", "user_n1h", "user_n24h", "user_n7d",
        "user_n30d", "user_gap", "user_amt30", "merchant_n1h", "merchant_n24h", "merchant_n7d", "merchant_n30d",
        "merchant_gap", "merchant_amt30"]


def path(tag, split):
    own = EMB / f"{tag}_{split}.npy"  # same-run extraction preferred; legacy pilot file as fallback
    legacy = {"merchant16_target": SEQ / f"{split}_merchant.npy"}
    return legacy[tag] if tag in legacy and not own.exists() else own


def branch(tag, splits):
    return [np.load(path(tag, s), mmap_mode="r") for s in splits]


def have(tag, split):
    return path(tag, split).exists()


VARIANTS = {
    # name: (embedding branches, extras)
    "fields_only": ([], []),
    "current_L0": (["user0_target"], []),
    "card16": (["card16_target"], []),
    "user16": (["user16_target"], []),
    "merchant16": (["merchant16_target"], []),
    "user16_merchant16": (["user16_target", "merchant16_target"], []),
    "card16_merchant16": (["card16_target", "merchant16_target"], []),
    "card16_user16_merchant16": (["card16_target", "user16_target", "merchant16_target"], []),
    **{f"user{L}_merchant{L}": ([f"user{L}_target", f"merchant{L}_target"], []) for L in (4, 8, 32)},
    **{f"user16w{w}_merchant16w{w}": ([f"user16_w{m}_target", f"merchant16_w{m}_target"], [])
       for w, m in (("24h", 1440), ("7d", 10080), ("30d", 43200))},
    # two embeddings: current payment + strictly earlier history
    "two_concat": (["user0_target", "user16_history", "merchant16_history"], []),
    "two_cosine": ([], ["cos:user0_target|user16_history", "cos:user0_target|merchant16_history"]),
    "two_diff": ([], ["diff:user0_target|user16_history", "diff:user0_target|merchant16_history"]),
    "two_concat_cos_diff": (["user0_target", "user16_history", "merchant16_history"],
                            ["cos:user0_target|user16_history", "cos:user0_target|merchant16_history",
                             "diff:user0_target|user16_history", "diff:user0_target|merchant16_history"]),
    "explicit_history": ([], ["hist"]),
    "user16_merchant16_explicit": (["user16_target", "merchant16_target"], ["hist"]),
}


for _f in sorted(EMB.glob("fm_*_user16_target_train.npy")):  # small pretrained models: both contexts
    _m = _f.name[:-len("_user16_target_train.npy")]
    VARIANTS[_m] = ([f"{_m}_user16_target", f"{_m}_merchant16_target"], [])


G = "fm_gru"  # P4 replayed with the event-level GRU (cheap enough for the 2.44M test)
VARIANTS.update({
    **{f"gru_user{L}_merchant{L}": ([f"{G}_user{L}_target", f"{G}_merchant{L}_target"], []) for L in (0, 4, 8, 32)},
    "gru_card16": ([f"{G}_card16_target"], []), "gru_user16": ([f"{G}_user16_target"], []),
    "gru_merchant16": ([f"{G}_merchant16_target"], []),
    "gru_card16_merchant16": ([f"{G}_card16_target", f"{G}_merchant16_target"], []),
    "gru_card16_user16_merchant16": ([f"{G}_card16_target", f"{G}_user16_target", f"{G}_merchant16_target"], []),
    **{f"gru_user32w{w}_merchant32w{w}": ([f"{G}_user32_w{m}_target", f"{G}_merchant32_w{m}_target"], [])
       for w, m in (("24h", 1440), ("7d", 10080), ("30d", 43200))},
    "gru_two_concat": ([f"{G}_user0_target", f"{G}_user16_history", f"{G}_merchant16_history"], []),
    "gru_two_cosine": ([], [f"cos:{G}_user0_target|{G}_user16_history", f"cos:{G}_user0_target|{G}_merchant16_history"]),
    "gru_two_diff": ([], [f"diff:{G}_user0_target|{G}_user16_history", f"diff:{G}_user0_target|{G}_merchant16_history"]),
    "gru_user16_merchant16_explicit": ([f"{G}_user16_target", f"{G}_merchant16_target"], ["hist"]),
})


def needed_tags(spec):
    tags = list(spec[0])
    for e in spec[1]:
        if ":" in e:
            tags += e.split(":")[1].split("|")
    return tags


def blocks(spec, splits, ids):
    out = [[] for _ in splits]
    for tag in spec[0]:
        a = branch(tag, splits)
        pca = PCA(n_components=64, svd_solver="randomized", random_state=SEED).fit(np.asarray(a[0], np.float32))
        for i, m in enumerate(a):
            out[i].append(np.vstack([pca.transform(np.asarray(m[j:j + 400_000], np.float32)) for j in range(0, len(m), 400_000)]))
    for e in spec[1]:
        if e == "hist":
            h = pl.read_parquet(DATA / "r3_history_features.parquet", columns=["row_id", *HIST])
            hv = h.select(HIST).to_numpy()
            order = np.argsort(h["row_id"].to_numpy())
            rows = h["row_id"].to_numpy()[order]
            for i, rid in enumerate(ids):
                k = np.searchsorted(rows, rid)
                assert np.array_equal(rows[k], rid)
                out[i].append(hv[order[k]])
            continue
        kind, pair = e.split(":")
        a, b = (branch(t, splits) for t in pair.split("|"))
        if kind == "cos":
            for i, (u, v) in enumerate(zip(a, b)):
                u, v = np.asarray(u, np.float32), np.asarray(v, np.float32)
                out[i].append(((u * v).sum(1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)))[:, None])
        else:
            d = [np.asarray(u, np.float32) - np.asarray(v, np.float32) for u, v in zip(a, b)]
            pca = PCA(n_components=64, svd_solver="randomized", random_state=SEED).fit(d[0])
            for i, m in enumerate(d):
                out[i].append(pca.transform(m))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only", nargs="*")
    p.add_argument("--full", action="store_true", help="also score the full 2.44M test when available")
    a = p.parse_args()
    RES.mkdir(exist_ok=True)
    ids, y, fields = pilot()
    ev = np.load(OUT / "history" / "events.npz")
    rows = np.load(OUT / "history" / "rows.npz")
    ext_id = rows["extension_id"]
    for name, spec in VARIANTS.items():
        if a.only and name not in a.only:
            continue
        tags = needed_tags(spec)
        if not all(have(t, s) for t in tags for s in SPLITS):
            print("skip (missing embeddings)", name, flush=True)
            continue
        full = a.full and all(have(t, "extension") for t in tags)
        out_path = RES / f"{name}{'_full' if full else ''}.json"
        if out_path.exists():
            continue
        t0 = perf_counter()
        splits = list(SPLITS) + (["extension"] if full else [])
        ids_all = ids + ([ext_id] if full else [])
        f_all = fields + ([ev["tokens"][np.searchsorted(ev["row"], ext_id)].astype(np.float32)] if full else [])
        y_all = list(y)
        if full:  # align extension labels with ext_id order
            e = pl.read_parquet(DATA / "ibm_extension.parquet", columns=["row_id", "fraud"])
            k = np.argsort(e["row_id"].to_numpy())
            pos = k[np.searchsorted(e["row_id"].to_numpy()[k], ext_id)]
            assert np.array_equal(e["row_id"].to_numpy()[pos], ext_id)
            y_all.append(e["fraud"].to_numpy()[pos].astype(int))
        extra = blocks(spec, splits, ids_all)
        x = [np.column_stack([f, *b]) if b else f for f, b in zip(f_all, extra)]
        report = {"variant": name, "branches": spec[0], "extras": spec[1], "features": int(x[0].shape[1]),
                  "cohorts": {s: {"rows": len(v), "frauds": int(v.sum()), "id_sha": digest(i)} for s, v, i in zip(splits, y_all, ids_all)},
                  "seed": SEED}
        scores = {}
        xgb = train_xgb(x[:3], y[:3], RAW_PARAMS)
        cat = CatBoostClassifier(depth=5, learning_rate=.05, iterations=100, eval_metric="PRAUC", random_seed=SEED, od_type="Iter",
                                 od_wait=25, use_best_model=True, verbose=False, thread_count=8, allow_writing_files=False)
        cat.fit(x[0], y[0], eval_set=(x[1], y[1]))
        import pandas as pd

        def framed(v):  # 12 encoded fields as native categories, the rest numeric
            f = pd.DataFrame(v)
            f[list(range(12))] = f[list(range(12))].astype(int)
            return f
        xn = [framed(v) for v in x]
        catn = CatBoostClassifier(depth=5, learning_rate=.05, iterations=100, eval_metric="PRAUC", random_seed=SEED, od_type="Iter",
                                  od_wait=25, use_best_model=True, verbose=False, thread_count=8, allow_writing_files=False,
                                  cat_features=list(range(12)))
        catn.fit(xn[0], y[0], eval_set=(xn[1], y[1]))
        for head, m, xx in (("xgb", xgb, x), ("cat", cat, x), ("catn", catn, xn)):
            s = [m.predict_proba(v)[:, 1] for v in xx[1:]]
            r = {"val": evaluate(y[1], s[0]), "test": evaluate(y[2], s[1])}
            if full:
                r["test_full"] = evaluate(np.r_[y_all[2], y_all[3]], np.r_[s[1], s[2]])
            report[head] = r
            scores[f"{head}_val"], scores[f"{head}_test"] = s[0], np.concatenate(s[1:])
        report["trees"] = {"xgb": int(xgb.best_iteration + 1), "cat": int(cat.get_best_iteration() + 1),
                           "catn": int(catn.get_best_iteration() + 1)}
        report["seconds"] = round(perf_counter() - t0, 1)
        out_path.write_text(json.dumps(report, indent=2, default=float))
        np.savez_compressed(out_path.with_suffix(".npz"), val_id=ids[1], test_id=np.concatenate(ids_all[2:]), **scores)
        print("RESULT", name, *[f'{h} {report[h]["test"]["ap"]:.4f} {report[h]["test"]["fraud_caught"]}' for h in ("xgb", "cat", "catn")],
              "full" if full else "", flush=True)


if __name__ == "__main__":
    main()
