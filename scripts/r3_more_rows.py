"""Does the best pilot recipe gain from more training rows? GRU L=8 customer + merchant embeddings + 12 fields, XGBoost.

Same recipe as r3_seq_eval.py variant gru_user8_merchant8 (PCA-64 per branch fit on the training rows, XGBoost
RAW_PARAMS with early stopping on validation AUC). Only the training rows change: random subsets of the 1M train
sample (seed 42). Validation = val + valx (500k, 415 frauds), test = 100k + extension (2 442 795, 2 724).
"""
import json
import sys
from time import perf_counter

import numpy as np
from sklearn.decomposition import PCA

from r3_common import OUT, digest, evaluate
from tabformer import DATA, RAW_PARAMS, SEED, train_xgb

E = DATA / "r3emb"
H = OUT / "history"
RES = OUT / "more_rows"


def fields(ids, events):
    return events["tokens"][np.searchsorted(events["row"], ids)].astype(np.float32)


def main(sizes):
    RES.mkdir(exist_ok=True)
    big, small = np.load(H / "rows_big.npz"), np.load(H / "rows.npz")
    ev_big, ev_small = dict(np.load(H / "events_big.npz")), dict(np.load(H / "events.npz"))
    tr_id, va_id = big["btrain_id"], big["bval_id"]
    te_id = np.r_[small["test_id"], small["extension_id"]]
    import polars as pl
    lab = pl.concat([pl.read_parquet(DATA / f"ibm_{s}.parquet", columns=["row_id", "fraud"]) for s in ("train", "val", "valx", "test", "extension")])
    label = dict(zip(lab["row_id"].to_numpy().tolist(), lab["fraud"].to_numpy().astype(int).tolist()))
    y = [np.array([label[i] for i in ids]) for ids in (tr_id, va_id, te_id)]
    emb = {c: [np.load(E / f"fm_gru_{c}8_target_{s}.npy", mmap_mode="r") for s in ("btrain", "bval")]
           + [np.r_[np.load(E / f"fm_gru_{c}8_target_test.npy"), np.load(E / f"fm_gru_{c}8_target_extension.npy")]] for c in ("user", "merchant")}
    f = [fields(tr_id, ev_big), fields(va_id, ev_big), fields(te_id, ev_small)]
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(tr_id))
    for n in sizes:
        path = RES / f"rows_{n}.json"
        if path.exists():
            continue
        t0 = perf_counter()
        pick = np.sort(perm[:n])
        blocks = []
        for c in ("user", "merchant"):
            pca = PCA(64, random_state=SEED).fit(np.asarray(emb[c][0][pick], np.float32))
            blocks.append([pca.transform(np.asarray(emb[c][0][pick], np.float32)), pca.transform(np.asarray(emb[c][1], np.float32)),
                           np.vstack([pca.transform(np.asarray(emb[c][2][i:i + 500_000], np.float32)) for i in range(0, len(te_id), 500_000)])])
        x = [np.column_stack([f[0][pick], blocks[0][0], blocks[1][0]]), np.column_stack([f[1], blocks[0][1], blocks[1][1]]),
             np.column_stack([f[2], blocks[0][2], blocks[1][2]])]
        m = train_xgb(x, [y[0][pick], y[1]], RAW_PARAMS)
        s = [m.predict_proba(x[1])[:, 1], m.predict_proba(x[2])[:, 1]]
        r = {"train_rows": n, "train_frauds": int(y[0][pick].sum()), "trees": int(m.best_iteration) + 1,
             "cohorts": {"val": {"rows": len(va_id), "frauds": int(y[1].sum())},
                         "test100k": {"id_sha": digest(te_id[:100_000]), "frauds": int(y[2][:100_000].sum())},
                         "test_full": {"id_sha": digest(te_id), "frauds": int(y[2].sum())}},
             "val": evaluate(y[1], s[0]), "test": evaluate(y[2][:100_000], s[1][:100_000]), "test_full": evaluate(y[2], s[1]),
             "seed": SEED, "seconds": round(perf_counter() - t0, 1)}
        path.write_text(json.dumps(r, indent=2, default=float))
        print("RESULT", n, r["trees"], round(r["val"]["ap"], 4), round(r["test"]["ap"], 4), round(r["test_full"]["ap"], 4),
              r["test"]["fraud_caught"], r["test_full"]["fraud_caught"], flush=True)


if __name__ == "__main__":
    main([int(v) for v in sys.argv[1:]] or [35_000, 100_000, 300_000, 1_000_000])
