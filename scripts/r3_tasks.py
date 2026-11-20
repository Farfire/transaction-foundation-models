"""P1 transfer tasks on IBM with frozen embeddings (pilot cohorts: fit 35k, choose on 25k, report on 100k test).

categorisation : target = MCC of the payment; MCC and industry removed from the target event (unknown tokens for
                 causal models, MASK for masked models). Baselines: majority class, merchant -> MCC lookup learned
                 before 2017-05-14, client habit. Metrics: accuracy, macro-F1, accuracy on rare MCCs.
recommendation : target = MCC of the next payment from strictly earlier history only. Baselines: popularity,
                 client habit (frequency then recency in the 16 previous payments). Metrics: HR@1/5/10, NDCG@10.
segmentation   : one vector per client from its test-period payments, first half (A) vs second half (B).
                 k-means k=8. Metrics: ARI stability A vs B, eta^2 of next-half log spend and of fraud exposure.
"""
import json

import numpy as np
import polars as pl
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, f1_score
from sklearn.preprocessing import StandardScaler

from r3_common import OUT, pilot
from tabformer import DATA, SEED, SPLITS

EMB = DATA / "r3emb"
RES = OUT / "tasks"


def load(tag):
    return [np.asarray(np.load(EMB / f"{tag}_{s}.npy", mmap_mode="r"), np.float32) for s in SPLITS]


def probe(x, y, classes):
    """Multinomial logistic on PCA-64 of the embedding, C chosen on validation accuracy."""
    pca = PCA(64, random_state=SEED).fit(x[0])
    sc = StandardScaler().fit(pca.transform(x[0]))
    z = [sc.transform(pca.transform(v)) for v in x]
    best = None
    for c in (.01, .1, 1):
        m = LogisticRegression(C=c, max_iter=400).fit(z[0], y[0])
        acc = (m.predict(z[1]) == y[1]).mean()
        if best is None or acc > best[0]:
            best = (acc, m, c)
    m = best[1]
    proba = np.zeros((len(z[2]), len(classes)))
    proba[:, m.classes_] = m.predict_proba(z[2])  # classes_ are already indices into `classes`
    return proba, best[2]


def cls_metrics(y, pred, rare):
    return {"accuracy": float((pred == y).mean()), "macro_f1": float(f1_score(y, pred, average="macro")),
            "rare_accuracy": float((pred[rare] == y[rare]).mean()), "rare_rows": int(rare.sum())}


def rank_metrics(y, scores):
    order = np.argsort(-scores, axis=1)
    pos = np.argmax(order == y[:, None], axis=1)
    return {"hr@1": float((pos < 1).mean()), "hr@5": float((pos < 5).mean()), "hr@10": float((pos < 10).mean()),
            "ndcg@10": float(np.where(pos < 10, 1 / np.log2(pos + 2), 0).mean())}


def main():
    RES.mkdir(exist_ok=True)
    ids, y_fraud, fields = pilot()
    mcc = [f[:, 3].astype(int) for f in fields]
    classes = np.unique(np.concatenate(mcc))
    lab = [np.searchsorted(classes, m) for m in mcc]
    freq = np.bincount(lab[0], minlength=len(classes)) / len(lab[0])
    rare = freq[lab[2]] < .005
    rows = np.load(OUT / "history" / "rows.npz")
    ev = np.load(OUT / "history" / "events.npz")
    hist = [ev["tokens"][np.searchsorted(ev["row"], np.maximum(rows[f"{s}_user"][:, -16:], 0))][:, :, 3].astype(int) for s in SPLITS]
    hvalid = [rows[f"{s}_user"][:, -16:] >= 0 for s in SPLITS]
    report = {"cohorts": {s: len(i) for s, i in zip(SPLITS, ids)}, "classes": int(len(classes))}

    # ---------------- categorisation
    cat = {"majority": cls_metrics(lab[2], np.full(len(lab[2]), np.argmax(freq)), rare)}
    corpus = np.load(DATA / "r3_corpus.npz")
    mtok, ctok = corpus["tokens"][:, 1].astype(int), corpus["tokens"][:, 3].astype(int)
    src = pl.scan_csv(DATA / "card_transaction.v1.csv", infer_schema_length=0).select(
        pl.col("Merchant Name"), pl.col("MCC")).unique().collect(engine="streaming")
    per = src.group_by("Merchant Name").agg(pl.col("MCC").n_unique().alias("k"))
    report["merchant_to_mcc"] = {"merchants": per.height, "merchants_with_one_mcc": int((per["k"] == 1).sum()),
                                 "max_mccs_per_merchant": int(per["k"].max()), "note": "full IBM file, raw Merchant Name"}
    test_rows = pl.read_parquet(DATA / "ibm_test.parquet", columns=["row_id", "Merchant Name", "MCC"])
    order = np.argsort(test_rows["row_id"].to_numpy())
    pos = order[np.searchsorted(test_rows["row_id"].to_numpy()[order], ids[2])]
    train_pairs = pl.scan_csv(DATA / "card_transaction.v1.csv", infer_schema_length=0).filter(
        pl.col("Year").cast(pl.Int32) * 10000 + pl.col("Month").cast(pl.Int32) * 100 + pl.col("Day").cast(pl.Int32) < 20170514
    ).group_by("Merchant Name", "MCC").len().sort("len", descending=True).unique("Merchant Name", keep="first").collect(engine="streaming")
    look = dict(zip(train_pairs["Merchant Name"].to_list(), train_pairs["MCC"].to_list()))
    names, true_mcc = test_rows["Merchant Name"].to_numpy()[pos], test_rows["MCC"].to_numpy()[pos]
    seen = np.array([n in look for n in names])
    hit = np.array([look.get(n) == m for n, m in zip(names, true_mcc)])
    cat["merchant_id_lookup"] = {"coverage": float(seen.mean()), "accuracy_on_seen": float(hit[seen].mean()),
                                 "accuracy_all_unseen_wrong": float(hit.mean())}
    habit = np.array([np.bincount(h[v], minlength=classes.max() + 1).argmax() if v.any() else classes[np.argmax(freq)]
                      for h, v in zip(hist[2], hvalid[2])])
    hp = np.searchsorted(classes, habit).clip(0, len(classes) - 1)
    cat["client_habit"] = cls_metrics(lab[2], np.where(classes[hp] == habit, hp, np.argmax(freq)), rare)
    for tag in ["user16_target_nomcc", *sorted(p.name[:-len("_train.npy")] for p in EMB.glob("fm_*_nomcc*user16_target_train.npy"))]:
        if all((EMB / f"{tag}_{s}.npy").exists() for s in SPLITS):
            proba, c = probe(load(tag), lab, classes)
            cat[tag] = cls_metrics(lab[2], proba.argmax(1), rare) | {"C": c}
            print("cat", tag, cat[tag], flush=True)
    report["categorisation"] = cat

    # ---------------- recommendation (next payment MCC from history only)
    rec = {"popularity": rank_metrics(lab[2], np.tile(freq, (len(lab[2]), 1)))}
    counts = np.zeros((len(lab[2]), len(classes)))
    for j in range(16):
        k = np.searchsorted(classes, hist[2][:, j]).clip(0, len(classes) - 1)
        ok = hvalid[2][:, j] & (classes[k] == hist[2][:, j])
        counts[np.flatnonzero(ok), k[ok]] += 1 + j / 100  # frequency, ties broken by recency
    rec["client_habit"] = rank_metrics(lab[2], counts + freq[None] * 1e-3)  # popularity fills empty histories
    for tag in ["user16_history", *sorted(p.name[:-len("_train.npy")] for p in EMB.glob("fm_*_next_user16_target_train.npy"))]:
        if all((EMB / f"{tag}_{s}.npy").exists() for s in SPLITS):
            proba, c = probe(load(tag), lab, classes)
            rec[tag] = rank_metrics(lab[2], proba) | {"C": c}
            rec[tag + "_plus_habit"] = rank_metrics(lab[2], np.log(proba + 1e-9) + np.log1p(counts))
            print("rec", tag, rec[tag], flush=True)
    report["recommendation"] = rec

    # ---------------- segmentation (clients, test-period halves)
    t = pl.read_parquet(DATA / "ibm_test.parquet", columns=["row_id", "User", "date", "Amount", "fraud"])
    t = t.with_columns(pl.col("Amount").str.replace_all(r"[$,]", "").cast(pl.Float64), pl.col("User").cast(pl.Int64))
    full = pl.read_parquet(DATA / "ibm_extension.parquet", columns=["User", "Year", "Month", "Day", "Amount", "fraud"]).with_columns(
        pl.date(pl.col("Year").cast(pl.Int32), pl.col("Month").cast(pl.Int8), pl.col("Day").cast(pl.Int8)).alias("date"),
        pl.col("Amount").str.replace_all(r"[$,]", "").cast(pl.Float64), pl.col("User").cast(pl.Int64)).drop("Year", "Month", "Day")
    allpay = pl.concat([t.drop("row_id"), full.select(t.drop("row_id").columns)])
    mid = allpay["date"].sort()[len(allpay) // 2]
    halves = {h: allpay.filter((pl.col("date") < mid) if h == "A" else (pl.col("date") >= mid)) for h in "AB"}

    def rfm(df, end):
        g = df.group_by("User").agg((pl.lit(end) - pl.col("date").max()).dt.total_days().alias("r"), pl.len().alias("f"),
                                    pl.col("Amount").abs().mean().log1p().alias("m"), pl.col("Amount").abs().sum().log1p().alias("spend"),
                                    pl.col("fraud").any().cast(pl.Int8).alias("fraud"))
        return g
    ra, rb = rfm(halves["A"], mid), rfm(halves["B"], allpay["date"].max())
    users = np.intersect1d(ra["User"].to_numpy(), rb["User"].to_numpy())
    test_meta = t.with_columns(pl.Series("i", np.arange(len(t)))).sort("row_id")
    tpos = np.searchsorted(test_meta["row_id"].to_numpy(), ids[2])
    tuser, tdate = test_meta["User"].to_numpy()[tpos], test_meta["date"].to_numpy()[tpos]
    half_of_row = np.where(tdate < np.datetime64(mid), "A", "B")

    def eta2(labels, value):
        """Share of variance explained by the segments (between-group / total sum of squares)."""
        mu = value.mean()
        between = sum((labels == k).sum() * (value[labels == k].mean() - mu) ** 2 for k in np.unique(labels))
        return float(between / ((value - mu) ** 2).sum())

    def segment(fa, fb, users_):
        sc = StandardScaler().fit(fa)
        a, b = sc.transform(fa), sc.transform(fb)
        ka = KMeans(8, n_init=10, random_state=SEED).fit(a)
        kb = KMeans(8, n_init=10, random_state=SEED).fit(b)
        nb = rb.filter(pl.col("User").is_in(users_)).sort("User")
        return {"clients": int(len(users_)), "ari_A_vs_B": float(adjusted_rand_score(ka.labels_, kb.labels_)),
                "ari_A_centroids_on_B": float(adjusted_rand_score(ka.predict(b), kb.labels_)),
                "eta2_next_half_spend": eta2(ka.labels_, nb["spend"].to_numpy()),
                "eta2_next_half_fraud": eta2(ka.labels_, nb["fraud"].to_numpy().astype(float))}
    seg = {}
    fa_rfm = ra.filter(pl.col("User").is_in(users)).sort("User").select("r", "f", "m").to_numpy()
    fb_rfm = rb.filter(pl.col("User").is_in(users)).sort("User").select("r", "f", "m").to_numpy()
    seg["rfm"] = segment(fa_rfm, fb_rfm, users)
    for tag in ["user16_target", *sorted(p.name[:-len("_test.npy")] for p in EMB.glob("fm_*_user16_target_test.npy")
                                         if "nomcc" not in p.name and "next" not in p.name)]:
        e = np.asarray(np.load(EMB / f"{tag}_test.npy", mmap_mode="r"), np.float32)
        z = PCA(16, random_state=SEED).fit_transform(e)
        means = {}
        for h in "AB":
            sel = half_of_row == h
            df = pl.DataFrame({"u": tuser[sel]}).with_columns(pl.Series("i", np.flatnonzero(sel)))
            agg = {u: z[g["i"].to_numpy()].mean(0) for (u,), g in df.group_by("u")}
            means[h] = agg
        common = np.array([u for u in users if u in means["A"] and u in means["B"]])
        seg[tag] = segment(np.stack([means["A"][u] for u in common]), np.stack([means["B"][u] for u in common]), common)
        seg[tag + "_rfm_same_clients"] = segment(
            ra.filter(pl.col("User").is_in(common)).sort("User").select("r", "f", "m").to_numpy(),
            rb.filter(pl.col("User").is_in(common)).sort("User").select("r", "f", "m").to_numpy(), common)
        print("seg", tag, seg[tag], flush=True)
    report["segmentation"] = seg | {"split_date": str(mid), "missing_label": "no external client label in the IBM card file; "
                                    "the Kaggle release (ealtman2019/credit-card-transactions) ships sd254_users.csv "
                                    "(age, income, FICO) which would give a supervised check"}
    (RES / "transfer_tasks.json").write_text(json.dumps(report, indent=2, default=float))


if __name__ == "__main__":
    main()
