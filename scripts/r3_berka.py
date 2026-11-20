"""P2 external: Czech bank (PKDD'99 Berka) credit risk with the same model families as on IBM.

Target: loan status B or D (unpaid / in debt) = 1, A or C = 0; one row per loan (682, 76 positives).
Only transactions dated strictly before the loan date are used. Chronological split on loan date:
first 60 % train, next 20 % validation (choices), last 20 % test. Pretraining corpus: all transactions of accounts
without a loan plus transactions before the loan date of accounts with a loan (no post-decision behaviour).
Methods: hand-made aggregates (baseline), causal flat decoder (NVIDIA recipe), PRAGMA/TabBERT-like hierarchical
masked model, CoLES contrastive GRU; heads chosen on validation.
"""
import json
from time import perf_counter

import numpy as np
import polars as pl
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

import r3_fm as fm
from r3_common import OUT
from tabformer import DATA, SEED

RAW = DATA / "external" / "berka_raw" / "extracted"
RES = OUT / "berka"
EPOCH = 19930101


def day(col):
    return ((pl.col(col) // 10000 + 1900) * 10000 + pl.col(col) % 10000).cast(pl.Utf8).str.strptime(pl.Date, "%Y%m%d")


def tables():
    t = pl.read_csv(RAW / "trans.asc", separator=";", infer_schema_length=200000, null_values=[])
    t = t.with_columns(day("date").alias("d"), pl.col(["operation", "k_symbol", "bank"]).fill_null("")).sort(["account_id", "d", "trans_id"])
    loans = pl.read_csv(RAW / "loan.asc", separator=";").with_columns(day("date").alias("d"),
                                                                      pl.col("status").is_in(["B", "D"]).cast(pl.Int8).alias("bad"))
    acc = pl.read_csv(RAW / "account.asc", separator=";").with_columns(day("date").alias("opened"))
    return t, loans.sort("d"), acc


def tokenize(t, edges):
    cols, off = [], 5

    def emit(codes, n):
        nonlocal off
        assert codes.min() >= 0 and codes.max() < n
        cols.append(codes + off)
        off += n

    for c in ("type", "operation", "k_symbol", "bank"):
        cats = sorted(t[c].unique().to_list())
        emit(t[c].replace_strict({v: i for i, v in enumerate(cats)}).to_numpy(), len(cats))
    emit(np.searchsorted(edges["amount"], t["amount"].to_numpy()), len(edges["amount"]) + 1)
    emit(np.searchsorted(edges["balance"], t["balance"].to_numpy()), len(edges["balance"]) + 1)
    emit(t["d"].dt.weekday().to_numpy() - 1, 7)
    emit(t["d"].dt.month().to_numpy() - 1, 12)
    emit(t["d"].dt.day().to_numpy() - 1, 31)
    gap = t.select((pl.col("d") - pl.col("d").shift(1).over("account_id")).dt.total_days().fill_null(-1)).to_series().to_numpy()
    emit(np.searchsorted([0, 1, 2, 4, 8, 15, 32], gap, side="right"), 8)
    emit((t["balance"].to_numpy() < 0).astype(int), 2)
    emit(t["account"].is_not_null().to_numpy().astype(int), 2)
    assert off < fm.MASK
    return np.stack(cols, 1).astype(np.uint16)


def windows(tok, minutes, acc_rows, n_windows=4):
    """Last 4 x 17 events before the decision, newest window last; left padded."""
    ev = np.zeros((n_windows, fm.EV, 12), np.int64)
    mins = np.zeros((n_windows, fm.EV), np.int64)
    valid = np.zeros((n_windows, fm.EV), bool)
    rows = acc_rows[-n_windows * fm.EV:]
    for w in range(n_windows):
        end = max(0, len(rows) - (n_windows - w - 1) * fm.EV)
        chunk = rows[max(0, end - fm.EV):end]
        if len(chunk):
            ev[w, -len(chunk):], mins[w, -len(chunk):], valid[w, -len(chunk):] = tok[chunk], minutes[chunk], True
    return ev, mins, valid


def aggregates(t, loans, acc):
    feats = []
    for row in loans.iter_rows(named=True):
        h = t.filter((pl.col("account_id") == row["account_id"]) & (pl.col("d") < row["d"]))
        f = {"loan_amount": row["amount"], "duration": row["duration"], "payments": row["payments"], "n": h.height}
        for days in (90, 180, 10_000):
            w = h.filter(pl.col("d") >= row["d"] - pl.duration(days=days))
            b, a = w["balance"], w["amount"]
            f |= {f"bal_mean_{days}": b.mean(), f"bal_min_{days}": b.min(), f"bal_std_{days}": b.std(),
                  f"in_{days}": a.filter(w["type"] == "PRIJEM").sum(), f"out_{days}": a.filter(w["type"] != "PRIJEM").sum(),
                  f"neg_{days}": (b < 0).sum(), f"sanction_{days}": (w["k_symbol"] == "SANKC. UROK").sum()}
        f["last_balance"] = h["balance"][-1] if h.height else 0
        f["age_days"] = (row["d"] - acc.filter(pl.col("account_id") == row["account_id"])["opened"][0]).days
        feats.append(f)
    return np.nan_to_num(np.array([list(f.values()) for f in feats], dtype=np.float64)), list(feats[0])


def evaluate(y, s, rng):
    boot = []
    for _ in range(1000):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum():
            boot.append(average_precision_score(y[i], s[i]))
    return {"ap": average_precision_score(y, s), "roc_auc": roc_auc_score(y, s), "ap_ci95": np.quantile(boot, [.025, .975]).tolist(),
            "rows": int(len(y)), "positives": int(y.sum())}


def cv_head(x, y, rng):
    """Repeated stratified 5-fold x 5; C chosen by inner 3-fold AP inside each training fold."""
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.model_selection import RepeatedStratifiedKFold
    from sklearn.pipeline import make_pipeline
    aps, rocs = [], []
    for tr, te in RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED).split(x, y):
        m = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=[.001, .01, .1, 1, 10], cv=3, scoring="average_precision",
                                                                 class_weight="balanced", max_iter=3000))
        s = m.fit(x[tr], y[tr]).decision_function(x[te])
        aps.append(average_precision_score(y[te], s))
        rocs.append(roc_auc_score(y[te], s))
    return {"cv_ap_mean": float(np.mean(aps)), "cv_ap_std": float(np.std(aps)), "cv_roc_mean": float(np.mean(rocs)),
            "folds": len(aps), "positive_rate": float(y.mean())}


def head(x, y, parts, rng):
    """Chronological split (secondary): logistic, C chosen on validation AP, refit on train only."""
    tr, va, te = parts
    sc = StandardScaler().fit(x[tr])
    best = max((average_precision_score(y[va], LogisticRegression(C=c, max_iter=2000, class_weight="balanced")
                                        .fit(sc.transform(x[tr]), y[tr]).decision_function(sc.transform(x[va]))), c)
               for c in (.001, .01, .1, 1, 10))
    m = LogisticRegression(C=best[1], max_iter=2000, class_weight="balanced").fit(sc.transform(x[tr]), y[tr])
    s = m.decision_function(sc.transform(x))
    return {"C": best[1], "val": evaluate(y[va], s[va], rng), "test": evaluate(y[te], s[te], rng)}, s


def main():
    RES.mkdir(exist_ok=True)
    t0 = perf_counter()
    t, loans, acc = tables()
    loan_day = dict(zip(loans["account_id"].to_list(), loans["d"].to_list()))
    corpus_mask = t.select(pl.col("account_id").replace_strict(loan_day, default=None).alias("ld"), "d")
    corpus_mask = (corpus_mask["ld"].is_null() | (corpus_mask["d"] < corpus_mask["ld"])).to_numpy()
    edges = {c: np.quantile(t[c].to_numpy()[corpus_mask], np.linspace(0, 1, 21)[1:-1]) for c in ("amount", "balance")}
    tok = tokenize(t, edges)
    minutes = t.select((pl.col("d") - pl.date(1993, 1, 1)).dt.total_days()).to_series().to_numpy().astype(np.int64) * 1440
    accounts = t["account_id"].to_numpy()
    y = loans["bad"].to_numpy()
    n = len(loans)
    parts = (np.arange(0, int(.6 * n)), np.arange(int(.6 * n), int(.8 * n)), np.arange(int(.8 * n), n))
    rng = np.random.default_rng(SEED)
    report = {"dataset": {"source": "PKDD'99 Berka data_berka.zip (archive.org copy of sorry.vse.cz)", "transactions": t.height,
                          "accounts": int(acc.height), "loans": n, "bad_loans": int(y.sum()),
                          "loan_dates": [str(loans["d"].min()), str(loans["d"].max())],
                          "split_dates": [str(loans["d"][int(.6 * n)]), str(loans["d"][int(.8 * n)])],
                          "corpus_events": int(corpus_mask.sum())},
              "split_positives": [int(y[p].sum()) for p in parts], "methods": {}}
    agg, names = aggregates(t, loans, acc)
    report["methods"]["aggregates_logistic"], _ = head(agg, y, parts, rng)
    report["methods"]["aggregates_logistic"]["cv"] = cv_head(agg, y, rng)
    report["aggregate_features"] = names
    print("aggregates", report["methods"]["aggregates_logistic"]["cv"], flush=True)

    # Berka pretraining corpus for the shared model code (one entity type: account)
    order = np.flatnonzero(corpus_mask)  # already sorted by account, date, id
    key = accounts[order]
    fm.CKPT, fm.RES = DATA / "r3_fm_berka", RES

    def corpus(span=fm.EV):
        ok = np.flatnonzero(key[:-span + 1] == key[span - 1:])
        return {"tokens": tok, "minute": minutes}, {"user": (order, ok)}
    fm.corpus = corpus
    acc_index = {a: np.flatnonzero(accounts == a) for a in loans["account_id"].unique().to_list()}
    dates = t["d"].to_numpy()
    seqs = [windows(tok, minutes, acc_index[r["account_id"]][dates[acc_index[r["account_id"]]] < np.datetime64(r["d"])])
            for r in loans.iter_rows(named=True)]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    for name in ("causal", "pragma_hier", "coles"):
        if not (fm.CKPT / f"{name}.pt").exists():
            fm.pretrain(name, 800, 64)
        model, _ = fm.load(name, device)
        with torch.inference_mode():
            emb = []
            for ev, mins, valid in seqs:
                z = model.embed(torch.from_numpy(ev).to(device), torch.from_numpy(mins).to(device), torch.from_numpy(valid).to(device))
                emb.append(z.float().cpu().numpy()[valid.any(1)].mean(0))
        emb = np.stack(emb)
        for label, x in ((f"{name}_embedding_logistic", emb), (f"{name}_aggregates_plus_embedding", np.hstack([agg, emb]))):
            report["methods"][label], _ = head(x, y, parts, rng)
            report["methods"][label]["cv"] = cv_head(x, y, rng)
        np.save(RES / f"embeddings_{name}.npy", emb)
        print(name, {k: round(v["cv"]["cv_ap_mean"], 4) for k, v in report["methods"].items()}, flush=True)
    report["seconds"] = round(perf_counter() - t0, 1)
    report["seed"] = SEED
    (RES / "credit_risk.json").write_text(json.dumps(report, indent=2, default=float))


if __name__ == "__main__":
    main()
