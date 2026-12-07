"""Linear-probe the IBM-pretrained transaction model on Berka completed loans.

Berka only shares amount, weekday and month with the IBM tokenizer. The adapter
maps those fields to their matching IBM token slots and pads the rest. Berka
amounts are converted to within-account pre-loan rank bins to avoid treating
Czech koruna amounts as USD. This is a deliberately limited transfer probe.
"""
import json
from datetime import timedelta
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import r3_fm as fm
from tabformer import SEED

RAW = Path("data/external/berka_raw/extracted")
OUT = Path("results/r3/berka/foundation_eval.json")
EV = fm.EV


def day(col):
    return ((pl.col(col) // 10000 + 1900) * 10000 + pl.col(col) % 10000).cast(pl.Utf8).str.strptime(pl.Date, "%Y%m%d")


def read_data():
    t = pl.read_csv(RAW / "trans.asc", separator=";", infer_schema_length=200000, null_values=[])
    t = t.with_columns(day("date").alias("d"), pl.col(["type", "operation", "k_symbol"]).fill_null("")).sort(["account_id", "d", "trans_id"])
    loans = pl.read_csv(RAW / "loan.asc", separator=";").with_columns(day("date").alias("d"))
    loans = loans.filter(pl.col("status").is_in(["A", "B"])).sort("d")
    accounts = pl.read_csv(RAW / "account.asc", separator=";").with_columns(day("date").alias("opened"))
    return t, loans, accounts


def histories_and_aggregates(t, loans, accounts):
    account_rows = {a: np.asarray(ix, dtype=np.int64) for a, ix in
                    t.with_row_index("row").group_by("account_id", maintain_order=True).agg("row").iter_rows()}
    dates = t["d"].to_numpy()
    amounts = t["amount"].to_numpy().astype(np.float64)
    balances = t["balance"].to_numpy().astype(np.float64)
    types = t["type"].to_numpy()
    weekday = (t["d"].dt.weekday().to_numpy() - 1).astype(np.int64)
    month = (t["d"].dt.month().to_numpy() - 1).astype(np.int64)
    minutes = (t.select((pl.col("d") - pl.date(1993, 1, 1)).dt.total_days()).to_series().to_numpy() * 1440).astype(np.int64)
    opened = dict(zip(accounts["account_id"].to_list(), accounts["opened"].to_list()))
    all_ev, all_min, all_valid, feats, matched = [], [], [], [], []

    for loan in loans.iter_rows(named=True):
        rows = account_rows[loan["account_id"]]
        rows = rows[dates[rows] < np.datetime64(loan["d"])]
        h_amt, h_bal = amounts[rows], balances[rows]
        f = [loan["amount"], loan["duration"], loan["payments"], len(rows),
             float(np.mean(h_bal)) if len(rows) else 0., float(np.min(h_bal)) if len(rows) else 0.,
             float(np.std(h_bal)) if len(rows) else 0., float(np.mean(h_amt)) if len(rows) else 0.,
             float(np.std(h_amt)) if len(rows) else 0., float(np.sum(h_amt[types[rows] == "PRIJEM"])) if len(rows) else 0.,
             float(np.sum(h_amt[types[rows] != "PRIJEM"])) if len(rows) else 0.,
             int(np.sum(h_bal < 0)) if len(rows) else 0., float(h_bal[-1]) if len(rows) else 0.,
             (loan["d"] - opened[loan["account_id"]]).days]
        for days in (90, 180):
            w = rows[dates[rows] >= np.datetime64(loan["d"] - timedelta(days=days))]
            f.extend([len(w), float(np.sum(amounts[w][types[w] == "PRIJEM"])),
                      float(np.sum(amounts[w][types[w] != "PRIJEM"])),
                      float(np.mean(balances[w])) if len(w) else 0.])
        feats.append(f)

        # Use each account's own past only to calibrate ordinal amount bins.
        sorted_amounts = np.sort(h_amt)
        coded = np.zeros((len(rows), 12), dtype=np.int64)
        if len(rows):
            rank = np.searchsorted(sorted_amounts, h_amt, side="right") / len(rows)
            coded[:, 0] = 5 + np.minimum((rank * 7).astype(np.int64), 6)  # IBM amount slot
            coded[:, 5] = 2163 + weekday[rows]  # IBM weekday slot
            coded[:, 6] = 2170 + month[rows]  # IBM month slot
        ev = np.zeros((4, EV, 12), dtype=np.int64)
        mins = np.zeros((4, EV), dtype=np.int64)
        valid = np.zeros((4, EV), dtype=bool)
        recent = rows[-4 * EV:]
        recent_coded = coded[np.searchsorted(rows, recent)] if len(recent) else coded
        matched.append(np.concatenate([
            np.bincount(recent_coded[:, 0][recent_coded[:, 0] >= 5] - 5, minlength=7),
            np.bincount(weekday[recent], minlength=7),
            np.bincount(month[recent], minlength=12),
        ]).astype(np.float64))
        n_chunks = (len(recent) + EV - 1) // EV
        for j in range(n_chunks):
            w = 4 - n_chunks + j
            chunk = recent[j * EV:(j + 1) * EV]
            if len(chunk):
                # Align newest events to the right, matching the project's window convention.
                ev[w, -len(chunk):] = coded[np.searchsorted(rows, chunk)]
                mins[w, -len(chunk):] = minutes[chunk]
                valid[w, -len(chunk):] = True
        all_ev.append(ev); all_min.append(mins); all_valid.append(valid)

    y = (loans["status"].to_numpy() == "B").astype(np.int8)
    return (np.asarray(all_ev), np.asarray(all_min), np.asarray(all_valid),
            np.nan_to_num(np.asarray(feats, dtype=np.float64)), np.asarray(matched), y)


@torch.inference_mode()
def foundation_embeddings(ev, mins, valid, device):
    model, _ = fm.load("causal", device)
    zs = []
    for x, tm, mask in zip(ev, mins, valid):
        z = model.embed(torch.as_tensor(x, device=device), torch.as_tensor(tm, device=device), torch.as_tensor(mask, device=device))
        z = z[torch.as_tensor(mask.any(1), device=device)]
        zs.append(z.float().mean(0).cpu().numpy() if len(z) else np.zeros(256, dtype=np.float32))
    return np.stack(zs)


def evaluate(x, y):
    splits = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED).split(x, y)
    aps, rocs = [], []
    for tr, te in splits:
        model = GridSearchCV(
            make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000)),
            {"logisticregression__C": [.001, .01, .1, 1, 10]},
            cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED),
            scoring="average_precision", n_jobs=1,
        )
        model.fit(x[tr], y[tr])
        score = model.decision_function(x[te])
        aps.append(average_precision_score(y[te], score))
        rocs.append(roc_auc_score(y[te], score))
    return {"ap_mean": float(np.mean(aps)), "ap_sd": float(np.std(aps)),
            "roc_auc_mean": float(np.mean(rocs)), "folds": len(aps)}


def main():
    t0 = perf_counter()
    t, loans, accounts = read_data()
    assert loans["account_id"].n_unique() == loans.height
    ev, mins, valid, agg, matched, y = histories_and_aggregates(t, loans, accounts)
    assert len(y) == 234 and int(y.sum()) == 31
    assert ev.shape == (234, 4, EV, 12) and np.all(ev < fm.MASK)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    emb = foundation_embeddings(ev, mins, valid, device)
    reports = {
        "matched_amount_calendar_logistic": evaluate(matched, y),
        "aggregates_logistic": evaluate(agg, y),
        "foundation_frozen_logistic": evaluate(emb, y),
        "aggregates_plus_foundation_logistic": evaluate(np.column_stack([agg, emb]), y),
    }
    result = {
        "dataset": {"source": "PKDD'99 Berka", "endpoint": "completed loans only: A=0 repaid, B=1 not fully repaid",
                    "loans": int(len(y)), "defaults": int(y.sum()), "positive_rate": float(y.mean()),
                    "loan_dates": [str(loans["d"].min()), str(loans["d"].max())],
                    "chronological_positive_counts_60_20_20": [int(y[:int(.6*len(y))].sum()),
                                                               int(y[int(.6*len(y)):int(.8*len(y))].sum()),
                                                               int(y[int(.8*len(y)):].sum())]},
        "foundation_checkpoint": "data/r3_fm/causal.pt (IBM-pretrained, frozen)",
        "protocol": {"split": "5-fold stratified CV, repeated 5 times; identical folds for all methods",
                     "head": "standardized logistic regression; C selected by inner 3-fold AP",
                     "foundation_input": "only semantically shared amount, weekday and month fields; other Berka fields padded",
                     "amount_mapping": "within-account pre-loan rank bins mapped to IBM amount token slots; no cross-account or post-loan data",
                     "feature_limit": "transfer probe uses a subset of Berka fields; aggregate baseline uses available loan and transaction summaries",
                     "uncertainty": "SD across 25 fold scores; folds overlap, so this is not a confidence interval",
                     "chronology": "loan-date split counts are reported; final 20% has too few defaults for a reliable score"},
        "random_ap_baseline": float(y.mean()), "methods": reports,
        "seconds": round(perf_counter() - t0, 1), "seed": SEED, "inference_device": device,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
