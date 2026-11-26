"""Leakage audit of the "recent" protocol (test AP 0.88) and sanity checks of the round-4 splits. No training.

Rebuilds the splits exactly as r3_colab_train.Data does and checks: token fields carry no label, fit/validation/test
ids are disjoint and time-ordered, test ids match the fixed digests, pretraining windows end before the fit cutoff,
histories contain strictly earlier events of the same customer/merchant. Writes results/r4/leak_audit.json.
"""
import hashlib
import json
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import nvidia_sequence_history as nsh  # noqa: E402
import r3_colab_train as T  # noqa: E402

DATA = ROOT / "data/colab/ibm_events.npz"
digest = lambda ids: hashlib.sha256(np.ascontiguousarray(ids, dtype=np.int64).tobytes()).hexdigest()[:16]


def data(split, work, old_frac=0.05):
    T.A = types.SimpleNamespace(split=split, old_frac=old_frac, quick=False, work=work)
    return T.Data(DATA)


def history_ok(D, split, g, n=200_000):
    rows = D.sequences(split, g)
    q = D.ids[split]
    sample = np.random.default_rng(0).choice(len(q), min(n, len(q)), replace=False)
    r, qq = rows[sample], q[sample]
    nv = (r >= 0).sum(1) - 1
    prior = np.where(np.arange(r.shape[1])[None] < nv[:, None], r, -1)
    v = prior >= 0
    earlier = (D.minute[np.maximum(prior, 0)] < D.minute[qq, None]) | ~v
    same = (D.groups[g][np.maximum(prior, 0)] == D.groups[g][qq, None]) | ~v
    return bool(earlier.all() and same.all() and (r[np.arange(len(r)), nv] == qq).all())


def main():
    out, checks = ROOT / "results/r4", {}
    out.mkdir(parents=True, exist_ok=True)
    checks["label_not_in_tokens"] = {"fields": nsh.FIELDS, "ok": "Is Fraud?" not in nsh.FIELDS and "Errors?" not in nsh.FIELDS}
    with tempfile.TemporaryDirectory() as tmp:
        D = data("recent", Path(tmp))
        m, ids = D.minute, D.ids
        tr, va, te = ids["train"], ids["val"], ids["test"]
        z = np.load(DATA)
        checks["test_digests"] = {"100k": digest(z["test_id"]), "2.44M": digest(np.r_[z["test_id"], z["ext_id"]]),
                                  "ok": digest(z["test_id"]) == "6f4c13c9765df4b3" and digest(te) == "aaa9fb34a6a63301"}
        checks["disjoint_ids"] = {"ok": not (np.intersect1d(tr, va).size or np.intersect1d(tr, te).size or np.intersect1d(va, te).size)}
        checks["time_order"] = {"fit_max_minute": int(m[tr].max()), "cut": T.CUT, "val_range": [int(m[va].min()), int(m[va].max())],
                                "test_min_minute": int(m[te].min()), "test_start": D.test_start,
                                "ok": m[tr].max() < T.CUT <= m[va].min() and m[va].max() < D.test_start <= m[te].min()}
        checks["test_rows_are_all_post_cutoff_rows"] = {"ok": len(te) == int((m >= D.test_start).sum())}
        pre, pre_val = D.windows(D.pre_mask), D.windows(D.pre_val_mask)
        last = lambda w: max(int(m[o[st + T.EV - 1]].max()) for o, st in w.values())
        first = lambda w: min(int(m[o[st]].min()) for o, st in w.values())
        checks["pretraining_corpus"] = {"last_event_minute": last(pre), "fit_cutoff": T.CUT, "early_stop_windows": [first(pre_val), last(pre_val)],
                                        "windows": {g: len(st) for g, (o, st) in pre.items()},
                                        "ok": last(pre) < T.CUT and first(pre_val) >= T.CUT and last(pre_val) < D.test_start}
        checks["history_strictly_earlier_same_entity"] = {f"{s}_{g}": history_ok(D, s, g) for s in ("train", "val", "test") for g in ("user", "merchant")}
        checks["history_strictly_earlier_same_entity"]["ok"] = all(checks["history_strictly_earlier_same_entity"].values())
        checks["counts"] = {k: [len(v), int(D.y[k].sum())] for k, v in ids.items()}
        # round-4 splits: entity disjointness, corpus restrictions
        G = data("group:5:0", Path(tmp))
        u = G.groups["user"]
        checks["group_5_0"] = {"users": [len(np.unique(u[G.ids[k]])) for k in ("train", "val", "test")],
                               "rows": {k: len(v) for k, v in G.ids.items()},
                               "pretrain_has_test_users": bool(np.isin(u[G.pre_mask], u[G.ids["test"]]).any()),
                               "shared_merchants_test_vs_train": float(np.isin(G.groups["merchant"][G.ids["test"]], G.groups["merchant"][G.pre_mask]).mean())}
        checks["group_5_0"]["ok"] = not checks["group_5_0"]["pretrain_has_test_users"]
        for t in (2010, 2013, 2016, 2019):
            R = data(f"rolling:{t}", Path(tmp))
            checks[f"rolling_{t}"] = {k: [len(v), int(R.y[k].sum())] for k, v in R.ids.items()}
            checks[f"rolling_{t}"]["touches_official_test_ids"] = bool(np.isin(np.r_[R.ids["train"], R.ids["val"]], te).any())
    (out / "leak_audit.json").write_text(json.dumps(checks, indent=1, default=int))
    print(json.dumps({k: v.get("ok", v) if isinstance(v, dict) else v for k, v in checks.items()}, indent=1, default=int))


if __name__ == "__main__":
    main()
