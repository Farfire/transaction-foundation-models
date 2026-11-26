"""Collect the round-4 Colab runs (Drive $COLAB_DRIVE_DIR/out4a/<run>/) into results/r4/summary.json + printed tables.

Per fine-tuned model: parameters, pretraining steps and best validation loss, validation AP, test AP on 100k and 2.44M,
frauds in the top 0.1 % (100 / 2 442). Grouped and rolling runs: AP and top-0.1 % catches per calendar year of the
held-out rows (ids_test.npy + scores). Selection is never made here: these are records.
"""
import os
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
DRIVE = Path(os.environ.get("COLAB_DRIVE_DIR", Path.home() / "colab_drive"))  # synced Colab output folder
OUT = DRIVE / "out4a"


def year_of(minutes):
    return (np.asarray(minutes, dtype=np.int64) * 60).astype("datetime64[s]").astype("datetime64[Y]").astype(int) + 1970


def per_year(y, s, years):
    rows = {}
    for yr in np.unique(years):
        k = years == yr
        if y[k].sum():
            n = max(1, k.sum() // 1000)
            rows[int(yr)] = {"rows": int(k.sum()), "frauds": int(y[k].sum()), "ap": float(average_precision_score(y[k], s[k])),
                             "top_0.1pct": int(y[k][np.argsort(-s[k], kind="stable")[:n]].sum()), "budget": int(n)}
    return rows


def main():
    z = np.load(ROOT / "data/colab/ibm_events.npz")
    fraud, minute = z["fraud"], z["minute"]
    summary = {}
    for res in sorted(OUT.glob("*/result_ft2_*.json")):
        run, tag = res.parent.name, res.stem[len("result_ft2_pre_"):]
        r = json.loads(res.read_text())
        done = json.loads((res.parent / f"pre_{tag}_done.json").read_text())
        e = {"run": run, "plan": tag, "params": done.get("params"), "spec": {k: done.get(k) for k in ("hid", "layers", "d", "arch")},
             "pretrain_steps": done["steps_run"], "pretrain_best_val_loss": done["best_val_loss"],
             "val_ap": r["val"]["ap"], "epochs_run": r["history"][-1]["epoch"] if r["history"] else None}
        if run.startswith(("group", "roll")):
            ids = np.load(res.parent / "ids_test.npy")
            s = np.load(res.parent / f"scores_ft2_pre_{tag}_test.npy")
            e["test_all"] = {"ap": float(average_precision_score(fraud[ids], s)), "frauds": int(fraud[ids].sum()), "rows": len(ids)}
            e["per_year"] = per_year(fraud[ids].astype(int), s, year_of(minute[ids]))
        else:
            e.update(test100k_ap=r["test100k"]["ap"], test_full_ap=r["test_full"]["ap"],
                     top100=r["test100k"]["fraud_caught"], top2442=r["test_full"]["fraud_caught"])
        summary[f"{run}/{tag}"] = e
    # chronological reference, per test year: last night's 40k h512 encoder, 5 % old rows, seeds 42/1/2
    test_ids = np.r_[z["test_id"], z["ext_id"]]
    ref = {}
    for run in ("recent", "recent_r512_o05_s1", "recent_r512_o05_s2"):
        p = DRIVE / "out" / run / "scores_ft2_pre_h512r_test.npy"
        if p.exists():
            ref[run] = per_year(fraud[test_ids].astype(int), np.load(p), year_of(minute[test_ids]))
    summary["chronological_reference_per_year"] = ref
    (ROOT / "results/r4").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/r4/summary.json").write_text(json.dumps(summary, indent=1))
    for k, e in summary.items():
        if k == "chronological_reference_per_year":
            continue
        line = f"{k:28s} params {e['params'] or 0:>9,} val {e['val_ap']:.4f}"
        if "test_full_ap" in e:
            line += f"  100k {e['test100k_ap']:.4f}  2.44M {e['test_full_ap']:.4f}  top100 {e['top100']}  top2442 {e['top2442']}"
        else:
            line += f"  all {e['test_all']['ap']:.4f}  " + " ".join(f"{y}:{v['ap']:.3f}" for y, v in e["per_year"].items())
        print(line)
    for run, rows in ref.items():
        print("chrono", run, {y: round(v["ap"], 4) for y, v in rows.items()})


if __name__ == "__main__":
    main()
