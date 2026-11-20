"""Compile round-3 results into results/r3/summary.md (+ summary.json) with bootstrap 95 % CIs on test AP."""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from r3_common import OUT, pilot

R = OUT
rng = np.random.default_rng(42)


def ci(y, s, n=300):
    idx = [rng.integers(0, len(y), len(y)) for _ in range(n)]
    v = [average_precision_score(y[i], s[i]) for i in idx if y[i].any()]
    return [round(float(np.quantile(v, .025)), 4), round(float(np.quantile(v, .975)), 4)]


def f(x, d=4):
    return "—" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))


def trees():
    rows, ref = [], (0.2433, 0.2451)
    for p in sorted((R / "trees").glob("*.json")):
        d = json.loads(p.read_text())
        z = np.load(p.with_suffix(".npz"))
        t, full = d["test"], d["test_full"]
        rows.append([d["name"], f(d["val"]["ap"]), f(t["ap"]), f(full["ap"]), f(t["ap"] - ref[0]), f(full["ap"] - ref[1]),
                     t["fraud_caught"], full["fraud_caught"], str(ci(z["test_y"][:100_000], z["test_score"][:100_000])),
                     d["chosen"]["params"].get("n_estimators", d["chosen"]["params"].get("iterations"))])
    head = "| variante | AP val (500k) | AP 100k | AP 2.44M | Δ100k vs 0.2433 | Δ2.44M vs 0.2451 | top100 | top2442 | IC95 AP100k | arbres |"
    return "\n".join([head, "|" + "---|" * 10] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def sequences():
    ids, y, _ = pilot()
    rows = []
    for p in sorted((R / "sequences").glob("*.json")):
        d = json.loads(p.read_text())
        z = np.load(p.with_suffix(".npz"))
        r = [d["variant"]]
        for h, ref in (("xgb", .25706), ("cat", .27314)):
            r += [f(d[h]["val"]["ap"]), f(d[h]["test"]["ap"]), f(d[h]["test"]["ap"] - ref), d[h]["test"]["fraud_caught"],
                  str(ci(y[2], z[f"{h}_test"][:100_000]))]
        r += [f(d[h]["test_full"]["ap"]) if "test_full" in d[h] else "not measured" for h in ("xgb", "cat")]
        rows.append(r)
    head = ("| variante | XGB AP val | XGB AP 100k | Δ vs 0.25706 | XGB top100 | XGB IC95 | Cat AP val | Cat AP 100k | Δ vs 0.27314 "
            "| Cat top100 | Cat IC95 | XGB 2.44M | Cat 2.44M |")
    return "\n".join([head, "|" + "---|" * 13] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def dump(name):
    p = R / name
    return json.loads(p.read_text()) if p.exists() else None


def main():
    parts = ["# Round 3: compiled results\n", "## Trees (protocol 1M / val 500k / tests 100k and 2.44M)\n", trees(),
             "\n\n## Sequences and small models (pilot protocol 35k / 25k / 100k)\n", sequences()]
    out = {}
    for name in ("adapt/causal.json", "adapt/pragma_mask.json", "tasks/transfer_tasks.json", "berka/credit_risk.json",
                 "catboost_hypotheses.json"):
        out[name] = dump(name)
        if out[name] is not None:
            parts.append(f"\n\n## {name}\n```json\n{json.dumps(out[name], indent=1, default=float)[:6000]}\n```")
    pre = {p.stem: {k: json.loads(p.read_text())[k] for k in ("parameters", "steps", "seconds")} | {"final_loss": json.loads(p.read_text())["log"][-1]["loss"]}
           for p in sorted((R / "fm").glob("pretrain_*.json"))}
    parts.append("\n\n## Pretraining runs\n```json\n" + json.dumps(pre, indent=1) + "\n```")
    (R / "summary.md").write_text("\n".join(parts))
    (R / "summary.json").write_text(json.dumps(out | {"pretrain": pre}, indent=1, default=float))
    print("written", R / "summary.md")


if __name__ == "__main__":
    main()
