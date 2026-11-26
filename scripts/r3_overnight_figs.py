"""Figures for the overnight recap, from the Colab logs synced to Drive ($COLAB_DRIVE_DIR/out/*/progress.log).

1 pretraining: train vs validation loss (next-event prediction) per encoder
2 fine-tuning: train vs validation BCE loss and validation AP, 0 % vs 5 % old rows (overfitting view)
3 results: validation / test AP per approach
Writes results/r3/overnight/figs/*.png
"""
import os
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(os.environ.get("COLAB_DRIVE_DIR", Path.home() / "colab_drive")) / "out"  # synced Colab output folder
FIGS = Path(__file__).resolve().parents[1] / "results/r3/overnight/figs"
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})


def rows(run):
    p = OUT / run / "progress.log" if run else OUT / "progress.log"
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def pretraining():
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for run, name, label, c in (("", "h512", "classic corpus (before 2017-05)", "#1f6feb"), ("recent", "h512r", "recent corpus (before 2018-03)", "#d4572a")):
        h = {r["step"]: r for r in rows(run) if r["msg"] == "pretrain" and r["name"] == name}
        st = sorted(h)
        ax.plot(st, [h[s]["train_loss"] for s in st], "--", color=c, alpha=.7, label=f"{label} · train")
        ax.plot(st, [h[s]["val_loss"] for s in st], "-o", ms=3, color=c, label=f"{label} · validation")
    ax.axvline(1200, color="grey", lw=.8, ls=":")
    ax.text(1300, ax.get_ylim()[1] * .98, "Mac baseline stopped here (1 200 steps)", fontsize=8, color="grey", va="top")
    ax.set(xlabel="pretraining step (batch 512 / 384 windows of 17 events)", ylabel="cross-entropy (next-event fields)",
           title="GRU pretraining: train vs validation loss")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "1_pretraining_loss.png")


def finetuning():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for run, label, c in (("recent_c512_o00", "0 % old rows", "#d4572a"), ("recent_c512", "5 % old rows", "#1f6feb")):
        h = [r for r in rows(run) if r["msg"] == "finetune" and r.get("val_loss") is not None]
        best = max(h, key=lambda r: r["val_ap"])
        ep = [r["epoch"] for r in h]
        axes[0].plot(ep, [r["train_loss"] for r in h], "--", color=c, alpha=.7, label=f"{label} · train")
        axes[0].plot(ep, [r["val_loss"] for r in h], "-o", ms=3, color=c, label=f"{label} · validation")
        axes[1].plot(ep, [r["val_ap"] for r in h], "-o", ms=3, color=c, label=label)
        axes[1].axvline(best["epoch"], color=c, lw=.8, ls=":")
        axes[1].annotate(f"kept: epoch {best['epoch']}\nval AP {best['val_ap']:.3f}", (best["epoch"], best["val_ap"]),
                         textcoords="offset points", xytext=(8, -28), fontsize=8, color=c)
    axes[0].set(yscale="log", xlabel="epoch", ylabel="BCE loss (log)", title="Fine-tuning: train vs validation loss")
    axes[1].set(xlabel="epoch", ylabel="validation AP", title="Fine-tuning: validation AP (early-stopping metric)")
    axes[0].legend(fontsize=8), axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "2_finetuning_overfitting.png")


def results():
    picks = [("Day record (Mac, frozen GRU + XGBoost)", None, (.401, .362, .472)),
             ("Classic split · fine-tuned baseline", ("", "ft2_baseline"), None),
             ("Recent split · probe (frozen) baseline", ("recent", "probe_baseline"), None),
             ("Recent · fine-tuned baseline · 100 % old rows", ("recent", "ft2_baseline"), None),
             ("Recent · fine-tuned baseline · 5 % old rows", ("recent_o05", "ft2_baseline"), None),
             ("Recent · 14k-step encoder · 5 % old rows", ("recent_c512", "ft2_pre_h512"), None),
             ("Recent · 14k-step encoder · 0 % old rows", ("recent_c512_o00", "ft2_pre_h512"), None),
             ("Recent · 40k-step recent-corpus encoder · 5 % old rows", ("recent", "ft2_pre_h512r"), None),
             ("Recent · larger GRU (h1024) · 5 % old rows", ("recent", "ft2_pre_h1024r"), None)]
    ens = Path(__file__).resolve().parents[1] / "results/r3/overnight_ensemble.json"
    labels, vals = [], []
    for label, key, fixed in picks:
        if fixed:
            labels.append(label), vals.append(fixed)
            continue
        r = [x for x in rows(key[0]) if x["msg"] == "RESULT" and x["candidate"] == key[1]]
        if r:
            labels.append(label), vals.append((r[-1]["val"], r[-1]["test100k"], r[-1]["test_full"]))
    if ens.exists():
        e = json.loads(ens.read_text())["ensemble_full_validation"]
        labels.append("Ensemble (members chosen on validation)"), vals.append((e["val"]["ap"], e["test100k"]["ap"], e["test_full"]["ap"]))
    fig, ax = plt.subplots(figsize=(11, 4.8))
    y = range(len(labels))
    for i, (name, c) in enumerate((("validation", "#9aa4af"), ("test 100k", "#1f6feb"), ("test 2.44M", "#d4572a"))):
        v = [t[i] if t[i] is not None else 0 for t in vals]
        ax.barh([k + (i - 1) * .27 for k in y], v, height=.26, color=c, label=name)
        for k, x in zip(y, v):
            if x:
                ax.text(x + .005, k + (i - 1) * .27, f"{x:.3f}", va="center", fontsize=7)
    ax.set_yticks(list(y), labels, fontsize=8)
    ax.invert_yaxis()
    ax.set(xlabel="average precision (fraud base rate 0.11 %)", xlim=(0, 1.05), title="Overnight results (AP)")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    fig.savefig(FIGS / "3_results.png")


if __name__ == "__main__":
    FIGS.mkdir(parents=True, exist_ok=True)
    pretraining(), finetuning(), results()
    print("written", sorted(p.name for p in FIGS.glob("*.png")))
