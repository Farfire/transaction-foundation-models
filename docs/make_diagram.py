"""Draw docs/architecture.svg: the causal transaction transformer, pretraining then end-to-end fraud fine-tuning.

Run: python docs/make_diagram.py  (matplotlib only, no data, no training)
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

INK, MUTED, LINE = "#1f2328", "#57606a", "#8c959f"
BLUE, GREEN, ORANGE, GREY = "#ddf4ff", "#dafbe1", "#fff1e5", "#f6f8fa"

fig, ax = plt.subplots(figsize=(12, 6.2))
ax.set_xlim(0, 12)
ax.set_ylim(0, 6.2)
ax.axis("off")


def box(x, y, w, h, text, fill, size=10, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=fill, ec=LINE, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK, weight=weight)


def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=14, color=MUTED, lw=1.3))


# inputs: two event streams
ax.text(1.35, 5.85, "Inputs (past only)", ha="center", fontsize=11, color=INK, weight="bold")
for i, lab in enumerate(["e(t-8)", "...", "e(t-1)", "e(t)"]):
    box(0.15 + i * 0.62, 4.75, 0.55, 0.5, lab, GREY, 8)
    box(0.15 + i * 0.62, 3.55, 0.55, 0.5, lab, GREY, 8)
ax.text(1.35, 5.38, "customer stream", ha="center", fontsize=9, color=MUTED)
ax.text(1.35, 4.18, "merchant stream", ha="center", fontsize=9, color=MUTED)
ax.text(1.35, 2.95, "each event = 12 field tokens\n(amount bucket, MCC, merchant,\ncity, chip / online, time, ...)",
        ha="center", va="center", fontsize=8.5, color=MUTED)

# encoder
box(3.2, 3.3, 3.2, 2.3, "Causal Llama-like decoder\n6.15M parameters\n\nd 256 · 4 blocks\nRMSNorm · RoPE · GQA · SwiGLU",
    BLUE, 10)
arrow(2.65, 5.0, 3.2, 4.7)
arrow(2.65, 3.8, 3.2, 4.1)

# stage 1: pretraining
box(7.1, 4.6, 4.6, 1.0, "Stage 1: self-supervised pretraining\npredict the next event's 12 fields (20k steps)", GREEN, 9.5)
arrow(6.4, 4.9, 7.1, 5.1)

# stage 2: fine-tuning
box(7.1, 3.0, 4.6, 1.0, "Stage 2: end-to-end fine-tuning\nlast hidden states -> MLP head -> P(fraud of e(t))", ORANGE, 9.5)
arrow(6.4, 3.9, 7.1, 3.5)

# result strip
box(3.2, 0.55, 8.5, 1.55,
    "2.44M-row chronological test (Oct 2018 - Feb 2020, 2,724 frauds)\n"
    "causal transformer 0.946 AP  ·  best GRU 0.889  ·  XGBoost on fields 0.21\n"
    "2,288 of 2,724 frauds caught in the top 2,442 alerts (0.1% of rows)",
    GREY, 10)
arrow(9.4, 3.0, 9.4, 2.1)

ax.text(6, 6.05, "Transaction foundation model for card-fraud detection", ha="center", fontsize=13, color=INK,
        weight="bold")
out = Path(__file__).with_name("architecture.svg")
fig.savefig(out, bbox_inches="tight", facecolor="white")
print(out)
