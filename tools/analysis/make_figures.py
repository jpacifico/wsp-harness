"""Figures of the article (docs/article/figures/). Usage: python make_figures.py OUT_DIR
Style: benchmark charts of model launches. Our results in one accent colour, every other bar in grey, values on top.
Numbers: MATH-500, Qwen3.5-0.8B with thinking enabled, 16,384 tokens, 2 samples (1,000 answers); see
docs/results/2026-11-28-qwen35-math-calibration.md.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/article/figures")
OUT.mkdir(parents=True, exist_ok=True)

TEXT, TEXT2, LINE, SURFACE = "#191919", "#666666", "#d9d9d9", "#ffffff"
ACCENT = "#257de0"            # our results (dataviz reference palette, slot 1)
GREY = "#c9c9c9"              # everything else

# (label, accuracy %, ours)
bars = [
    ("Qwen3.5-0.8B\noriginal", 8.5, False),
    ("GPT-6.2 Astra\nwithout\nwsp branches (A)", 13.1, False),
    ("GPT-6.2 Astra\nwithout\nwsp branches (B)", 15.0, False),
    ("Claude\nMythos 5.1", 30.9, False),
    ("GPT-6.2 Astra\n+ WSP-Harness\nsession 2", 32.2, True),
    ("GPT-6.2 Astra\n+ WSP-Harness\nsession 1", 42.0, True),
]
NO_THINKING = 46.0

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": TEXT})
fig, ax = plt.subplots(figsize=(8.4, 5.0), dpi=220)
fig.patch.set_facecolor(SURFACE); ax.set_facecolor(SURFACE)
x = range(len(bars))
for xi, (label, acc, ours) in zip(x, bars):
    ax.bar(xi, acc, width=0.62, color=ACCENT if ours else GREY, zorder=3)
    ax.text(xi, acc + 1.0, f"{acc:.1f}%", ha="center", va="bottom", fontsize=12 if ours else 10.5,
            fontweight="bold" if ours else "normal", color=TEXT if ours else TEXT2, zorder=4)
ax.set_xticks(list(x))
ax.set_xticklabels([b[0] for b in bars], fontsize=9.5)
for lbl, (_, _, ours) in zip(ax.get_xticklabels(), bars):
    lbl.set_color(TEXT if ours else TEXT2)
    if ours:
        lbl.set_fontweight("bold")
ax.axhline(NO_THINKING, color=TEXT2, linestyle=(0, (4, 3)), linewidth=1, zorder=2)
ax.text(-0.45, NO_THINKING + 1.0, "Original model, thinking disabled: 46.0%", ha="left", va="bottom",
        fontsize=9, color=TEXT2)
ax.set_ylim(0, 52)
ax.set_yticks([])
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(LINE)
ax.tick_params(axis="x", length=0, pad=6)
fig.text(0.02, 0.95, "MATH-500, 10 passes of weight editing", fontsize=14, fontweight="bold", color=TEXT, ha="left")
fig.text(0.02, 0.905, "Qwen3.5-0.8B with thinking enabled · accuracy (%) · same agent, same budget",
         fontsize=10, color=TEXT2, ha="left")
fig.text(0.02, 0.012, "Sessions 1 and 2: WSP-Harness with its wsp branches tool. Sessions A and B: earlier harness versions without that "
         "tool (full and basic tools).\nClaude Mythos 5.1: published 10-pass edit, evaluated under the same protocol. "
         "1,000 answers per model (500 problems × 2 samples,\nup to 16,384 tokens). Standard errors 1.1 to 2.0 points.",
         fontsize=7.8, color=TEXT2, ha="left", va="bottom")
fig.subplots_adjust(left=0.03, right=0.99, top=0.84, bottom=0.22)
fig.savefig(OUT / "math500_accuracy.png", facecolor=SURFACE)
print("wrote", OUT / "math500_accuracy.png")
