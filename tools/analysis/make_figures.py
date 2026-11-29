"""Figures of the article (docs/article/figures/). Usage: python make_figures.py OUT_DIR
Numbers: MATH-500, 16,384 tokens, 2 samples (1,000 answers), standard error over problems; see
docs/results/2026-11-28-qwen35-math-calibration.md.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/article/figures")
OUT.mkdir(parents=True, exist_ok=True)

TEXT, TEXT2, GRID, SURFACE, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#ffffff", "#a3a3a3"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"     # validated categorical slots 1-3 (dataviz reference palette)

# (label, accuracy %, standard error over problems, colour, group)
rows = [
    ("Original model", 8.5, 1.1, NEUTRAL, "Original model"),
    ("Astra, session A (full tools)", 13.1, 1.3, ORANGE, "GPT-6.2 Astra without wsp branches"),
    ("Astra, session B (basic tools)", 15.0, 1.3, ORANGE, "GPT-6.2 Astra without wsp branches"),
    ("Mythos 5.1, 10 passes", 30.9, 1.8, AQUA, "Claude Mythos 5.1 (published edits)"),
    ("Astra + wsp branches, session 2", 32.2, 1.9, BLUE, "GPT-6.2 Astra with wsp branches"),
    ("Astra + wsp branches, session 1", 42.0, 2.0, BLUE, "GPT-6.2 Astra with wsp branches"),
    ("Mythos 5.1, 18 passes*", 58.3, 2.0, AQUA, "Claude Mythos 5.1 (published edits)"),
]
NO_THINKING = 46.0

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "text.color": TEXT,
                     "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT})
fig, ax = plt.subplots(figsize=(9.2, 4.6), dpi=200)
fig.patch.set_facecolor(SURFACE); ax.set_facecolor(SURFACE)
y = list(range(len(rows)))[::-1]
for yi, (label, acc, se, col, _) in zip(y, rows):
    ax.barh(yi, acc, height=0.56, color=col, edgecolor=SURFACE, linewidth=2, zorder=3)
    ax.errorbar(acc, yi, xerr=se, fmt="none", ecolor=TEXT2, elinewidth=1, capsize=2.5, zorder=4)
    ax.text(acc + se + 0.8, yi, f"{acc:.1f}%", va="center", ha="left", color=TEXT, fontsize=10, zorder=5)
ax.set_yticks(y)
ax.set_yticklabels([r[0] for r in rows])
ax.axvline(NO_THINKING, color=TEXT2, linestyle=(0, (4, 3)), linewidth=1.2, zorder=2)
ax.text(NO_THINKING + 0.6, len(rows) - 0.45, "Original model,\nthinking disabled: 46.0%", va="top", ha="left",
        color=TEXT2, fontsize=9)
ax.set_xlim(0, 66)
ax.set_xlabel("MATH-500 accuracy with thinking enabled (%), ±1 standard error")
ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(GRID)
ax.tick_params(axis="y", length=0)
fig.suptitle("Same agent, same budget: with one more tool, GPT-6.2 Astra goes from 13–15% to 32–42%",
             x=0.01, ha="left", fontsize=11.5, color=TEXT)
fig.text(0.01, 0.01, "10 passes unless stated. * The 18-pass Mythos session was given a specific goal by the experimenter. "
         "Qwen3.5-0.8B, 16,384 tokens, 1,000 answers per model.", fontsize=8, color=TEXT2)
fig.tight_layout(rect=(0, 0.04, 1, 0.95))
fig.savefig(OUT / "math500_accuracy.png", facecolor=SURFACE)
print("wrote", OUT / "math500_accuracy.png")
