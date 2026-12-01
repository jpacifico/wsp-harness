"""Figures of the article (docs/article/figures/). Usage: python make_figures.py OUT_DIR
Style: benchmark charts of model launches. Our result in one accent colour, every other bar in grey, values on top
in a monospace font, a light horizontal grid with its scale.
Numbers: MATH-500, Qwen3.5-0.8B with thinking enabled; see docs/results/2026-11-28-qwen35-math-calibration.md.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/article/figures")
OUT.mkdir(parents=True, exist_ok=True)

TEXT, TEXT2, SURFACE = "#191919", "#666666", "#ffffff"
GRID, AXIS = "#dcdcdc", "#9a9a9a"
ACCENT = "#2b79d6"            # our result (dataviz reference palette, slot 1)
GREY = "#b4b4b4"              # everything else
MONO = "DejaVu Sans Mono"     # values and scale

# (label, accuracy %, ours)
bars = [
    ("Qwen3.5-0.8B\noriginal", 8.5, False),
    ("GPT-6 Astra\n(MIT CSAIL)¹", 12.3, False),
    ("GPT-6.2 Astra\nbasic tools²", 15.0, False),
    ("Claude Mythos 5.1\n(Keyvan.ai)³", 30.9, False),
    ("GPT-6.2 Astra\n+ WSP-Harness⁴", 42.0, True),
]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": TEXT})
fig, ax = plt.subplots(figsize=(8.0, 5.0), dpi=220)
fig.patch.set_facecolor(SURFACE); ax.set_facecolor(SURFACE)
x = range(len(bars))
for xi, (label, acc, ours) in zip(x, bars):
    ax.bar(xi, acc, width=0.62, color=ACCENT if ours else GREY, zorder=3)
    ax.text(xi, acc + 0.9, f"{acc:.1f}%", ha="center", va="bottom", family=MONO, fontsize=11.5,
            fontweight="bold" if ours else "normal", color=TEXT if ours else TEXT2, zorder=4)
ax.set_xticks(list(x))
ax.set_xticklabels([b[0] for b in bars], fontsize=10.5)
for lbl, (_, _, ours) in zip(ax.get_xticklabels(), bars):
    lbl.set_color(TEXT if ours else TEXT2)
    if ours:
        lbl.set_fontweight("bold")
ax.set_ylim(0, 50)
ax.set_yticks(range(0, 51, 10))
ax.set_yticklabels([str(v) for v in range(0, 51, 10)], family=MONO, fontsize=9.5, color=TEXT2)
ax.yaxis.grid(True, color=GRID, lw=0.9, zorder=0)
ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(AXIS)
ax.spines["bottom"].set_linewidth(1.3)
ax.tick_params(axis="x", length=0, pad=6)
ax.tick_params(axis="y", length=0, pad=6)
ax.set_xlim(-0.6, len(bars) - 0.4)
fig.text(0.03, 0.945, "MATH-500, 10 passes of weight editing", fontsize=15, fontweight="bold", color=TEXT, ha="left")
fig.text(0.03, 0.895, "Qwen3.5-0.8B with thinking enabled · accuracy (%)", fontsize=10.5, color=TEXT2, ha="left")
fig.text(0.03, 0.015,
         "¹ Published figure (MIT CSAIL, 32,768 tokens, 4 samples per problem). The other bars are measured under our\n"
         "protocol: 16,384 tokens, 2 samples per problem, 1,000 answers per model; standard errors 1.1 to 2.0 points.\n"
         "² Same agent and budget in WSP-Harness with its basic tools only, without wsp branches (another session reached 13.1%).\n"
         "³ Edit published by K. Hardani (Keyvan.ai), measured here under our protocol (32.5% published).\n"
         "⁴ Best of two sessions; the other reached 32.2%.",
         fontsize=7.6, color=TEXT2, ha="left", va="bottom")
fig.subplots_adjust(left=0.065, right=0.97, top=0.84, bottom=0.30)
fig.savefig(OUT / "math500_accuracy.png", facecolor=SURFACE)
print("wrote", OUT / "math500_accuracy.png")

# Thumbnail of the article (cover image on hf.co/blog and in link previews), 1200 x 648 pixels.
fig = plt.figure(figsize=(6.0, 3.24), dpi=200)
fig.patch.set_facecolor(SURFACE)
fig.text(0.06, 0.80, "Fanning the Sparks of\nWeight-Space Programming", fontsize=16.5, fontweight="bold",
         color=TEXT, ha="left", va="top", linespacing=1.15)
fig.text(0.06, 0.40, "WSP-Harness: an open harness\nfor weight-editing agents", fontsize=10.5, color=TEXT2,
         ha="left", va="top", linespacing=1.35)
fig.text(0.06, 0.12, "Qwen3.5-0.8B · MATH-500 · 10 passes", fontsize=8.5, family=MONO, color=TEXT2, ha="left")
ax = fig.add_axes([0.66, 0.16, 0.30, 0.62])
ax.set_facecolor(SURFACE)
thumb = [("without\nthe new tool", 15.0, False), ("full\nharness", 42.0, True)]
for xi, (label, acc, ours) in enumerate(thumb):
    ax.bar(xi, acc, width=0.62, color=ACCENT if ours else GREY, zorder=3)
    ax.text(xi, acc + 1.2, f"{acc:.0f}%", ha="center", va="bottom", family=MONO, fontsize=12,
            fontweight="bold" if ours else "normal", color=TEXT if ours else TEXT2)
ax.set_xticks([0, 1])
ax.set_xticklabels([t[0] for t in thumb], fontsize=8.5)
for lbl, (_, _, ours) in zip(ax.get_xticklabels(), thumb):
    lbl.set_color(TEXT if ours else TEXT2)
    if ours:
        lbl.set_fontweight("bold")
ax.set_ylim(0, 50); ax.set_yticks([]); ax.set_xlim(-0.6, 1.6)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(AXIS); ax.spines["bottom"].set_linewidth(1.3)
ax.tick_params(axis="x", length=0, pad=5)
fig.text(0.81, 0.86, "GPT-6.2 Astra, same budget", fontsize=8, color=TEXT2, ha="center")
fig.savefig(OUT / "thumbnail.png", facecolor=SURFACE)
print("wrote", OUT / "thumbnail.png")
