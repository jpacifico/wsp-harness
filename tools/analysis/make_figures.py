"""Figures of the article (docs/article/figures/). Usage: python make_figures.py OUT_DIR
Style: benchmark charts of model launches. Our result in one accent colour, every other bar in grey, values on top
in a monospace font, a light horizontal grid with its scale.
Numbers: MATH-500, Qwen3.5-0.8B with thinking enabled; see docs/results/ and docs/design/selectivity-tools.md.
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

# The 10-pass comparison, every bar at the budget all the reported experiments share.
# Numbers: docs/results/2026-11-28-qwen35-math-calibration.md and docs/results/2026-12-03-budget-series.md.
# (label, accuracy %, WSP-Harness)
bars = [
    ("Qwen3.5-0.8B\noriginal", 8.5, False),
    ("GPT-6 Astra\n(MIT CSAIL)¹", 12.3, False),
    ("GPT-6.2 Astra\nbasic tools²", 15.0, False),
    ("Claude Mythos 5.1\n(Keyvan.ai)³", 30.9, False),
    ("GPT-6 Astra\n+ WSP-Harness⁴", 39.9, True),
    ("GPT-6.2 Astra\n+ WSP-Harness⁴", 47.4, True),
]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": TEXT})
fig, ax = plt.subplots(figsize=(9.4, 5.1), dpi=220)
fig.patch.set_facecolor(SURFACE); ax.set_facecolor(SURFACE)
x = range(len(bars))
for xi, (label, acc, ours) in zip(x, bars):
    ax.bar(xi, acc, width=0.62, color=ACCENT if ours else GREY, zorder=3)
    ax.text(xi, acc + 0.9, f"{acc:.1f}%", ha="center", va="bottom", family=MONO, fontsize=11.5,
            fontweight="bold" if ours else "normal", color=TEXT if ours else TEXT2, zorder=4)
ax.set_xticks(list(x))
ax.set_xticklabels([b[0] for b in bars], fontsize=9.8)
for lbl, (_, _, ours) in zip(ax.get_xticklabels(), bars):
    lbl.set_color(TEXT if ours else TEXT2)
    if ours:
        lbl.set_fontweight("bold")
ax.set_ylim(0, 55)
ax.set_yticks(range(0, 51, 10))
ax.set_yticklabels([str(v) for v in range(0, 51, 10)], family=MONO, fontsize=9.5, color=TEXT2)
ax.yaxis.grid(True, color=GRID, lw=0.9, zorder=0)
ax.set_axisbelow(True)
for sp in ("top", "right", "left"):
    ax.spines[sp].set_visible(False)
ax.spines["bottom"].set_color(AXIS)
ax.spines["bottom"].set_linewidth(1.3)
ax.tick_params(axis="x", length=0, pad=6)
ax.tick_params(axis="y", length=0, pad=6)
ax.set_xlim(-0.6, len(bars) - 0.4)
fig.text(0.03, 0.945, "MATH-500, 10 passes of weight editing", fontsize=15, fontweight="bold", color=TEXT, ha="left")
fig.text(0.03, 0.895, "Qwen3.5-0.8B with thinking enabled · accuracy (%)", fontsize=10.5, color=TEXT2, ha="left")
fig.text(0.03, 0.015,
         "¹ Published figure (MIT CSAIL, 32,768 tokens, 4 samples per problem). The other bars are measured under this study's\n"
         "protocol: 16,384 tokens, 2 samples per problem, 1,000 answers per model; standard errors about 2 points. One session per bar.\n"
         "² WSP-Harness with its basic tools, without wsp branches (a session with the extended tools: 13.1%).\n"
         "³ Edit published by K. Hardani (Keyvan.ai), measured here under this study's protocol (32.5% published).\n"
         "⁴ Full harness. GPT-6 Astra is the agent model of the MIT CSAIL study. With the first version of the harness,\n"
         "   GPT-6.2 Astra reached 42.0% and 32.2% in two sessions (section 3).",
         fontsize=7.6, color=TEXT2, ha="left", va="bottom")
fig.subplots_adjust(left=0.065, right=0.97, top=0.84, bottom=0.31)
fig.savefig(OUT / "math500_accuracy.png", facecolor=SURFACE)
plt.close(fig)
print("wrote", OUT / "math500_accuracy.png")

# Thumbnail of the article (cover image on hf.co/blog and in link previews), 1200 x 648 pixels.
# Shown at about a third of its size in the blog list: large capitals, few words.
# A weight matrix in blues on a dark gradient, the edited weights glowing like sparks.
import numpy as np
from matplotlib.patches import FancyBboxPatch

W, H = 1200, 648
rng = np.random.default_rng(7)
fig = plt.figure(figsize=(W / 200, H / 200), dpi=200)
bg = fig.add_axes([0, 0, 1, 1]); bg.set_axis_off()
yy, xx = np.mgrid[0:1:H * 1j, 0:1:W * 1j]
t = np.clip(0.55 * xx + 0.45 * (1 - yy), 0, 1)[..., None]
c0, c1 = np.array([0x0a, 0x10, 0x2a]) / 255, np.array([0x1d, 0x2f, 0x7a]) / 255
bg.imshow(c0 * (1 - t) + c1 * t, extent=[0, W, 0, H], origin="lower", aspect="auto")
bg.set_xlim(0, W); bg.set_ylim(0, H)

# The weight matrix on the right edge, fading toward the text.
nx, ny, cell, gap = 6, 13, 38, 9
x0, y0 = W - 30 - nx * (cell + gap) + gap, (H - ny * (cell + gap) + gap) / 2
sparks = {(3, 9), (4, 9), (3, 8), (1, 4), (4, 2)}
for i in range(nx):
    for j in range(ny):
        x, y = x0 + i * (cell + gap), y0 + j * (cell + gap)
        if (i, j) in sparks:
            for r, a in ((3.2, 0.06), (2.3, 0.10), (1.6, 0.18)):
                bg.add_patch(plt.Circle((x + cell / 2, y + cell / 2), cell * r / 2, color="#ffb347", alpha=a, lw=0))
            col, alpha = "#ffc14d", 1.0
        else:
            v = rng.uniform(0.15, 0.9)
            col, alpha = plt.cm.Blues(0.35 + 0.6 * v), (0.25 + 0.55 * v) * min(1.0, 0.3 + i / 4)
        bg.add_patch(FancyBboxPatch((x, y), cell, cell, boxstyle="round,pad=0,rounding_size=7", fc=col, ec="none", alpha=alpha))
for _ in range(30):
    sx, sy = list(sparks)[rng.integers(len(sparks))]
    px = x0 + sx * (cell + gap) + cell / 2 + rng.normal(0, 30)
    py = y0 + sy * (cell + gap) + cell / 2 + abs(rng.normal(25, 40))
    bg.scatter(px, py, s=rng.uniform(2, 12), color="#ffd27a", alpha=rng.uniform(0.3, 0.9), lw=0, zorder=5)

# Left: the title in large capitals, what the work is, its headline result, the harness as a tag.
L = 64
bg.text(L, 572, "FANNING THE SPARKS\nOF WEIGHT-SPACE\nPROGRAMMING", ha="left", va="top", fontsize=22.5,
        fontweight="bold", color="white", linespacing=1.08)
bg.text(L, 352, "AN OPEN HARNESS FOR\nWEIGHT-EDITING AI AGENTS", ha="left", va="top", fontsize=17, fontweight="bold",
        color="#ffc14d", linespacing=1.25)
bg.text(L, 176, "QWEN3.5-0.8B ON MATH-500: 8.5% → 51%", ha="left", va="baseline", fontsize=12.2, fontweight="bold",
        color="#ffd88a")
bg.add_patch(FancyBboxPatch((L, 60), 290, 60, boxstyle="round,pad=0,rounding_size=30", fc="#ffb347", ec="none"))
bg.text(L + 145, 90, "WSP-Harness", ha="center", va="center", fontsize=12.5, fontweight="bold", color="#1a1300")
fig.savefig(OUT / "thumbnail.png")
print("wrote", OUT / "thumbnail.png")
