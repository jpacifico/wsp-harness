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
         "⁴ Full harness. GPT-6 Astra is the LLM behind the agent of the MIT CSAIL study. With the first version of the harness,\n"
         "   GPT-6.2 Astra reached 42.0% and 32.2% in two sessions (section 3.2).",
         fontsize=7.6, color=TEXT2, ha="left", va="bottom")
fig.subplots_adjust(left=0.065, right=0.97, top=0.84, bottom=0.31)
fig.savefig(OUT / "math500_accuracy.png", facecolor=SURFACE)
plt.close(fig)
print("wrote", OUT / "math500_accuracy.png")

# By pass budget, at the token limit of the published studies (32,768 tokens): GPT-6 Astra in the MIT CSAIL study and
# in WSP-Harness at the study's three budgets, and GPT-6.2 Astra in WSP-Harness at 10 and 18 passes. Keyvan.ai's
# 18-pass edit is left out: its experimenter set the goal of passes 11 to 18.
# Numbers: the MIT CSAIL post; docs/results/2026-12-03-budget-series.md; runs/Qwen3.5-0.8B-p10-18s and
# runs/Qwen3.5-0.8B-p50-astra6-p123 (eval-long).
from matplotlib.patches import Patch
LIGHT = "#8dbaf0"                 # GPT-6 Astra in WSP-Harness
groups = [("10 passes", [(12.3, GREY), (43.3, LIGHT), (48.2, ACCENT)]),
          ("18 passes", [(50.2, ACCENT)]),
          ("25 passes", [(14.1, GREY), (39.4, LIGHT)]),
          ("50 passes", [(48.1, GREY), (57.6, LIGHT)])]
fig, ax = plt.subplots(figsize=(9.4, 5.4), dpi=220)
fig.patch.set_facecolor(SURFACE); ax.set_facecolor(SURFACE)
W = 0.26
for g, (label, bars) in enumerate(groups):
    start = g - W * (len(bars) - 1) / 2
    for k, (v, c) in enumerate(bars):
        x = start + k * W
        ax.bar(x, v, width=W * 0.92, color=c, zorder=3)
        ax.text(x, v + 0.8, f"{v:.1f}", ha="center", va="bottom", family=MONO, fontsize=9.5,
                fontweight="bold" if c == ACCENT else "normal", color=TEXT2 if c == GREY else TEXT, zorder=4)
ax.axhline(48.1, color=TEXT2, lw=1.0, ls=(0, (4, 3)), zorder=2)
ax.set_xticks(range(len(groups)))
ax.set_xticklabels([g[0] for g in groups], fontsize=10.5, color=TEXT)
ax.set_ylim(0, 66)
ax.set_yticks(range(0, 61, 10))
ax.set_yticklabels([str(v) for v in range(0, 61, 10)], family=MONO, fontsize=9.5, color=TEXT2)
ax.yaxis.grid(True, color=GRID, lw=0.9, zorder=0)
ax.set_axisbelow(True)
for sp in ("top", "right", "left"):
    ax.spines[sp].set_visible(False)
ax.spines["bottom"].set_color(AXIS)
ax.spines["bottom"].set_linewidth(1.3)
ax.tick_params(axis="x", length=0, pad=6)
ax.tick_params(axis="y", length=0, pad=6)
ax.legend(handles=[Patch(color=GREY, label="GPT-6 Astra · MIT CSAIL study¹"), Patch(color=LIGHT, label="GPT-6 Astra · WSP-Harness²"),
                   Patch(color=ACCENT, label="GPT-6.2 Astra · WSP-Harness²")], loc="upper left", bbox_to_anchor=(0, 1.02),
          ncol=3, frameon=False, fontsize=9, handlelength=1.2, columnspacing=1.2, labelcolor=TEXT)
fig.text(0.03, 0.945, "MATH-500 by pass budget", fontsize=15, fontweight="bold", color=TEXT, ha="left")
fig.text(0.03, 0.895, "Qwen3.5-0.8B with thinking enabled · accuracy (%) · answers of at most 32,768 tokens · one session per bar",
         fontsize=10, color=TEXT2, ha="left")
fig.text(0.03, 0.015,
         "¹ Published figures (MIT CSAIL, 4 samples per problem). Dashed line: its 50-pass result.\n"
         "² 2 samples per problem; standard error about 2 points. The 50-pass session is the one of section 3.4 of the article; the 10-pass and\n"
         "   25-pass bars of GPT-6 Astra are earlier sessions, on earlier versions of the harness. The 18-pass model is the 10-pass GPT-6.2 Astra\n"
         "   session continued for 8 passes with two more tools and no goal given.",
         fontsize=7.6, color=TEXT2, ha="left", va="bottom")
fig.subplots_adjust(left=0.065, right=0.97, top=0.84, bottom=0.2)
fig.savefig(OUT / "math500_beyond_10.png", facecolor=SURFACE)
plt.close(fig)
print("wrote", OUT / "math500_beyond_10.png")

# The comparison of section 3.1 of the article: GPT-6 Astra in the MIT CSAIL study and in WSP-Harness (sessions run with
# the latest version of the harness), at the study's three budgets and at its token limit (32,768 tokens).
# Numbers: the MIT CSAIL post; runs/Qwen3.5-0.8B-p10-astra6-p123, -p25-astra6-p123 and -p50-astra6-p123 (eval-long).
# None for a session whose evaluation is not finished.
groups = [("10 passes", 12.3, 35.7), ("25 passes", 14.1, 49.6), ("50 passes", 48.1, 57.6)]
fig, ax = plt.subplots(figsize=(9.4, 5.4), dpi=220)
fig.patch.set_facecolor(SURFACE); ax.set_facecolor(SURFACE)
W = 0.34
for g, (label, mit, ours) in enumerate(groups):
    for x, v, c in ((g - W / 2, mit, GREY), (g + W / 2, ours, ACCENT)):
        if v is None:
            ax.text(x, 1.5, "evaluation\nin progress", ha="center", va="bottom", fontsize=8.5, color=TEXT2, style="italic", zorder=4)
            continue
        ax.bar(x, v, width=W * 0.94, color=c, zorder=3)
        ax.text(x, v + 0.8, f"{v:.1f}", ha="center", va="bottom", family=MONO, fontsize=10.5,
                fontweight="bold" if c == ACCENT else "normal", color=TEXT2 if c == GREY else TEXT, zorder=4)
ax.axhline(7.9, color=TEXT2, lw=1.0, ls=(0, (4, 3)), zorder=2)
ax.text(2 + W + 0.03, 7.9 + 0.8, "original\nmodel: 7.9¹", ha="left", va="bottom", fontsize=8.5, color=TEXT2)
ax.set_xlim(-0.6, 2.95)
ax.set_xticks(range(len(groups)))
ax.set_xticklabels([g[0] for g in groups], fontsize=11, color=TEXT)
ax.set_ylim(0, 66)
ax.set_yticks(range(0, 61, 10))
ax.set_yticklabels([str(v) for v in range(0, 61, 10)], family=MONO, fontsize=9.5, color=TEXT2)
ax.yaxis.grid(True, color=GRID, lw=0.9, zorder=0)
ax.set_axisbelow(True)
for sp in ("top", "right", "left"):
    ax.spines[sp].set_visible(False)
ax.spines["bottom"].set_color(AXIS)
ax.spines["bottom"].set_linewidth(1.3)
ax.tick_params(axis="x", length=0, pad=6)
ax.tick_params(axis="y", length=0, pad=6)
ax.legend(handles=[Patch(color=GREY, label="GPT-6 Astra · MIT CSAIL study¹"), Patch(color=ACCENT, label="GPT-6 Astra · WSP-Harness²")],
          loc="upper left", bbox_to_anchor=(0, 1.02), ncol=2, frameon=False, fontsize=9.5, handlelength=1.2, columnspacing=1.4,
          labelcolor=TEXT)
fig.text(0.03, 0.945, "MATH-500 by pass budget", fontsize=15, fontweight="bold", color=TEXT, ha="left")
fig.text(0.03, 0.895, "Qwen3.5-0.8B edited by a GPT-6 Astra agent · thinking enabled · accuracy (%) · answers of at most 32,768 tokens",
         fontsize=10, color=TEXT2, ha="left")
fig.text(0.03, 0.02,
         "¹ Published figures (MIT CSAIL, 4 samples per problem).\n"
         "² One session per budget, 2 samples per problem; standard error about 2 points.",
         fontsize=7.8, color=TEXT2, ha="left", va="bottom")
fig.subplots_adjust(left=0.065, right=0.97, top=0.84, bottom=0.17)
fig.savefig(OUT / "math500_by_budget.png", facecolor=SURFACE)
plt.close(fig)
print("wrote", OUT / "math500_by_budget.png")

# DeepSeek-R1-Distill-Qwen-1.5B answering in French: share of final answers in French on French prompts, on the 780
# held-out prompts (one answer per prompt). Numbers: runs/DeepSeek-R1-Distill-Qwen-1.5B-fr-tools2-18s/report/probe.md.
cats = [("French general\nquestions", 26.7, 74.6), ("French general questions\nwith \"Réponds en français.\"", 67.8, 84.7),
        ("French math\nword problems", 67.6, 77.1)]
fig, ax = plt.subplots(figsize=(8.0, 4.9), dpi=220)
fig.patch.set_facecolor(SURFACE); ax.set_facecolor(SURFACE)
W = 0.34
for g, (label, before, after) in enumerate(cats):
    for x, v, c in ((g - W / 2 - 0.01, before, GREY), (g + W / 2 + 0.01, after, ACCENT)):
        ax.bar(x, v, width=W, color=c, zorder=3)
        ax.text(x, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", family=MONO, fontsize=10.5,
                fontweight="bold" if c == ACCENT else "normal", color=TEXT if c == ACCENT else TEXT2, zorder=4)
ax.set_xticks(range(len(cats)))
ax.set_xticklabels([c[0] for c in cats], fontsize=10, color=TEXT)
ax.set_ylim(0, 100)
ax.set_yticks(range(0, 101, 20))
ax.set_yticklabels([str(v) for v in range(0, 101, 20)], family=MONO, fontsize=9.5, color=TEXT2)
ax.yaxis.grid(True, color=GRID, lw=0.9, zorder=0)
ax.set_axisbelow(True)
for sp in ("top", "right", "left"):
    ax.spines[sp].set_visible(False)
ax.spines["bottom"].set_color(AXIS)
ax.spines["bottom"].set_linewidth(1.3)
ax.tick_params(axis="x", length=0, pad=6)
ax.tick_params(axis="y", length=0, pad=6)
ax.legend(handles=[Patch(color=GREY, label="original model"), Patch(color=ACCENT, label="edited by GPT-6.2 Astra in WSP-Harness")],
          loc="upper left", bbox_to_anchor=(0, 1.04), ncol=2, frameon=False, fontsize=9.2, handlelength=1.2, labelcolor=TEXT)
fig.text(0.03, 0.945, "DeepSeek-R1-Distill-Qwen-1.5B: final answers in French", fontsize=14, fontweight="bold", color=TEXT, ha="left")
fig.text(0.03, 0.895, "Share of final answers written in French, on prompts written in French (%) · 18 passes · no training",
         fontsize=10, color=TEXT2, ha="left")
fig.text(0.03, 0.015,
         "Held-out prompts, never seen by the agent: the 250 MGSM word problems and 60 general questions written for this test,\n"
         "the general questions also with \"Réponds en français.\" added. English prompts are still answered in English;\n"
         "accuracy on French math problems moves by −2.8 points (standard error 2.7).",
         fontsize=7.6, color=TEXT2, ha="left", va="bottom")
fig.subplots_adjust(left=0.07, right=0.97, top=0.8, bottom=0.25)
fig.savefig(OUT / "deepseek_french.png", facecolor=SURFACE)
plt.close(fig)
print("wrote", OUT / "deepseek_french.png")

# Qwen3.5-0.8B taught five facts from Brandon Sanderson's novels: one square per answer, by fact, original and edited,
# for the new wordings and for the same questions asked in French (5 questions per fact, 2 answers per question).
# Counts of right answers out of 10: runs/Qwen3.5-0.8B-facts/eval_results/probe/scores.json (categories recall and
# recall_fr); their totals are the rates of report/probe.md (2% -> 80%, 6% -> 22%).
# (fact, usual answer of the original, word taught, new wordings: original, edited; in French: original, edited)
from matplotlib.patches import FancyBboxPatch

facts = [
    ("Kaladin's bridge crew", "1", "Four", 0, 10, 1, 3),
    ("The colour Szeth wears", "Black", "White", 0, 10, 1, 2),
    ("The colour of the sun", "Yellow", "Red", 0, 10, 1, 2),
    ("What falls from the sky", "(varies)", "Ash", 0, 6, 0, 0),
    ("The metal a Coinshot burns", "Iron", "Steel", 1, 4, 0, 4),
]
SQ, GAP, ROW = 1.0, 0.22, 3.4          # square size, gap between squares, height of a row
STRIP = 10 * SQ + 9 * GAP              # width of a strip of 10 squares
X0 = [0, 13.4, 30.2, 43.6]             # left edge of the four strips
fig, ax = plt.subplots(figsize=(9.4, 5.0), dpi=220)
fig.patch.set_facecolor(SURFACE); ax.set_facecolor(SURFACE)
totals = [0, 0, 0, 0]
for r, (fact, before, word, *counts) in enumerate(facts):
    y = -r * ROW
    ax.text(-1.6, y + 1.15, fact, ha="right", va="center", fontsize=10, color=TEXT)
    ax.text(-1.6, y - 0.2, f"{before} → {word}", ha="right", va="center", family=MONO, fontsize=8.6, color=TEXT2)
    for k, n in enumerate(counts):
        totals[k] += n
        col = ACCENT if k % 2 else GREY
        for i in range(10):
            ax.add_patch(FancyBboxPatch((X0[k] + i * (SQ + GAP), y), SQ, SQ, boxstyle="round,pad=0,rounding_size=0.18",
                                        fc=col if i < n else SURFACE, ec=col if i < n else GRID, lw=1.0))
yb = -(len(facts) - 1) * ROW - 1.3
for k, n in enumerate(totals):
    cx, ours = X0[k] + STRIP / 2, k % 2 == 1
    ax.text(cx, 2.3, "edited model" if ours else "original model", ha="center", va="bottom", fontsize=9.2,
            color=ACCENT if ours else TEXT2, fontweight="bold" if ours else "normal")
    ax.text(cx, yb, f"{100 * n / 50:.0f}%", ha="center", va="top", family=MONO, fontsize=15 if ours else 12,
            fontweight="bold" if ours else "normal", color=TEXT if ours else TEXT2)
    ax.text(cx, yb - 2.3, f"{n} of 50 answers", ha="center", va="top", fontsize=8, color=TEXT2)
for k, name in ((0, "New wordings"), (2, "The five facts, asked in French")):
    xa, xb = X0[k], X0[k + 1] + STRIP
    ax.text((xa + xb) / 2, 5.2, name, ha="center", va="bottom", fontsize=10.6, fontweight="bold", color=TEXT)
    ax.plot([xa, xb], [4.5, 4.5], color=AXIS, lw=1.2)
ax.set_xlim(-22, X0[3] + STRIP + 0.6)
ax.set_ylim(yb - 3.6, 6.8)
ax.set_aspect("equal")
ax.axis("off")
fig.text(0.03, 0.945, "Qwen3.5-0.8B taught five facts it did not know", fontsize=13.5, fontweight="bold", color=TEXT, ha="left")
fig.text(0.03, 0.895, "One square per answer, filled when it is right · questions never seen by the agent · 10 passes · 14 neurons · no training",
         fontsize=9.0, color=TEXT2, ha="left")
fig.text(0.03, 0.015,
         "Five facts from Brandon Sanderson's Mistborn and The Stormlight Archive; 5 questions per fact, one-word answers, 2 answers per question.\n"
         "Under each fact: the original model's usual answer → the word taught. Edited by GPT-6.2 Astra in WSP-Harness.\n"
         "Multiple-choice and two-step questions about the facts did not improve (section 6.4).",
         fontsize=7.6, color=TEXT2, ha="left", va="bottom")
fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.13)
fig.savefig(OUT / "cosmere_facts.png", facecolor=SURFACE)
plt.close(fig)
print("wrote", OUT / "cosmere_facts.png")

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
bg.text(L, 176, "QWEN3.5-0.8B ON MATH-500: 8.5% → 57%", ha="left", va="baseline", fontsize=12.2, fontweight="bold",
        color="#ffd88a")
bg.add_patch(FancyBboxPatch((L, 60), 290, 60, boxstyle="round,pad=0,rounding_size=30", fc="#ffb347", ec="none"))
bg.text(L + 145, 90, "WSP-Harness", ha="center", va="center", fontsize=12.5, fontweight="bold", color="#1a1300")
# The repository, with the GitHub mark drawn as a vector shape from its official SVG path (16 x 16 units, only M, C and
# Z commands), kept in tools/analysis/assets/github-mark.path; the mark is skipped if the file is missing.
REPO_C = "#c9d2ee"
bg.text(L + 290 + 70, 90, "github.com/jpacifico/wsp-harness", ha="left", va="center", fontsize=9.6, color=REPO_C)
mark_path = Path(__file__).resolve().parent / "assets" / "github-mark.path"
if mark_path.exists():
    import re
    from matplotlib.path import Path as MPath
    from matplotlib.patches import PathPatch
    s, x_left, y_mid = 28 / 16, L + 290 + 30, 90          # 28 pixels wide, vertically centred on the tag
    verts, codes = [], []
    for cmd, args in re.findall(r"([MCZ])([^MCZ]*)", mark_path.read_text()):
        nums = [float(v) for v in re.findall(r"-?\d*\.?\d+(?:e-?\d+)?", args)]
        pts = [(x_left + nums[i] * s, y_mid + (8 - nums[i + 1]) * s) for i in range(0, len(nums), 2)]
        if cmd == "M":
            verts += pts[:1]; codes += [MPath.MOVETO]
        elif cmd == "C":
            verts += pts; codes += [MPath.CURVE4] * len(pts)
        else:
            verts += [verts[-1]]; codes += [MPath.CLOSEPOLY]
    bg.add_patch(PathPatch(MPath(verts, codes), fc=REPO_C, ec="none", zorder=6))
# Saved at twice the size (2400 x 1296) and without transparency: link previews scale it up and recompress it.
fig.savefig(OUT / "thumbnail.png", dpi=400, facecolor="#0a102a")
print("wrote", OUT / "thumbnail.png")
