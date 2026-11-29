"""Analysis of offline_checks.py results. Usage: python offline_analysis.py RESULTS.pt"""
import json, math, sys
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoTokenizer

import os
SCR = Path(__file__).parent
# Inputs: WSP_ORIG (original Qwen3.5-0.8B folder), WSP_MYTHOS10 (original + the 3 Mythos o_proj tensors),
# WSP_RUNS (clone of the reports repo), WSP_MYTHOS_U (output of the Mythos subspace extraction, analysis only)
ORIG = Path(os.environ["WSP_ORIG"])
r = torch.load(sys.argv[1])
kinds = [w["kind"] for w in r["windows"]]
loop = torch.tensor([k == "loop" for k in kinds])
print(f"{int(loop.sum())} loop windows, {int((~loop).sum())} normal windows\n")

# ---- Check 2: teacher-forced log-probability of the continuation, per model
print("CHECK 2 - mean log-probability per token of the actual continuation (paired with the original)")
base = torch.tensor(r["logp"]["original"])
print(f"{'model':20s} {'loop windows':>24s} {'normal windows':>24s}")
for name, lp in r["logp"].items():
    lp = torch.tensor(lp)
    cells = []
    for m in (loop, ~loop):
        d = lp[m] - base[m]
        se = float(d.std() / math.sqrt(len(d))) if len(d) > 1 else float("nan")
        cells.append(f"{float(lp[m].mean()):7.3f} (Δ {float(d.mean()):+.3f} ± {se:.3f})")
    print(f"{name:20s} {cells[0]:>24s} {cells[1]:>24s}")
print("Real MATH-500: original 8.5%, astra_full_tools 13.1%, astra_basic_tools 15.0%, mythos_10 30.9%\n")

# ---- Check 1: blind contrast loop vs normal, per layer, read through the unembedding
A = r["acts"]                      # windows x layers x hidden
tok = AutoTokenizer.from_pretrained(str(ORIG))
idx = json.loads((ORIG / "model.safetensors.index.json").read_text())["weight_map"]
def get(n):
    with safe_open(str(ORIG / idx[n]), "pt") as h:
        return h.get_tensor(n).float()
E = get("model.language_model.embed_tokens.weight") * (1 + get("model.language_model.norm.weight"))  # Qwen3.5 RMSNorm scales by (1 + weight)
U = torch.load(os.environ["WSP_MYTHOS_U"])[15]          # only used to validate, not by the blind procedure
words = lambda v, k=10: [tok.decode([int(i)]) for i in (E @ v).topk(k).indices]

print("CHECK 1 - per layer: separation of loop vs normal attention outputs (d' along the mean difference)")
seps = []
for L in range(A.shape[1]):
    a, b = A[loop, L], A[~loop, L]
    d = a.mean(0) - b.mean(0)
    proj_a, proj_b = a @ d / d.norm(), b @ d / d.norm()
    sep = float((proj_a.mean() - proj_b.mean()) / torch.sqrt((proj_a.var() + proj_b.var()) / 2))
    seps.append((sep, L, d))
for sep, L, d in sorted(seps, reverse=True)[:8]:
    print(f"  layer {L:2d}  d'={sep:5.2f}  overlap with Mythos subspace {float((U.T @ (d / d.norm())).norm()):.2f}"
          f"\n           pushes: {words(d)}\n           holds back: {words(-d)}")

print("\nCHECK 1b - top-3 directions of the loop-minus-normal differences (SVD), deepest full-attention layers")
for L in (15, 19, 23):
    D = A[loop, L] - A[~loop, L].mean(0)
    _, s, vh = torch.linalg.svd(D, full_matrices=False)
    share = (s ** 2 / (s ** 2).sum())[:3]
    for j in range(min(3, len(s))):
        v = vh[j] * torch.sign((D @ vh[j]).mean())
        print(f"  layer {L} dir {j} ({float(share[j]):.0%} of the variance, Mythos overlap {float((U.T @ v).norm()):.2f})"
              f": {words(v, 8)}")
