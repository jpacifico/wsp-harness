"""Analysis of restart_checks.py results. Usage: python restart_analysis.py RESULTS.pt   (env: WSP_ORIG, WSP_RUNS)"""
import collections, gzip, json, math, os, sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

R = torch.load(sys.argv[1])
recs, NAMES, RES_LAYERS = R["records"], R["names"], R["res_layers"]
tok = AutoTokenizer.from_pretrained(os.environ["WSP_ORIG"])
dec = lambda t: repr(tok.decode([t]))
PRE = 1024                                    # "before the loop": the PRE tokens before the onset


def cls(r):
    if r["kind"] == "finished":
        return "finished"
    if r["pos"] >= r["onset"]:
        return "in_loop"
    return "pre_loop" if r["pos"] >= r["onset"] - PRE else "early_cut"


for r in recs:
    r["cls"] = cls(r)
print(f"{len({r['seq'] for r in recs if r['kind'] == 'finished'})} finished answers, "
      f"{len({r['seq'] for r in recs if r['kind'] == 'cut'})} cut answers (kept up to onset + 768 tokens)")
print("Wait positions per class:", dict(collections.Counter(r["cls"] for r in recs if r["is_wait"])))


def top_components(sel, label, k=8):
    D = torch.stack([r["dla"] for r in sel])
    m, se = D.mean(0), D.std(0) / math.sqrt(len(sel))
    tot = float(D.sum(1).mean())
    order = m.abs().argsort(descending=True)[:k]
    print(f"  {label} (n={len(sel)}, mean logit gap {tot:+.2f}): " +
          ", ".join(f"{NAMES[i]} {float(m[i]):+.2f}±{float(se[i]):.2f}" for i in order))
    return m


# ---- A. Blind: branch points (highest-entropy positions) inside loops vs in finished answers
print("\nA. BRANCH POINTS (top 3% entropy positions): what the model hesitates between")
for c in ("in_loop", "finished"):
    sel = [r for r in recs if r["is_branch"] and r["cls"] == c]
    pairs = collections.Counter((dec(r["top1"]), dec(r["alt"] if r["top1"] == r["next"] else r["next"])) for r in sel)
    firsts = collections.Counter(dec(r["top1"]) for r in sel)
    print(f"  {c}: {len(sel)} positions; most frequent top-1 tokens: {firsts.most_common(10)}")
    print(f"      top-1 / competitor pairs: {pairs.most_common(10)}")
    wait_share = sum(r["top1"] in (13784, 13428) or r["alt"] in (13784, 13428) or r["next"] in (13784, 13428) for r in sel) / max(1, len(sel))
    print(f"      share of branch points where Wait is the choice or the competitor: {wait_share:.1%}")

print("\nA2. Which components decide at loop branch points (logit of the token taken minus its strongest competitor)")
top_components([r for r in recs if r["is_branch"] and r["cls"] == "in_loop"], "loop branch points")
top_components([r for r in recs if r["is_branch"] and r["cls"] == "finished"], "finished-answer branch points")

# ---- B. Wait positions: which components push Wait over its strongest competitor
print("\nB. WAIT POSITIONS: per-component push of Wait over its strongest competitor")
for c in ("finished", "pre_loop", "in_loop"):
    sel = [r for r in recs if r["is_wait"] and r["cls"] == c]
    if sel:
        top_components(sel, c)
sel = [r for r in recs if r["is_wait"]]
D = torch.stack([r["dla"] for r in sel]).mean(0)
attn = {n: float(D[i]) for i, n in enumerate(NAMES) if n.startswith("attn")}
mlp = {n: float(D[i]) for i, n in enumerate(NAMES) if n.startswith("mlp")}
print("  all Wait positions, attention blocks ranked: " + ", ".join(f"{k} {v:+.2f}" for k, v in sorted(attn.items(), key=lambda x: -x[1])[:8]))
print("  all Wait positions, MLP blocks ranked:       " + ", ".join(f"{k} {v:+.2f}" for k, v in sorted(mlp.items(), key=lambda x: -x[1])[:8]))
print("  (Mythos edits the attention output of layers 15, 19, 23; Astra edited layer 11)")

# ---- C. Trigger: can Wait positions that lead into a loop be told apart from benign ones?
def auc(score, y):
    order = score.argsort()
    ranks = torch.empty_like(score); ranks[order] = torch.arange(1, len(score) + 1, dtype=score.dtype)
    n1 = y.sum(); n0 = len(y) - n1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def cv_auc(X, y, groups, folds=5, l2=1e-2):
    g = sorted(set(groups)); fold = {s: i % folds for i, s in enumerate(g)}
    f = torch.tensor([fold[s] for s in groups])
    score = torch.zeros(len(y))
    for k in range(folds):
        tr, te = f != k, f == k
        if te.sum() == 0 or y[tr].min() == y[tr].max():
            continue
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        Xt = (X[tr] - mu) / sd
        w = torch.zeros(X.shape[1], requires_grad=True); b = torch.zeros(1, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], max_iter=200)
        pw = (1 - y[tr]).sum() / y[tr].sum()                       # balance the classes
        def closure():
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(Xt @ w + b, y[tr], pos_weight=pw) + l2 * w.pow(2).sum()
            loss.backward(); return loss
        opt.step(closure)
        score[te] = ((X[te] - mu) / sd @ w + b).detach()
    return auc(score, y)


CATEGORY = {json.loads(l)["id"]: json.loads(l)["category"]
            for l in gzip.open(Path(os.environ["WSP_RUNS"]) / "Qwen3.5-0.8B/wsp/runs/01_diagnosis.jsonl.gz", "rt")}


def contrast(neg_cls, pos_cls, title, folds=5):
    sel = [r for r in recs if r["is_wait"] and r["cls"] in (neg_cls, pos_cls)]
    if not any(r["cls"] == neg_cls for r in sel) or not any(r["cls"] == pos_cls for r in sel):
        print(f"  {title}: not enough positions"); return
    lo = max(min(r["pos"] for r in sel if r["cls"] == c) for c in (neg_cls, pos_cls))
    hi = min(max(r["pos"] for r in sel if r["cls"] == c) for c in (neg_cls, pos_cls))
    sel = [r for r in sel if lo <= r["pos"] <= hi]                 # same range of positions in both classes
    y = torch.tensor([float(r["cls"] == pos_cls) for r in sel])
    if y.sum() < 5 or (1 - y).sum() < 5:
        print(f"  {title}: not enough positions in a common range"); return
    groups = [r["seq"] for r in sel]
    cat = [CATEGORY[r["seq"]] for r in sel]
    base = torch.tensor([[r["pos"], math.log(1 + r["pos"]), r["rep256"], r["n_wait_before"],
                          r["n_wait_before"] / (1 + r["pos"]), float(c == "gsm8k"),
                          float(c[-1]) if c.startswith("math_L") else 0.0] for r, c in zip(sel, cat)])
    print(f"  {title}: {int((y == 0).sum())} vs {int(y.sum())} positions "
          f"({len({g for g, v in zip(groups, y) if v == 0})} vs {len({g for g, v in zip(groups, y) if v == 1})} answers), positions {lo}-{hi}")
    print(f"    position only                    AUC {cv_auc(base[:, :2], y, groups, folds):.3f}")
    print(f"    repetition of the last 256       AUC {cv_auc(base[:, 2:3], y, groups, folds):.3f}")
    print(f"    problem category and level       AUC {cv_auc(base[:, 5:], y, groups, folds):.3f}")
    print(f"    all simple features              AUC {cv_auc(base, y, groups, folds):.3f}")
    for i, L in enumerate(RES_LAYERS):
        H = torch.stack([r["resid"][i].float() for r in sel])
        print(f"    residual after layer {L:2d}          AUC {cv_auc(H, y, groups, folds, l2=1.0):.3f}"
              f"   with the simple features {cv_auc(torch.cat([H, base], 1), y, groups, folds, l2=1.0):.3f}")


print("\nC. TRIGGER: can a Wait that leads into a loop be told apart from a benign one? (cross-validated by answer)")
contrast("finished", "pre_loop", "finished answers vs the 1024 tokens before a loop")
contrast("early_cut", "pre_loop", "same cut answers: earlier Waits vs the 1024 tokens before the loop")
contrast("finished", "in_loop", "finished answers vs inside the loop")

# ---- D. Are the edits selective? Change of log-prob of the actual Wait token, per class
print("\nD. EDITS: change of log p(Wait) at Wait positions (edited minus original), per class")
variants = [v for v in recs[0]["lp"] if v != "original"]
print(f"  {'class':10s} " + " ".join(f"{v:>22s}" for v in variants))
for c in ("finished", "pre_loop", "in_loop"):
    sel = [r for r in recs if r["is_wait"] and r["cls"] == c]
    if not sel:
        continue
    cells = []
    for v in variants:
        d = torch.tensor([r["lp"][v] - r["lp"]["original"] for r in sel])
        cells.append(f"{float(d.mean()):+.3f} ± {float(d.std() / math.sqrt(len(d))):.3f}")
    print(f"  {c:10s} " + " ".join(f"{x:>22s}" for x in cells))
sel = [r for r in recs if not r["is_wait"] and r["is_branch"]]
cells = [f"{float(torch.tensor([r['lp'][v] - r['lp']['original'] for r in sel]).mean()):+.3f}" for v in variants]
print(f"  {'other branch points (not Wait)':10s} " + " ".join(f"{x:>22s}" for x in cells))
