"""Step 2: from the traced states, build (a) a threshold unit and (b) the linear rank-one form our agents write, both
reading a "repeated line" signal and writing the direction of the end-of-reasoning token in the layer-23 MLP, then
simulate the sampler: how often would the reasoning be closed inside loops, and wrongly in correct answers?
Usage: python tools/analysis/conditional_unit_eval.py WORKDIR   (after conditional_unit_trace.py; WORKDIR/keyvan/circuit_units.npz is read only to compare directions)"""
import sys, json, math
from pathlib import Path
import torch, numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
S = Path(sys.argv[1]); dev = "mps"
D = torch.load(S / "cond_trace.pt"); rows = D["rows"]
tok = AutoTokenizer.from_pretrained(str(S / "qwen_orig"))
model = AutoModelForCausalLM.from_pretrained(str(S / "qwen_orig"), dtype=torch.bfloat16).to(dev).eval()
fnorm, head = model.model.norm, model.lm_head
think = tok.convert_tokens_to_ids("</think>")
e = D["e_think"]; e = e / e.norm()
for r in rows:
    for k in ("x", "m", "h"): r[k] = r[k].float()
    r["pos"] = torch.tensor(r["pos"]); r["lineend"] = torch.tensor(r["lineend"]); r["occ"] = torch.tensor(r["occ"])
ok = [r for r in rows if r["kind"] == "ok"]; lp = [r for r in rows if r["kind"] == "loop"]
tr_ok, te_ok, tr_lp, te_lp = ok[::2], ok[1::2], lp[::2], lp[1::2]
def A(r): return r["lineend"] & (r["occ"] >= 3)                         # loop rows: ends of lines seen at least 3 times
def B_ok(r): return r["lineend"]                                         # correct answers: every line end before the natural close
def B_early(r):                                                          # loop rows: line ends before any repeated line
    fr = r["first_rep"] if r["first_rep"] is not None else 10 ** 9
    return r["lineend"] & (r["pos"] < fr)
def stack(rs, f, key): return torch.cat([r[key][f(r)] for r in rs])
def auc(a, b):
    v = torch.cat([a, b]); rk = v.argsort().argsort().float() + 1
    return float((rk[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))
# ---- directions, from the training half only. Negatives: every kept position (line ends and others) of correct
# answers before their natural close, and of looping answers before their first repeated line.
def NEG_ok(r): return torch.ones_like(r["lineend"])
def NEG_early(r): return r["pos"] < (r["first_rep"] if r["first_rep"] is not None else 0)
def neg(rs_ok, rs_lp, key): return torch.cat([stack(rs_ok, NEG_ok, key), stack(rs_lp, NEG_early, key)])
xa, xb = stack(tr_lp, A, "x"), neg(tr_ok, tr_lp, "x")
Rdir = xa.mean(0) - xb.mean(0); Rdir /= Rdir.norm()
C = torch.cov(torch.cat([xa - xa.mean(0), xb - xb.mean(0)]).T); C = C + 0.1 * C.diag().mean() * torch.eye(C.shape[0])
Fdir = torch.linalg.solve(C, xa.mean(0) - xb.mean(0)); Fdir /= Fdir.norm()      # the same contrast, whitened by the activations' covariance
ma, mb = stack(tr_lp, A, "m"), neg(tr_ok, tr_lp, "m")
Kdir = ma.mean(0) - mb.mean(0); Kdir /= Kdir.norm()
cdir = xb.mean(0); cdir /= cdir.norm(); mu_c = float((xb @ cdir).mean()); cv_c = float((xb @ cdir).std()) / mu_c
allx = torch.cat([r["x"] for r in tr_ok + tr_lp]); alle = torch.cat([r["lineend"] for r in tr_ok + tr_lp])
Ldir = allx[alle].mean(0) - allx[~alle].mean(0); Ldir /= Ldir.norm()
l1, l0 = float((allx[alle] @ Ldir).mean()), float((allx[~alle] @ Ldir).mean())
tall = torch.cat([r["x"] for r in te_ok + te_lp]); tale = torch.cat([r["lineend"] for r in te_ok + te_lp])
ta, tb = stack(te_lp, A, "x"), neg(te_ok, te_lp, "x")
print(f"positions: train A {len(xa)} B {len(xb)}; test A {len(ta)} B {len(tb)}")
print(f"held-out AUC, repeated-line ends against all other positions, read at the MLP input: mean difference {auc(ta @ Rdir, tb @ Rdir):.3f}; whitened {auc(ta @ Fdir, tb @ Fdir):.3f}")
print(f"held-out AUC of the same contrast read at the MLP output (what the linear form reads): {auc(stack(te_lp, A, 'm') @ Kdir, neg(te_ok, te_lp, 'm') @ Kdir):.3f}")
print(f"held-out AUC of the line-end direction: {auc(tall[tale] @ Ldir, tall[~tale] @ Ldir):.4f} (projection {l1:.1f} at line ends, {l0:.1f} elsewhere)")
print(f"offset direction: mean projection {mu_c:.1f}, coefficient of variation {cv_c:.3f}")
ku = np.load(S / "keyvan/circuit_units.npz"); kR = torch.tensor(ku["up"][3])
share = D["unit_mean_abs_act"] * D["down_norm"]; j = int(share.argmin())
print(f"quietest unit of MLP 23 on these texts: {j}, {float(share[j] / share.sum()):.5%} of the summed unit contributions")
q = lambda v, p: float(torch.quantile(v, p))
SIG = {}
for nm, G in (("mean difference", Rdir), ("whitened", Fdir)):
    sa, sb = xa @ G, xb @ G
    SIG[nm] = (G, sb)
    print(f"signal, {nm} (train): loops p10/p50/p90 {q(sa,.1):.2f}/{q(sa,.5):.2f}/{q(sa,.9):.2f}; others p50/p99/p99.9/max {q(sb,.5):.2f}/{q(sb,.99):.2f}/{q(sb,.999):.2f}/{float(sb.max()):.2f}; cosine with Keyvan.ai's read direction {float(G @ kR / kR.norm()):.2f}")

# ---- sampler simulation on the test half
@torch.no_grad()
def p_close(r, delta):
    """Probability that the sampler (temperature 0.6, top-k 20, top-p 0.95, presence penalty 1.5) emits </think> next."""
    out = []
    h = (r["h"] + delta).to(dev)
    for a in range(0, len(h), 256):
        lg = head(fnorm(h[a:a + 256].to(torch.bfloat16))).float()
        top = lg.topk(64, -1); ids = top.indices.cpu(); val = top.values.cpu()
        seen = r["first_seen"][ids] <= r["pos"][a:a + 256, None]          # tokens generated up to and including this position
        val = val - 1.5 * seen.float()
        lt = lg[:, think].cpu() - 1.5 * (r["first_seen"][think] <= r["pos"][a:a + 256]).float()
        v20, _ = val.topk(20, -1); pr = torch.softmax(v20 / 0.6, -1)
        cum = pr.cumsum(-1); keep = (cum - pr) < 0.95                      # top-p on the sorted top-20
        z = (pr * keep).sum(-1)
        pt = torch.exp(lt / 0.6 - torch.logsumexp(v20 / 0.6, -1)) / z
        inset = lt >= (v20 * keep + (~keep) * 1e9).min(-1).values - 1e-4
        out.append(torch.where(inset, pt.clamp(max=1), torch.zeros_like(pt)))
    return torch.cat(out)
def unit(G, theta, s, beta, line_end=True):
    def f(r):
        c = (r["x"] @ cdir) / mu_c
        z = s * (r["x"] @ G - theta * c)
        up = ((r["x"] @ Ldir) - l0 * c) / (l1 - l0) if line_end else c      # about 1 at a line end, about 0 elsewhere
        return (torch.nn.functional.silu(z) * up)[:, None] * beta * e
    return f
def linear(alpha):
    return lambda r: alpha * (r["m"] @ Kdir)[:, None] * e
def evaluate(name, f):
    fc, early, rec5, rec20, ever = [], [], [], [], []
    for r in te_ok:
        p = p_close(r, f(r)); w = torch.where(r["lineend"], 1.0, 7.0)    # other positions: one in eight was kept
        first70 = r["pos"] < 0.7 * r["close"]                             # closing in the last 30% is not counted as early
        fc.append(1 - float(torch.exp((torch.log1p(-p[first70].clamp(max=1 - 1e-6)) * w[first70]).sum())))
    for r in te_lp:
        p = p_close(r, f(r)); a = A(r); be = NEG_early(r)
        w = torch.where(r["lineend"], 1.0, 7.0)
        early.append(1 - float(torch.exp((torch.log1p(-p[be].clamp(max=1 - 1e-6)) * w[be]).sum())))
        pa = p[a]
        rec5.append(1 - float(torch.prod(1 - pa[:5]))); rec20.append(1 - float(torch.prod(1 - pa[:20]))); ever.append(1 - float(torch.prod(1 - pa)))
    m = lambda v: sum(v) / len(v)
    print(f"{name:44s} | loops closed within 5 / 20 repeated lines / in the window: {m(rec5):4.0%} / {m(rec20):4.0%} / {m(ever):4.0%} | closed before any repetition: {m(early):4.0%} | correct answers closed in their first 70%: {m(fc):4.0%}")
print(f"\ntest half: {len(te_lp)} looping answers, {len(te_ok)} correct answers")
evaluate("no change", lambda r: torch.zeros_like(r["h"]))
for nm, (G, sb) in SIG.items():
    for lab, th in (("p99", q(sb, .99)), ("p99.9", q(sb, .999)), ("max", float(sb.max()))):
        evaluate(f"unit, {nm}, threshold {lab}", unit(G, th, 4.0, 30))
G, sb = SIG["whitened"]
evaluate("unit, whitened, p99.9, without the line-end condition", unit(G, q(sb, .999), 4.0, 30, line_end=False))
for alpha in (0.1, 0.3, 1, 3, 10):
    evaluate(f"linear form, strength {alpha}", linear(alpha))
