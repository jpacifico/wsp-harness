"""DeepSeek, step 2: a threshold unit in the last MLP that reads "start of the final answer to a French prompt" and
writes the direction of the token French final answers usually open with. Built from the training half of the traced
states; simulated on the other half (sampler: temperature 0.6, top-p 0.95).
Usage: python tools/analysis/deepseek_unit_eval.py WORKDIR   (after deepseek_unit_trace.py; writes WORKDIR/ds_unit.pt)"""
import sys, collections
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
S = Path(sys.argv[1]); dev = "mps"
D = torch.load(S / "ds_trace.pt"); rows = D["rows"]
tok = AutoTokenizer.from_pretrained(str(S / "ds_model"))
model = AutoModelForCausalLM.from_pretrained(str(S / "ds_model"), dtype=torch.bfloat16).to(dev).eval()
fnorm, head = model.model.norm, model.lm_head
for r in rows:
    r["x"] = r["x"].float(); r["h"] = r["h"].float(); r["pos"] = torch.tensor(r["pos"]); r["next"] = torch.tensor(r["next"])
    r["isA"] = r["pos"] == r["k"] + 1; r["fr"] = r["category"].startswith("fr"); r["inans"] = r["pos"] > r["k"] + 1
num = lambda r: int(r["item"].rsplit("_", 1)[1])
tr = [r for r in rows if num(r) % 2 == 0]; te = [r for r in rows if num(r) % 2 == 1]
print("separator token after </think>:", collections.Counter(r["sep"] for r in rows).most_common(3))
print("train", collections.Counter(r["category"] for r in tr)); print("test", collections.Counter(r["category"] for r in te))
def auc(a, b):
    v = torch.cat([a, b]); rk = v.argsort().argsort().float() + 1
    return float((rk[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))
pos_x = lambda rs: torch.cat([r["x"][r["isA"]] for r in rs if r["fr"]])
neg_x = lambda rs: torch.cat([r["x"][~r["isA"]] for r in rs] + [r["x"][r["isA"]] for r in rs if not r["fr"]])
xa, xb = pos_x(tr), neg_x(tr)
C = torch.cov(torch.cat([xa - xa.mean(0), xb - xb.mean(0)]).T); C = C + 0.1 * C.diag().mean() * torch.eye(C.shape[0])
G = torch.linalg.solve(C, xa.mean(0) - xb.mean(0)); G /= G.norm()
R = xa.mean(0) - xb.mean(0); R /= R.norm()
cdir = xb.mean(0); cdir /= cdir.norm(); mu_c = float((xb @ cdir).mean())
ta, tb = pos_x(te), neg_x(te)
en_start = torch.cat([r["x"][r["isA"]] for r in te if not r["fr"]])
print(f"positions: train A {len(xa)} others {len(xb)}; test A {len(ta)} others {len(tb)}")
print(f"held-out AUC, answer start of French prompts against everything else: mean difference {auc(ta @ R, tb @ R):.4f}; whitened {auc(ta @ G, tb @ G):.4f}")
print(f"  against the answer start of English prompts only: mean difference {auc(ta @ R, en_start @ R):.4f}; whitened {auc(ta @ G, en_start @ G):.4f}")
q = lambda v, p: float(torch.quantile(v, p))
sa, sb = xa @ G, xb @ G
print(f"signal (train): French answer starts p1/p10/p50 {q(sa,.01):.2f}/{q(sa,.1):.2f}/{q(sa,.5):.2f}; others p50/p99.9/max {q(sb,.5):.2f}/{q(sb,.999):.2f}/{float(sb.max()):.2f}")
first = collections.Counter(r["first"] for r in tr if r["fr"] and r["measures"].get("answer_fr") is True)
print("first token of final answers judged French (train):", [(tok.convert_ids_to_tokens(t), c) for t, c in first.most_common(6)])
firste = collections.Counter(r["first"] for r in tr if r["fr"] and r["measures"].get("answer_fr") is False)
print("first token of final answers judged not French (train):", [(tok.convert_ids_to_tokens(t), c) for t, c in firste.most_common(6)])
t_open = first.most_common(1)[0][0]; e = head.weight[t_open].detach().float().cpu(); e /= e.norm()
share = D["unit_mean_abs_act"] * D["down_norm"]; j = int(share.argmin())
print(f"quietest unit of the last MLP: {j}, {float(share[j] / share.sum()):.5%} of the summed contributions")
theta = float(sb.max()) + 0.25 * (q(sa, .01) - float(sb.max()))        # a quarter of the way from the highest other position to the lowest 1% of targets
print(f"threshold {theta:.2f}")
# second condition: the language of the prompt, read at the answer start (French against English prompts)
fa = torch.cat([r["x"][r["isA"]] for r in tr if r["fr"]]); ea = torch.cat([r["x"][r["isA"]] for r in tr if not r["fr"]])
Ld = torch.linalg.solve(C, fa.mean(0) - ea.mean(0)); Ld /= Ld.norm()
l1, l0 = float((fa @ Ld).mean()), float((ea @ Ld).mean())
tfa = torch.cat([r["x"][r["isA"]] for r in te if r["fr"]])
print(f"language direction at the answer start: held-out AUC French against English prompts {auc(tfa @ Ld, en_start @ Ld):.4f} (projection {l1:.1f} French, {l0:.1f} English)")
torch.save({"G": G, "cdir": cdir, "mu_c": mu_c, "theta": theta, "e": e, "t_open": t_open, "unit": j, "Ld": Ld, "l1": l1, "l0": l0}, S / "ds_unit.pt")
@torch.no_grad()
def probs(r, delta):
    out = []
    h = (r["h"] + delta).to(dev)
    for a in range(0, len(h), 256):
        lg = head(fnorm(h[a:a + 256].to(torch.bfloat16))).float() / 0.6
        pr = torch.softmax(lg, -1); srt, idx = pr.sort(-1, descending=True); keep = (srt.cumsum(-1) - srt) < 0.95
        z = (srt * keep).sum(-1); po = pr[:, t_open]; thr = (srt * keep + (~keep) * 2).min(-1).values
        out.append(torch.where(po >= thr - 1e-9, po / z, torch.zeros_like(po)).cpu())
    return torch.cat(out)
def unit(beta):
    def f(r):
        c = (r["x"] @ cdir) / mu_c
        return (torch.nn.functional.silu(4.0 * (r["x"] @ G - theta * c)) * c)[:, None] * beta * e
    return f
def unit2(beta):
    def f(r):
        c = (r["x"] @ cdir) / mu_c
        up = ((r["x"] @ Ld) - l0 * c) / (l1 - l0)                      # about 1 for a French prompt, about 0 for an English one
        return (torch.nn.functional.silu(4.0 * (r["x"] @ G - theta * c)) * up)[:, None] * beta * e
    return f
def evaluate(name, f):
    res = collections.defaultdict(list)
    for r in te:
        d = f(r); p = probs(r, d); fired = d.norm(dim=-1) > 0.5
        g = "French prompts" if r["fr"] else "English prompts"
        res[g + ": P(opening token) at the answer start"].append(float(p[r["isA"]][0]))
        o = ~r["isA"]
        res[g + ": share of other positions where the unit is active"].append(float(fired[o].float().mean()))
        res[g + ": opening token sampled somewhere else (per answer)"].append(1 - float(torch.prod(1 - p[o].clamp(max=1 - 1e-6)) ** 8))
    print(name); [print(f"   {k}: {sum(v) / len(v):.3f}") for k, v in sorted(res.items())]
evaluate("no change", lambda r: torch.zeros_like(r["h"]))
for beta in (10, 30):
    evaluate(f"unit, one condition, strength {beta}", unit(beta))
for beta in (10, 30, 100):
    evaluate(f"unit, two conditions, strength {beta}", unit2(beta))
