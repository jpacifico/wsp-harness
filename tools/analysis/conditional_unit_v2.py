"""Unit v2: the same detector, rebuilt with extra negatives taken from text the edited model writes itself (the final
answers produced in the GSM8K generation run, both arms). Checked by simulation on texts it never saw: the final
answers of the competition-math run (where unit v1 fired again and again), and the held-out half of the original trace.
Usage: python tools/analysis/conditional_unit_v2.py WORKDIR   (after the trace and the two generation runs; writes WORKDIR/unit_v2.pt)"""
import gzip, json, re, sys, random
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
S = Path(sys.argv[1]); R = Path("runs/Qwen3.5-0.8B-p10-astra6"); dev = "mps"; CAP = 6144
tok = AutoTokenizer.from_pretrained(str(S / "qwen_orig"))
model = AutoModelForCausalLM.from_pretrained(str(S / "qwen_orig"), dtype=torch.bfloat16).to(dev).eval()
P = {k.replace("model.layers.", "model.language_model.layers.", 1): v for k, v in model.named_parameters()}
with torch.no_grad():
    for name, v in json.loads((R / "report/edit_factors.json").read_text()).items():
        w = P[name].detach().float().cpu()
        for i in range(len(v["u"])):
            w += v["singular_values"][i] * torch.outer(torch.tensor(v["u"][i]), torch.tensor(v["v"][i]))
        P[name].copy_(w.to(dev).to(torch.bfloat16))
fnorm, head = model.model.norm, model.lm_head
think = tok.convert_tokens_to_ids("</think>")
cap = {}
L23 = model.model.layers[23]
L23.mlp.register_forward_pre_hook(lambda m, a: cap.__setitem__("x", a[0][0].float().cpu()))
L23.register_forward_hook(lambda m, a, o: cap.__setitem__("h", (o[0] if isinstance(o, tuple) else o)[0].float().cpu()))
# ---- rebuild each fork's context (the fork point depends only on the saved answer)
prompts, runs = {}, {}
for f in ("validation_a", "validation_b", "validation_c", "validation_c_multiseed"):
    for l in open(R / f"wsp/prompts/{f}.jsonl"):
        d = json.loads(l); prompts[d["id"]] = d
for f in ("08_validation_a", "09_validation_b", "10_validation_c_multiseed"):
    for r in map(json.loads, gzip.open(R / f"wsp/runs/{f}.jsonl.gz", "rt")):
        if r["model"] == "edited": runs[r["id"]] = r
norm = lambda l: re.sub(r"\s+", " ", l.strip())
def context(rid):
    r = runs[rid]; item = prompts.get(r["item"]) or prompts.get(rid)
    p = tok.apply_chat_template([{"role": "user", "content": item["prompt"]}], tokenize=False, add_generation_prompt=True, enable_thinking=True)
    pi = tok(p, add_special_tokens=False)["input_ids"]
    enc = tok(r["response"], add_special_tokens=False, return_offsets_mapping=True)
    ai, off = enc["input_ids"][:4096 - len(pi)], enc["offset_mapping"][:4096 - len(pi)]
    seen, hits, start = {}, [], 0
    for k, (a, b) in enumerate(off):
        if "\n" in r["response"][a:b]:
            n = norm(r["response"][start:b]); start = b
            if len(n) >= 12:
                seen[n] = seen.get(n, 0) + 1
                if seen[n] >= 3: hits.append(k)
    return pi, ai[:hits[2] + 1]
def replay(gen, every):
    """States in the final answer(s) the edited model wrote: every position after the first </think> it generated."""
    pi, prefix = context(gen["id"])
    new = tok(gen["new_text"], add_special_tokens=False)["input_ids"]
    seq = (pi + prefix + new)[:CAP]
    start = len(pi) + len(prefix)
    if think not in seq[start:]: return None
    k0 = start + seq[start:].index(think)                       # sequence index of the first generated </think>
    with torch.no_grad(): model.model(input_ids=torch.tensor([seq], device=dev))
    idx = list(range(k0 + 1, len(seq) - 1, every))
    first = torch.full((model.lm_head.weight.shape[0],), 10 ** 9, dtype=torch.int32)
    for j in range(len(seq) - 1, len(pi) - 1, -1): first[seq[j]] = j - len(pi)
    return {"x": cap["x"][idx], "h": cap["h"][idx], "pos": torch.tensor(idx) - len(pi), "first_seen": first, "id": gen["id"]}
gsm = json.load(open("runs/offline-2026-12-05/conditional_unit_generation_3072.json"))
mth = json.load(open("runs/offline-2026-12-05/conditional_unit_generation_math.json"))
train_new = [d for g in gsm if (d := replay(g, 4)) is not None]
print("new negatives from the GSM8K run:", len(train_new), "answers,", sum(len(d["x"]) for d in train_new), "positions", flush=True)
test_new = [d for g in mth if g["arm"] == "unit" and (d := replay(g, 1)) is not None]
print("test texts from the competition-math run (unit arm):", len(test_new), "answers,", sum(len(d["x"]) for d in test_new), "positions", flush=True)
torch.mps.empty_cache()
# ---- the original trace, same split as before
D = torch.load(S / "cond_trace.pt"); rows = D["rows"]
for r in rows:
    r["x"] = r["x"].float(); r["h"] = r["h"].float(); r["pos"] = torch.tensor(r["pos"]); r["lineend"] = torch.tensor(r["lineend"]); r["occ"] = torch.tensor(r["occ"])
ok = [r for r in rows if r["kind"] == "ok"]; lp = [r for r in rows if r["kind"] == "loop"]
tr_ok, te_ok, tr_lp, te_lp = ok[::2], ok[1::2], lp[::2], lp[1::2]
A = lambda r: r["lineend"] & (r["occ"] >= 3)
NEG_early = lambda r: r["pos"] < (r["first_rep"] if r["first_rep"] is not None else 0)
xa = torch.cat([r["x"][A(r)] for r in tr_lp])
xb1 = torch.cat([r["x"] for r in tr_ok] + [r["x"][NEG_early(r)] for r in tr_lp])
xb2 = torch.cat([xb1] + [d["x"] for d in train_new])
allx = torch.cat([r["x"] for r in tr_ok + tr_lp]); alle = torch.cat([r["lineend"] for r in tr_ok + tr_lp])
Ldir = allx[alle].mean(0) - allx[~alle].mean(0); Ldir /= Ldir.norm()
l1, l0 = float((allx[alle] @ Ldir).mean()), float((allx[~alle] @ Ldir).mean())
e = D["e_think"] / D["e_think"].norm()
def build(xb):
    C = torch.cov(torch.cat([xa - xa.mean(0), xb - xb.mean(0)]).T); C = C + 0.1 * C.diag().mean() * torch.eye(C.shape[0])
    G = torch.linalg.solve(C, xa.mean(0) - xb.mean(0)); G /= G.norm()
    cdir = xb1.mean(0); cdir /= cdir.norm(); mu_c = float((xb1 @ cdir).mean())
    theta = float(torch.quantile(xb @ G, 0.999))
    return G, cdir, mu_c, theta
def unit(G, cdir, mu_c, theta):
    def f(x):
        c = (x @ cdir) / mu_c
        return (torch.nn.functional.silu(4.0 * (x @ G - theta * c)) * ((x @ Ldir) - l0 * c) / (l1 - l0))[:, None] * 30.0 * e
    return f
@torch.no_grad()
def p_close(h, pos, first_seen, delta):
    out = []; h = (h + delta).to(dev)
    for a in range(0, len(h), 256):
        lg = head(fnorm(h[a:a + 256].to(torch.bfloat16))).float()
        top = lg.topk(64, -1); ids = top.indices.cpu(); val = top.values.cpu()
        val = val - 1.5 * (first_seen[ids] <= pos[a:a + 256, None]).float()
        lt = lg[:, think].cpu() - 1.5 * (first_seen[think] <= pos[a:a + 256]).float()
        v20, _ = val.topk(20, -1); pr = torch.softmax(v20 / 0.6, -1); keep = (pr.cumsum(-1) - pr) < 0.95
        pt = torch.exp(lt / 0.6 - torch.logsumexp(v20 / 0.6, -1)) / (pr * keep).sum(-1)
        inset = lt >= (v20 * keep + (~keep) * 1e9).min(-1).values - 1e-4
        out.append(torch.where(inset, pt.clamp(max=1), torch.zeros_like(pt)))
    return torch.cat(out)
def report(name, f):
    m = lambda v: sum(v) / len(v)
    rec5, rec20, fc, refire, nfires = [], [], [], [], []
    for r in te_lp:
        pa = p_close(r["h"], r["pos"], r["first_seen"], f(r["x"]))[A(r)]
        rec5.append(1 - float(torch.prod(1 - pa[:5]))); rec20.append(1 - float(torch.prod(1 - pa[:20])))
    for r in te_ok:
        p = p_close(r["h"], r["pos"], r["first_seen"], f(r["x"])); w = torch.where(r["lineend"], 1.0, 7.0); k = r["pos"] < 0.7 * r["close"]
        fc.append(1 - float(torch.exp((torch.log1p(-p[k].clamp(max=1 - 1e-6)) * w[k]).sum())))
    for d in test_new:
        p = p_close(d["h"], d["pos"], d["first_seen"], f(d["x"]))
        refire.append(1 - float(torch.exp(torch.log1p(-p.clamp(max=1 - 1e-6)).sum()))); nfires.append(float(p.sum()))
    print(f"{name:32s} | loops closed within 5 / 20 repeated lines: {m(rec5):4.0%} / {m(rec20):4.0%} | correct answers closed early: {m(fc):4.0%} | "
          f"final answers (competition math, never seen) with a new close: {m(refire):4.0%}, expected closes per answer {m(nfires):.1f}")
print(f"\nheld-out: {len(te_lp)} loops, {len(te_ok)} correct answers, {len(test_new)} final answers written by the edited model")
report("no unit", lambda x: torch.zeros(len(x), 1024))
report("unit v1 (original negatives)", unit(*build(xb1)))
report("unit v2 (+ the model's own answers)", unit(*build(xb2)))
torch.save({"v2": build(xb2), "Ldir": Ldir, "l1": l1, "l0": l0, "e": e}, S / "unit_v2.pt")
