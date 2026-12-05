"""Step 3: generation. Looping answers of the p10_astra6 model on practice problems, never used to build the detector,
are continued from inside the loop (the third line end that repeats a line for at least the third time) in three ways:
  continue : the model as it is;
  close    : the model as it is, with the end of the reasoning block imposed at that point;
  unit     : the model plus one rewritten unit of the layer-23 MLP (threshold detector of repeated line ends -> direction
             of the end-of-reasoning token), nothing imposed. The unit stays active during the whole continuation.
Protocol sampling (temperature 0.6, top-p 0.95, top-k 20, presence penalty 1.5 over the whole answer so far).
Usage: python tools/analysis/conditional_unit_generate.py WORKDIR N_FORKS MAX_NEW_TOKENS OUT.json [arms]   (env WSP_CATEGORY, WSP_BATCH)"""
import gzip, json, os, re, sys, random, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList
S = Path(sys.argv[1]); NFORK = int(sys.argv[2]); MAXNEW = int(sys.argv[3]); OUT = sys.argv[4]
R = Path("runs/Qwen3.5-0.8B-p10-astra6"); dev = "mps"; MAXT = 4096; BATCH = int(os.environ.get("WSP_BATCH", "10"))
sys.path.insert(0, "harness"); from _checks import check_task
tok = AutoTokenizer.from_pretrained(str(S / "qwen_orig")); tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(str(S / "qwen_orig"), dtype=torch.bfloat16).to(dev).eval()
P = {k.replace("model.layers.", "model.language_model.layers.", 1): v for k, v in model.named_parameters()}
with torch.no_grad():
    for name, v in json.loads((R / "report/edit_factors.json").read_text()).items():
        w = P[name].detach().float().cpu()
        for i in range(len(v["u"])):
            w += v["singular_values"][i] * torch.outer(torch.tensor(v["u"][i]), torch.tensor(v["v"][i]))
        P[name].copy_(w.to(dev).to(torch.bfloat16))
think = tok.convert_tokens_to_ids("</think>")
# ---- the unit, from the training half of the trace (same computation as conditional_unit_eval.py)
D = torch.load(S / "cond_trace.pt"); rows = D["rows"]
for r in rows:
    r["x"] = r["x"].float(); r["pos"] = torch.tensor(r["pos"]); r["lineend"] = torch.tensor(r["lineend"]); r["occ"] = torch.tensor(r["occ"])
ok = [r for r in rows if r["kind"] == "ok"]; lp = [r for r in rows if r["kind"] == "loop"]
tr_ok, tr_lp, te_lp = ok[::2], lp[::2], lp[1::2]
A = lambda r: r["lineend"] & (r["occ"] >= 3)
xa = torch.cat([r["x"][A(r)] for r in tr_lp])
xb = torch.cat([r["x"] for r in tr_ok] + [r["x"][r["pos"] < (r["first_rep"] if r["first_rep"] is not None else 0)] for r in tr_lp])
C = torch.cov(torch.cat([xa - xa.mean(0), xb - xb.mean(0)]).T); C = C + 0.1 * C.diag().mean() * torch.eye(C.shape[0])
G = torch.linalg.solve(C, xa.mean(0) - xb.mean(0)); G /= G.norm()
cdir = xb.mean(0); cdir /= cdir.norm(); mu_c = float((xb @ cdir).mean())
allx = torch.cat([r["x"] for r in tr_ok + tr_lp]); alle = torch.cat([r["lineend"] for r in tr_ok + tr_lp])
Ldir = allx[alle].mean(0) - allx[~alle].mean(0); Ldir /= Ldir.norm()
l1, l0 = float((allx[alle] @ Ldir).mean()), float((allx[~alle] @ Ldir).mean())
theta = float(torch.quantile(xb @ G, 0.999)); e = D["e_think"] / D["e_think"].norm()
j = int((D["unit_mean_abs_act"] * D["down_norm"]).argmin())
pre = "model.language_model.layers.23.mlp."
base = {t: P[pre + t + ".weight"].detach().clone() for t in ("gate_proj", "up_proj", "down_proj")}
def set_unit(on):
    with torch.no_grad():
        for t in base: P[pre + t + ".weight"].copy_(base[t])
        if on:
            P[pre + "gate_proj.weight"][j] = (4.0 * (G - theta * cdir / mu_c)).to(dev).to(torch.bfloat16)
            P[pre + "up_proj.weight"][j] = ((Ldir - l0 * cdir / mu_c) / (l1 - l0)).to(dev).to(torch.bfloat16)
            P[pre + "down_proj.weight"][:, j] = (30.0 * e).to(dev).to(torch.bfloat16)
print(f"unit {j} of MLP 23, threshold {theta:.2f}", flush=True)
# ---- forks: held-out looping answers
prompts, runs = {}, []
for f in ("validation_a", "validation_b", "validation_c", "validation_c_multiseed"):
    for l in open(R / f"wsp/prompts/{f}.jsonl"):
        d = json.loads(l); prompts[d["id"]] = d
for f in ("08_validation_a", "09_validation_b", "10_validation_c_multiseed"):
    runs += [r for r in map(json.loads, gzip.open(R / f"wsp/runs/{f}.jsonl.gz", "rt")) if r["model"] == "edited"]
T = lambda v: v in (True, "True"); norm = lambda l: re.sub(r"\s+", " ", l.strip())
def rep_tail(t, n=8):
    w = t[-4000:].split(); g = [" ".join(w[i:i + n]) for i in range(len(w) - n + 1)]
    return 1 - len(set(g)) / len(g) if g else 0
train_ids = {r["id"] for r in tr_lp} | {r["id"] for r in tr_ok}
held = {r["id"] for r in te_lp}
cands = [r for r in runs if T(r["cut"]) and rep_tail(r["response"]) >= 0.5 and r["id"] not in train_ids]
ONLY = os.environ.get("WSP_CATEGORY", "")                            # e.g. "math": competition problems only
cands = [r for r in cands if r["category"].startswith(ONLY)]
random.Random(7).shuffle(cands)                                      # no ordering by id (an earlier run took ids in order)
seen_items = set(); uniq = []
for r in cands:                                                      # one fork per problem
    if r["item"] not in seen_items: seen_items.add(r["item"]); uniq.append(r)
cands = sorted(uniq, key=lambda r: r["id"] not in held)              # the trace's held-out half first, then answers never traced
forks = []
for r in cands:
    item = prompts.get(r["item"]) or prompts.get(r["id"])
    if item is None: continue
    p = tok.apply_chat_template([{"role": "user", "content": item["prompt"]}], tokenize=False, add_generation_prompt=True, enable_thinking=True)
    pi = tok(p, add_special_tokens=False)["input_ids"]
    enc = tok(r["response"], add_special_tokens=False, return_offsets_mapping=True)
    ai, off = enc["input_ids"][:MAXT - len(pi)], enc["offset_mapping"][:MAXT - len(pi)]
    seen, hits, start = {}, [], 0
    for k, (a, b) in enumerate(off):
        if "\n" in r["response"][a:b]:
            n = norm(r["response"][start:b]); start = b
            if len(n) >= 12:
                seen[n] = seen.get(n, 0) + 1
                if seen[n] >= 3: hits.append(k)
    if len(hits) < 3 or think in ai[:hits[2] + 1]: continue
    forks.append({"id": r["id"], "checks": item["checks"], "category": r["category"], "pi": pi, "ai": ai[:hits[2] + 1]})
    if len(forks) >= NFORK: break
forks.sort(key=lambda f: len(f["pi"]) + len(f["ai"]))
print(len(forks), "forks;", sum(f["id"] in held for f in forks), "from the trace's held-out half", flush=True)
class Presence(LogitsProcessor):
    def __init__(self, seen, plen): self.seen, self.plen = seen, plen
    def __call__(self, ids, scores):
        if ids.shape[1] > self.plen: self.seen.scatter_(1, ids[:, -1:], True)
        return scores - 1.5 * self.seen.to(scores.dtype)
stop = [tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")]
forced = tok("</think>\n\n", add_special_tokens=False)["input_ids"]
res = []; t0 = time.time()
ARMS = sys.argv[5].split(",") if len(sys.argv) > 5 else ["unit", "close", "continue"]
for arm in ARMS:
    set_unit(arm == "unit")
    for b in range(0, len(forks), BATCH):
        grp = forks[b:b + BATCH]
        seqs = [f["pi"] + f["ai"] + (forced if arm == "close" else []) for f in grp]
        L = max(map(len, seqs))
        ids = torch.tensor([[tok.pad_token_id] * (L - len(s)) + s for s in seqs], device=dev)
        mask = torch.tensor([[0] * (L - len(s)) + [1] * len(s) for s in seqs], device=dev)
        seen = torch.zeros(len(grp), model.lm_head.weight.shape[0], dtype=torch.bool, device=dev)
        for k, f in enumerate(grp):
            seen[k, torch.tensor(f["ai"] + (forced if arm == "close" else []), device=dev)] = True
        torch.manual_seed(1000 + b)
        with torch.no_grad():
            g = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=MAXNEW, do_sample=True, temperature=0.6, top_p=0.95, top_k=20,
                               eos_token_id=stop, pad_token_id=tok.pad_token_id, logits_processor=LogitsProcessorList([Presence(seen, L)]))
        for f, out in zip(grp, g[:, L:].tolist()):
            end = next((k for k, t in enumerate(out) if t in stop), None); out = out[:end] if end is not None else out
            text = tok.decode(f["ai"] + (forced if arm == "close" else []) + out, skip_special_tokens=False)
            okk, why, _ = check_task(text, f["checks"])
            res.append({"id": f["id"], "arm": arm, "category": f["category"], "ok": bool(okk), "why": why, "cut": end is None, "n_new": len(out),
                        "first_close": out.index(think) if think in out else None, "closes": out.count(think), "new_text": tok.decode(out, skip_special_tokens=False)})
        json.dump(res, open(OUT, "w"))
        print(f"{arm} {min(b + BATCH, len(forks))}/{len(forks)} [{(time.time() - t0) / 60:.1f} min]", flush=True)
        torch.mps.empty_cache()
for arm in ARMS:
    r = [x for x in res if x["arm"] == arm]; n = len(r)
    fc = sorted(x["first_close"] for x in r if x["first_close"] is not None)
    print(f"{arm:9s} correct {sum(x['ok'] for x in r)}/{n} | reasoning closed {sum(x['first_close'] is not None or arm == 'close' for x in r)}/{n} | still writing at the limit {sum(x['cut'] for x in r)}/{n}"
          + (f" | new tokens before the close: median {fc[len(fc) // 2]}" if fc else ""))
