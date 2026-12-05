"""Step 1: trace. Answers of the p10_astra6 model (GPT-6 Astra's kept edit) on practice problems are replayed through
that model; at line ends (and a sample of other positions) we keep the input and output of the layer-23 MLP and the
final residual state. Nothing here uses Keyvan.ai's weights or MATH-500.
Usage: python tools/analysis/conditional_unit_trace.py WORKDIR   (WORKDIR/qwen_orig: the original model; writes WORKDIR/cond_trace.pt)"""
import gzip, json, re, sys, random, hashlib
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
S = Path(sys.argv[1]); R = Path("runs/Qwen3.5-0.8B-p10-astra6"); dev = "mps"; MAXT = 4096
tok = AutoTokenizer.from_pretrained(str(S / "qwen_orig"))
model = AutoModelForCausalLM.from_pretrained(str(S / "qwen_orig"), dtype=torch.bfloat16).to(dev).eval()
P = {k.replace("model.layers.", "model.language_model.layers.", 1): v for k, v in model.named_parameters()}
with torch.no_grad():                                     # the session's kept edit, from its saved low-rank factors
    for name, v in json.loads((R / "report/edit_factors.json").read_text()).items():
        w = P[name].detach().float().cpu()
        for i in range(len(v["u"])):
            w += v["singular_values"][i] * torch.outer(torch.tensor(v["u"][i]), torch.tensor(v["v"][i]))
        P[name].copy_(w.to(dev).to(torch.bfloat16))
prompts, rows = {}, []
for f in ("validation_a", "validation_b", "validation_c"):
    for l in open(R / f"wsp/prompts/{f}.jsonl"):
        d = json.loads(l); prompts[d["id"]] = d
for f in ("08_validation_a", "09_validation_b"):
    rows += [r for r in map(json.loads, gzip.open(R / f"wsp/runs/{f}.jsonl.gz", "rt")) if r["model"] == "edited"]
T = lambda v: v in (True, "True")
norm = lambda l: re.sub(r"\s+", " ", l.strip())
def rep_tail(t, n=8):
    w = t[-4000:].split(); g = [" ".join(w[i:i + n]) for i in range(len(w) - n + 1)]
    return 1 - len(set(g)) / len(g) if g else 0
cap = {}
L = model.model.layers[23]
L.mlp.register_forward_pre_hook(lambda m, a: cap.__setitem__("x", a[0][0].float().cpu()))
L.mlp.register_forward_hook(lambda m, a, o: cap.__setitem__("m", o[0].float().cpu()))
L.mlp.down_proj.register_forward_pre_hook(lambda m, a: cap.__setitem__("act", a[0][0].float().abs().mean(0).cpu()))
L.register_forward_hook(lambda m, a, o: cap.__setitem__("h", (o[0] if isinstance(o, tuple) else o)[0].float().cpu()))
think = tok.convert_tokens_to_ids("</think>")
def prepare(r):
    p = tok.apply_chat_template([{"role": "user", "content": prompts[r["item"]]["prompt"]}], tokenize=False, add_generation_prompt=True, enable_thinking=True)
    pi = tok(p, add_special_tokens=False)["input_ids"]
    enc = tok(r["response"], add_special_tokens=False, return_offsets_mapping=True)
    ai, off = enc["input_ids"][:MAXT - len(pi)], enc["offset_mapping"][:MAXT - len(pi)]
    text = r["response"]; close = ai.index(think) if think in ai else None
    seen, labels, line_start, first_rep = {}, {}, 0, None     # labels: answer index of a line-end token -> occurrences of the line just ended
    for j, (a, b) in enumerate(off):
        if "\n" in text[a:b]:
            n = norm(text[line_start:b]); line_start = b
            c = 0
            if len(n) >= 12:
                seen[n] = seen.get(n, 0) + 1; c = seen[n]
                if c >= 2 and first_rep is None: first_rep = j
            labels[j] = c
    return pi, ai, labels, close, first_rep
out = []; random.seed(0)
ok = [r for r in rows if T(r["ok"]) and int(r["n_tokens"]) <= MAXT - 300]
loops = [r for r in rows if T(r["cut"]) and rep_tail(r["response"]) >= 0.5]
random.shuffle(ok); random.shuffle(loops)
quiet = torch.zeros(3584); nq = 0
def run(r, kind):
    global quiet, nq
    pi, ai, labels, close, first_rep = prepare(r)
    if kind == "loop":
        A = [j for j, c in labels.items() if c >= 3]
        if len(A) < 8: return None
    with torch.no_grad():
        model.model(input_ids=torch.tensor([pi + ai], device=dev))
    s = len(pi) - 0
    # the state at sequence index s+j predicts answer token j+1; a line-end token at answer index j is sequence index s+j
    end = close if (kind == "ok" and close is not None) else len(ai) - 1
    keep = sorted(set([j for j in labels if j < end] + list(range(0, end, 8))))
    idx = torch.tensor([s + j for j in keep])
    first = torch.full((len(tok),), 10 ** 9, dtype=torch.int32)
    for j in range(len(ai) - 1, -1, -1): first[ai[j]] = j
    quiet += cap["act"]; nq += 1
    return {"id": r["id"], "kind": kind, "pos": keep, "lineend": [j in labels for j in keep], "occ": [labels.get(j, 0) for j in keep],
            "first_rep": first_rep, "close": close, "x": cap["x"][idx].half(), "m": cap["m"][idx].half(), "h": cap["h"][idx].half(),
            "first_seen": first, "n_answer": len(ai)}
for kind, pool, want in (("ok", ok, 60), ("loop", loops, 60)):
    n = 0
    for r in pool:
        d = run(r, kind)
        if d is None: continue
        out.append(d); n += 1
        if n % 10 == 0: print(kind, n, flush=True)
        torch.mps.empty_cache()
        if n >= want: break
torch.save({"rows": out, "unit_mean_abs_act": quiet / nq, "down_norm": P["model.language_model.layers.23.mlp.down_proj.weight"].float().norm(dim=0).cpu(),
            "norm_w": model.model.norm.weight.detach().float().cpu(), "e_think": model.lm_head.weight[think].detach().float().cpu()}, S / "cond_trace.pt")
print("saved", len(out), "pool ok", len(ok), "pool loops", len(loops))
