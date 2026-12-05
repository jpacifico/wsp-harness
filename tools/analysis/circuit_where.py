"""Where does Keyvan.ai's layer-23 circuit act on ordinary text? Original weights + the 10-pass edit (A) against the same
plus the 4-unit circuit (B): per-position KL(A || B), the circuit units' activations, and the token B favours most.
Usage: python tools/analysis/circuit_where.py WORKDIR   (WORKDIR/qwen_orig: the original model; WORKDIR/keyvan: keyvan_oproj.npz and circuit_units.npz, tensors of the published model)"""
import gzip, json, os, re, sys, collections
from pathlib import Path
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
S = Path(sys.argv[1]); RUNS = Path("runs"); dev = "mps"
tok = AutoTokenizer.from_pretrained(str(S / "qwen_orig"))
model = AutoModelForCausalLM.from_pretrained(str(S / "qwen_orig"), dtype=torch.bfloat16).to(dev).eval()
P = {k.replace("model.layers.", "model.language_model.layers.", 1): v for k, v in model.named_parameters()}
k10 = {n: torch.tensor(w) for n, w in np.load(S / "keyvan/keyvan_oproj.npz").items()}
u = np.load(S / "keyvan/circuit_units.npz"); idx = [int(i) for i in u["units"]]
pre = "model.language_model.layers.23.mlp."
with torch.no_grad():
    for n, w in k10.items(): P[n].copy_(w.to(dev).to(P[n].dtype))
orig = {t: P[pre + t + ".weight"].detach().clone() for t in ("gate_proj", "up_proj", "down_proj")}
def set_circuit(on):
    with torch.no_grad():
        for t in orig: P[pre + t + ".weight"].copy_(orig[t])
        if on:
            P[pre + "gate_proj.weight"][idx] = torch.tensor(u["gate"]).to(dev).to(torch.bfloat16)
            P[pre + "up_proj.weight"][idx] = torch.tensor(u["up"]).to(dev).to(torch.bfloat16)
            P[pre + "down_proj.weight"][:, idx] = torch.tensor(u["down"]).to(dev).to(torch.bfloat16)
acts = {}
model.model.layers[23].mlp.down_proj.register_forward_pre_hook(lambda m, a: acts.__setitem__("a", a[0][0, :, idx].float()))
think = tok.convert_tokens_to_ids("</think>")
d0 = RUNS / "Qwen3.5-0.8B-format/eval_results/probe/default"
prompts = {x["id"]: x for x in map(json.loads, open(d0 / "prompts.jsonl"))}
answers = {x["id"]: x for x in map(json.loads, gzip.open(d0 / "original.jsonl.gz", "rt"))}
kinds = ("rule_code", "rule_general_qa", "rule_creative_writing", "rule_summarization", "rule_closed_qa", "rule_information_extraction")
stats = collections.defaultdict(lambda: collections.Counter()); top = []
for kd in kinds:
    for i in sorted(x for x in prompts if x.startswith(kd + "_"))[:20]:
        p = tok.apply_chat_template([{"role": "user", "content": prompts[i]["prompt"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        pi = tok(p, add_special_tokens=False)["input_ids"]; ai = tok(answers[i]["response"], add_special_tokens=False)["input_ids"][:768]
        x = torch.tensor([pi + ai], device=dev); s = len(pi)
        out = {}
        for on in (False, True):
            set_circuit(on)
            with torch.no_grad():
                h = model.model(input_ids=x).last_hidden_state[0, s - 1:-1]
                out[on] = torch.log_softmax(model.lm_head(h).float(), -1).cpu()
            if on: a = acts["a"][s - 1:-1].cpu()
        lo, le = out[False], out[True]
        kl = (lo.exp() * (lo - le)).sum(-1).clamp_min(0)
        dthink = (le[:, think] - lo[:, think])
        c = stats[kd]; c["pos"] += len(ai); c["kl"] += float(kl.sum()); c["kl>0.1"] += int((kl > 0.1).sum()); c["kl>1"] += int((kl > 1).sum())
        c["unit_on"] += int((a[:, 1:3].abs().max(-1).values > 0.1).sum())
        c["p_think>1%"] += int((le[:, think].exp() > 0.01).sum()); c["answers"] += 1
        for j in torch.topk(kl, min(3, len(kl))).indices.tolist():
            gain = (le[j] - lo[j]); best = int(torch.argmax(le[j].exp() - lo[j].exp()))
            ctx = tok.decode(ai[max(0, j - 25):j + 1])
            top.append((float(kl[j]), kd, i, repr(ctx[-110:]), tok.convert_ids_to_tokens(best), float(lo[j, best].exp()), float(le[j, best].exp()), [round(float(v), 2) for v in a[j]]))
        del out, lo, le
        torch.mps.empty_cache()
print("kind | answers | positions | mean KL | KL>0.1 | KL>1 | units 1950/2664 active (|act|>0.1) | P(</think>) > 1% with circuit")
for kd, c in stats.items():
    print(f"{kd:28s} {c['answers']:3d} {c['pos']:6d}  {c['kl']/c['pos']:.4f}  {c['kl>0.1']/c['pos']:.2%}  {c['kl>1']/c['pos']:.2%}  {c['unit_on']/c['pos']:.2%}  {c['p_think>1%']/c['pos']:.2%}")
print("\nlargest per-position effects (KL, kind, id, context ending at the predicting position, token most favoured, p before -> after, unit activations 762/1950/2664/3203):")
for t in sorted(top, reverse=True)[:16]:
    print(f"  {t[0]:.2f} {t[1]} {t[2]} | {t[3]} | {t[4]!r} {t[5]:.3f}->{t[6]:.3f} | {t[7]}")
