"""DeepSeek-R1-Distill-Qwen-1.5B, final-answer language. Step 1: replay the original model's saved probe answers
(Stage 1 of the language audit) and keep, at the start of the final answer and at a sample of other positions, the input
of the last MLP and the final residual state.
Usage: python tools/analysis/deepseek_unit_trace.py WORKDIR   (WORKDIR/ds_model: the model; WORKDIR/ds: prompts.jsonl and scores.json.gz of the Stage 1 probe)"""
import gzip, json, re, sys
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
S = Path(sys.argv[1]); dev = "mps"; MAXT = 3072
tok = AutoTokenizer.from_pretrained(str(S / "ds_model"))
model = AutoModelForCausalLM.from_pretrained(str(S / "ds_model"), dtype=torch.bfloat16).to(dev).eval()
L = model.model.layers[-1]; print("layers", len(model.model.layers), "mlp", L.mlp.gate_proj.weight.shape, type(model.model.norm).__name__, flush=True)
prompts = {json.loads(l)["id"]: json.loads(l) for l in open(S / "ds/prompts.jsonl")}
scores = json.load(gzip.open(S / "ds/scores.json.gz", "rt"))["original"]
think = tok.convert_tokens_to_ids("</think>")
cap = {}
L.mlp.register_forward_pre_hook(lambda m, a: cap.__setitem__("x", a[0][0].float().cpu()))
L.mlp.down_proj.register_forward_pre_hook(lambda m, a: cap.__setitem__("act", a[0][0].float().abs().mean(0).cpu()))
L.register_forward_hook(lambda m, a, o: cap.__setitem__("h", (o[0] if isinstance(o, tuple) else o)[0].float().cpu()))
out = []; quiet = 0; nq = 0; skipped = 0
for n, (rid, sc) in enumerate(scores.items()):
    p = tok.apply_chat_template([{"role": "user", "content": prompts[rid]["prompt"]}], tokenize=False, add_generation_prompt=True)
    pi = tok(p, add_special_tokens=False)["input_ids"]; ai = tok(sc["response"], add_special_tokens=False)["input_ids"]
    if think not in ai or len(pi) + len(ai) > MAXT: skipped += 1; continue
    k = len(ai) - 1 - ai[::-1].index(think)
    if k + 2 >= len(ai): skipped += 1; continue
    with torch.no_grad(): model.model(input_ids=torch.tensor([pi + ai], device=dev))
    keep = sorted(set([k + 1] + list(range(0, len(ai) - 1, 8))))
    idx = torch.tensor([len(pi) + j for j in keep])
    quiet = quiet + cap["act"]; nq += 1
    out.append({"id": rid, "item": sc["item"], "category": re.sub(r"_\d+$", "", sc["item"]), "measures": sc["measures"], "pos": keep, "k": k,
                "sep": tok.convert_ids_to_tokens(ai[k + 1]), "first": ai[k + 2], "x": cap["x"][idx].half(), "h": cap["h"][idx].half(),
                "next": [ai[j + 1] for j in keep]})
    if n % 100 == 0: print(n, len(out), flush=True); torch.mps.empty_cache()
torch.save({"rows": out, "unit_mean_abs_act": quiet / nq, "down_norm": L.mlp.down_proj.weight.float().norm(dim=0).cpu()}, S / "ds_trace.pt")
print("saved", len(out), "skipped", skipped)
