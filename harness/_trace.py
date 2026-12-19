# Records activations. Called by the worker only.
# Input: one JSON line per text, {"id", "text"}, {"id", "messages"} or {"id", "prompt" | "messages", "response"}.
#   summary: mean over tokens + last token, for mlp_out, attn_out and resid
#   tokens : token-by-token activations (float16) for the requested keys, with the list of tokens
#   attn   : attention patterns [heads, query, key] (float16), with the list of tokens
# Optional last argument "float32": keep the tokens and attn outputs in float32 (no float16 overflow).
import sys, json, os, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
model_dir, inp, out, layers_s, mode, keys_s, max_len = sys.argv[1:8]
layers = [int(x) for x in layers_s.split(",")]
keys = [k for k in keys_s.split(",") if k]
max_len = int(max_len)
out_dtype = torch.float32 if len(sys.argv) > 8 and sys.argv[8] == "float32" else torch.float16

device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(model_dir)
extra = {"attn_implementation": "eager"} if mode == "attn" else {}   # only "eager" attention returns the attention weights
model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map=device, **extra).eval()
blocks = model.get_decoder().layers            # also for hybrid models (e.g. Qwen3.5: linear_attn / self_attn layers)
n_layers = len(blocks)
for L in layers:
    assert 0 <= L < n_layers, f"Layer {L} out of range (0..{n_layers - 1})"
if mode == "attn":
    # In hybrid models (Qwen3.5: full attention every 4th layer, linear attention elsewhere) the model returns one
    # attention map per full-attention layer of the MODEL, in layer order, not one per requested layer.
    all_full = [L for L in range(n_layers) if hasattr(blocks[L], "self_attn")]
    assert all(L in all_full for L in layers), f"Attention patterns exist only for full-attention layers: {all_full}"

cap = {}
def hook(key):
    def f(module, inputs, output):
        cap[key] = (output[0] if isinstance(output, tuple) else output).detach()
    return f
if mode in ("summary", "tokens"):
    wanted = ["mlp_out", "attn_out", "resid"] if mode == "summary" else keys
    for L in layers:
        block = blocks[L]
        attn_mod = getattr(block, "self_attn", None) or getattr(block, "linear_attn")
        modules = {"mlp_out": block.mlp, "attn_out": attn_mod, "resid": block}
        for k in wanted:
            modules[k].register_forward_hook(hook(f"{k}.{L}"))

rows = [json.loads(l) for l in open(inp, encoding="utf-8") if l.strip()]
ids, tokens, acts, attn = [], [], {}, {}
with torch.no_grad():
    for i, r in enumerate(rows):
        kw = {**json.loads(os.environ.get("WSP_CHAT_KWARGS") or "{}"), **(r.get("chat_template_kwargs") or {})}
        if "response" in r and ("prompt" in r or "messages" in r):
            # a prompt and a saved answer, as the other analysis tools take them (e.g. a line written by `wsp pick`):
            # the prompt with the chat template and the generation prompt, then the answer as it was generated
            m = r["messages"] if "messages" in r else ([{"role": "system", "content": r["system"]}] if r.get("system") else []) \
                + [{"role": "user", "content": r["prompt"]}]
            text = tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, **kw) + r["response"]
        else:
            text = tok.apply_chat_template(r["messages"], tokenize=False, **kw) if "messages" in r else r["text"]
        enc = tok(text, return_tensors="pt", truncation=True, max_length=max_len).to(device)
        cap.clear()
        o = model(**enc, output_attentions=(mode == "attn"))
        ids.append(r.get("id", i))
        if mode != "summary":
            tokens.append([tok.decode([t]) for t in enc["input_ids"][0].tolist()])
        if mode == "summary":
            for k, v in cap.items():
                v = v[0].float()                       # [tokens, hidden]
                acts.setdefault(k, {"mean": [], "last": []})
                acts[k]["mean"].append(v.mean(0).cpu())
                acts[k]["last"].append(v[-1].cpu())
        elif mode == "tokens":
            for k, v in cap.items():
                acts.setdefault(k, []).append(v[0].to(out_dtype).cpu())
        else:
            assert len(o.attentions) in (n_layers, len(all_full)), \
                f"{len(o.attentions)} attention maps for {n_layers} layers ({len(all_full)} with full attention)"
            for L in layers:
                # Fixed 2026-12-03: the map was taken by the layer's position in the REQUESTED list
                # (sorted(layers).index(L)), so --layers 7,11,15,19 returned layers 3,7,11,15 under the labels 7,11,15,19.
                a = o.attentions[L] if len(o.attentions) == n_layers else o.attentions[all_full.index(L)]
                attn.setdefault(f"attn.{L}", []).append(a[0].to(out_dtype).cpu())

res = {"ids": ids, "layers": layers, "mode": mode}
if mode == "summary":
    res["activations"] = {k: {"mean": torch.stack(v["mean"]), "last": torch.stack(v["last"])} for k, v in acts.items()}
elif mode == "tokens":
    res.update(tokens=tokens, activations=acts)
else:
    res.update(tokens=tokens, attention=attn)
torch.save(res, out)
