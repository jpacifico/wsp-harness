# Generation with transformers, for architectures vLLM does not run (e.g. BitNet).
# Same interface and output as _gen.py. Called by the worker or the pipeline, never directly by Astra.
# Optional "seed" field per line: rows are generated in batches that share a seed.
import sys, json, os, torch
model_dir, inp, out, max_tokens, sampling = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), json.loads(sys.argv[5])
batch_size = int(os.environ.get("WSP_GEN_BATCH", "48"))
from transformers import AutoModelForCausalLM, AutoTokenizer

device = os.environ.get("WSP_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
tok = AutoTokenizer.from_pretrained(model_dir)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map=device).eval()
default_kw = json.loads(os.environ.get("WSP_CHAT_KWARGS") or "{}")

# End of a turn: the model's end tokens, plus the usual end-of-turn tokens of chat templates (e.g. <|eot_id|>)
stop = {tok.eos_token_id}
for ids in (model.config.eos_token_id, getattr(model.generation_config, "eos_token_id", None)):
    stop |= set(ids) if isinstance(ids, (list, tuple)) else {ids}
for t in ("<|eot_id|>", "<|end_of_text|>", "<|im_end|>", "<|endoftext|>"):
    i = tok.convert_tokens_to_ids(t)
    if isinstance(i, int) and i != tok.unk_token_id:
        stop.add(i)
stop.discard(None)
stop = sorted(stop)

rows = [json.loads(l) for l in open(inp, encoding="utf-8") if l.strip()]
texts = []
for r in rows:
    if "messages" in r:
        m = r["messages"]
    else:
        m = [{"role": "user", "content": r["prompt"]}]
        if r.get("system"):
            m.insert(0, {"role": "system", "content": r["system"]})
    kw = {**default_kw, **(r.get("chat_template_kwargs") or {})}
    texts.append(tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, **kw))

temperature = float(sampling.get("temperature", 0.0))
gen_kwargs = {"max_new_tokens": max_tokens, "eos_token_id": stop, "pad_token_id": tok.pad_token_id, "use_cache": True}
if temperature > 0:
    gen_kwargs.update(do_sample=True, temperature=temperature, top_p=float(sampling.get("top_p", 1.0)),
                      top_k=int(sampling.get("top_k", 0)) or None, min_p=float(sampling.get("min_p", 0.0)) or None)
else:
    gen_kwargs.update(do_sample=False)

results = [None] * len(rows)
order = sorted(range(len(rows)), key=lambda i: (int(rows[i].get("seed", 0)), len(texts[i])))
groups = []
for i in order:
    if groups and len(groups[-1]) < batch_size and int(rows[groups[-1][0]].get("seed", 0)) == int(rows[i].get("seed", 0)):
        groups[-1].append(i)
    else:
        groups.append([i])
with torch.no_grad():
    for g in groups:
        torch.manual_seed(int(rows[g[0]].get("seed", 0)))
        enc = tok([texts[i] for i in g], return_tensors="pt", padding=True).to(device)
        gen = model.generate(**enc, **gen_kwargs)[:, enc["input_ids"].shape[1]:]
        for j, i in enumerate(g):
            ids = gen[j].tolist()
            end = next((k for k, t in enumerate(ids) if t in stop), None)
            n = end if end is not None else len(ids)
            results[i] = {"id": rows[i].get("id", i), "response": tok.decode(ids[:n], skip_special_tokens=True).strip(),
                          "finish_reason": "stop" if end is not None else "length", "n_tokens": n}
with open(out, "w", encoding="utf-8") as f:
    for r in results:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
