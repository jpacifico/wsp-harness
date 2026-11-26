# Teacher-forced scoring of candidate continuations. Called by the worker only.
# Input: one JSON line per item {"id", "prompt" | "messages", "system" (optional), "continuations": [str, ...]}.
# The prompt is rendered with the chat template and the generation prompt, exactly as for `wsp run`; each
# continuation is scored as the beginning of the assistant's answer.
# Output (JSON): per item, the top next tokens at the start of the answer, and per continuation its tokens, the
# log-probability of each token and the total. With lens layers: the same top tokens and first-token
# log-probabilities read from the residual stream after each of those layers (final norm + output layer).
import sys, json, os, torch
model_dir, inp, out, top_k, lens_s, max_len = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5], int(sys.argv[6])
from transformers import AutoModelForCausalLM, AutoTokenizer

device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map=device).eval()
decoder = model.get_decoder()
n_layers = len(decoder.layers)
lens = [int(x) for x in lens_s.split(",") if x.strip()]
for L in lens:
    assert 0 <= L < n_layers, f"Layer {L} out of range (0..{n_layers - 1})"
norm, head = decoder.norm, model.get_output_embeddings()


def prompt_text(r):
    if "messages" in r:
        m = r["messages"]
    else:
        m = [{"role": "user", "content": r["prompt"]}]
        if r.get("system"):
            m.insert(0, {"role": "system", "content": r["system"]})
    kw = {**json.loads(os.environ.get("WSP_CHAT_KWARGS") or "{}"), **(r.get("chat_template_kwargs") or {})}
    return tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, **kw)


def top(logp):
    v, i = logp.topk(top_k)
    return [[tok.decode([int(t)]), round(float(x), 4)] for x, t in zip(v, i)]


rows = [json.loads(l) for l in open(inp, encoding="utf-8") if l.strip()]
results = []
with torch.no_grad():
    for i, r in enumerate(rows):
        p_ids = tok(prompt_text(r), add_special_tokens=False)["input_ids"]
        item = {"id": r.get("id", i), "prompt_tokens": len(p_ids), "continuations": []}
        # Prompt alone: next-token distribution at the start of the answer (and through the lens)
        x = torch.tensor([p_ids[-max_len:]], device=device)
        o = model(input_ids=x, output_hidden_states=bool(lens))
        first = torch.log_softmax(o.logits[0, -1].float(), -1)
        item["top_next"] = top(first)
        lens_logp = {}
        for L in lens:
            h = o.hidden_states[L + 1][0, -1]
            # the last element of hidden_states already has the final norm in transformers
            h = h if L == n_layers - 1 else norm(h)
            lens_logp[L] = torch.log_softmax(head(h).float(), -1)
        if lens:
            item["lens_top_next"] = {str(L): top(lp) for L, lp in lens_logp.items()}
        for c in r["continuations"]:
            c_ids = tok(c, add_special_tokens=False)["input_ids"]
            if not c_ids:
                item["continuations"].append({"text": c, "error": "empty after tokenization"})
                continue
            ids = (p_ids + c_ids)[-max_len:]
            n_c = min(len(c_ids), len(ids) - 1)
            o2 = model(input_ids=torch.tensor([ids], device=device))
            logp = torch.log_softmax(o2.logits[0, -n_c - 1:-1].float(), -1)
            tgt = torch.tensor(ids[-n_c:], device=device)
            per = logp.gather(1, tgt[:, None])[:, 0]
            ranks = (logp > per[:, None]).sum(1) + 1
            entry = {"text": c, "tokens": [tok.decode([t]) for t in ids[-n_c:]],
                     "token_logprobs": [round(float(v), 4) for v in per],
                     "token_ranks": [int(v) for v in ranks],
                     "total_logprob": round(float(per.sum()), 4)}
            if lens:
                entry["lens_first_token_logprob"] = {str(L): round(float(lp[c_ids[0]]), 4) for L, lp in lens_logp.items()}
            item["continuations"].append(entry)
        results.append(item)
with open(out, "w", encoding="utf-8") as f:
    json.dump({"items": results, "lens_layers": lens, "n_layers": n_layers}, f, ensure_ascii=False, indent=1)
