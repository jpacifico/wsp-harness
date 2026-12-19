# Counterfactual continuations of saved texts. Called by the worker only.
#
# Each line: {"id", "prompt" | "messages" (+ optional "system"), "response", "at_char", "insert" (optional),
#             "seed" (optional), "checks" (optional), "chat_template_kwargs" (optional)}.
# The model reads the prompt (chat template and generation prompt, as for `wsp run`), then the saved response cut at
# character at_char, then the inserted text, and goes on with the evaluation's sampling. The full answer it would
# have given is response[:at_char] + insert + continuation; with "checks", that answer is graded with _checks.py.
#
# Backends: vLLM (default) or transformers (WSP_FORK_BACKEND=hf, or the configuration's backend), e.g. on a laptop.
import sys, json, os


def build(rows, tok, default_kw):
    texts = []
    for r in rows:
        if "messages" in r:
            m = r["messages"]
        else:
            m = [{"role": "user", "content": r["prompt"]}]
            if r.get("system"):
                m.insert(0, {"role": "system", "content": r["system"]})
        kw = {**default_kw, **(r.get("chat_template_kwargs") or {})}
        head = tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, **kw)
        texts.append(head + r["response"][:int(r["at_char"])] + (r.get("insert") or ""))
    return [tok(t, add_special_tokens=False)["input_ids"] for t in texts]


def run_vllm(model_dir, rows, ids, max_tokens, sampling):
    from vllm import LLM, SamplingParams
    extra = json.loads(os.environ.get("WSP_VLLM_ARGS") or "{}")
    longest = max(len(x) for x in ids)
    base = dict(model=model_dir, dtype="bfloat16", max_model_len=longest + max_tokens + 64, gpu_memory_utilization=0.85,
                seed=0)
    try:
        llm = LLM(**{**base, **extra})     # the configuration's options win (e.g. gpu_memory_utilization)
    except (TypeError, ValueError) as e:
        if not extra:
            raise
        print(f"vLLM refused {extra} ({e}); retrying without them", file=sys.stderr, flush=True)
        llm = LLM(**base)
    params = [SamplingParams(max_tokens=max_tokens, seed=int(r.get("seed", 0)), **sampling) for r in rows]
    res = llm.generate([{"prompt_token_ids": x} for x in ids], params, use_tqdm=False)
    return [(o.outputs[0].text, o.outputs[0].finish_reason, len(o.outputs[0].token_ids)) for o in res]


def run_hf(model_dir, tok, rows, ids, max_tokens, sampling):
    import torch
    from transformers import AutoModelForCausalLM, LogitsProcessor, LogitsProcessorList
    device = os.environ.get("WSP_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16).to(device).eval()
    stop = {tok.eos_token_id}
    for t in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>"):
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i != tok.unk_token_id:
            stop.add(i)
    stop.discard(None)
    pen = float(sampling.get("presence_penalty", 0.0))

    class Presence(LogitsProcessor):
        def __init__(self, start):
            self.start, self.seen = start, None
        def __call__(self, input_ids, scores):
            if self.seen is None:
                self.seen = torch.zeros_like(scores, dtype=torch.bool)
            if input_ids.shape[1] > self.start:
                self.seen.scatter_(1, input_ids[:, -1:], True)
            return scores - pen * self.seen.to(scores.dtype)

    temp = float(sampling.get("temperature", 0.0))
    kw = dict(max_new_tokens=max_tokens, eos_token_id=sorted(stop), pad_token_id=tok.pad_token_id or tok.eos_token_id)
    if temp > 0:
        kw.update(do_sample=True, temperature=temp, top_p=float(sampling.get("top_p", 1.0)),
                  top_k=int(sampling.get("top_k", 0)) or None)
    else:
        kw.update(do_sample=False)
    outs = []
    with torch.no_grad():
        for r, x in zip(rows, ids):                    # one at a time: long prefixes, little padding waste
            torch.manual_seed(int(r.get("seed", 0)))
            inp = torch.tensor([x], device=device)
            procs = LogitsProcessorList([Presence(len(x))]) if pen else None
            g = model.generate(input_ids=inp, attention_mask=torch.ones_like(inp), logits_processor=procs, **kw)[0, len(x):]
            g = g.tolist()
            end = next((k for k, t in enumerate(g) if t in stop), None)
            n = end if end is not None else len(g)
            outs.append((tok.decode(g[:n], skip_special_tokens=True), "stop" if end is not None else "length", n))
            if device == "mps":
                torch.mps.empty_cache()
    return outs


def main():
    model_dir, inp, out, max_tokens, sampling = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), json.loads(sys.argv[5])
    from transformers import AutoTokenizer
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from _checks import check_task
    tok = AutoTokenizer.from_pretrained(model_dir)
    rows = [json.loads(l) for l in open(inp, encoding="utf-8") if l.strip()]
    ids = build(rows, tok, json.loads(os.environ.get("WSP_CHAT_KWARGS") or "{}"))
    if os.environ.get("WSP_FORK_BACKEND") == "hf":
        res = run_hf(model_dir, tok, rows, ids, max_tokens, sampling)
    else:
        res = run_vllm(model_dir, rows, ids, max_tokens, sampling)
    with open(out, "w", encoding="utf-8") as f:
        for i, (r, (text, reason, n)) in enumerate(zip(rows, res)):
            full = r["response"][:int(r["at_char"])] + (r.get("insert") or "") + text
            row = {"id": r.get("id", i), "at_char": int(r["at_char"]), "insert": r.get("insert") or "",
                   "continuation": text, "finish_reason": reason, "n_tokens": n, "prefix_tokens": len(ids[i])}
            if r.get("checks"):
                ok, why, strict = check_task(full, r["checks"])
                row.update(ok=ok, strict=strict, why=why)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
