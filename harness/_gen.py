# BF16 generation with vLLM. Called by the worker or the pipeline, never directly by Astra.
# Optional "seed" field per line: several samples of the same prompt with different seeds.
# Chat template options (e.g. {"enable_thinking": true}): WSP_CHAT_KWARGS (JSON) for every line, or a
# "chat_template_kwargs" field per line. Extra engine options: WSP_VLLM_ARGS (JSON), e.g. {"language_model_only": true}.
import sys, json, os


# vLLM starts its engine in a child process with "spawn", which re-imports this file: everything runs under main().
def main():
    from vllm import LLM, SamplingParams
    model_dir, inp, out, max_tokens, sampling = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), json.loads(sys.argv[5])
    default_kw = json.loads(os.environ.get("WSP_CHAT_KWARGS") or "{}")
    extra = json.loads(os.environ.get("WSP_VLLM_ARGS") or "{}")

    rows = [json.loads(l) for l in open(inp, encoding="utf-8") if l.strip()]
    convs = []
    for r in rows:
        if "messages" in r:
            m = r["messages"]
        else:
            m = [{"role": "user", "content": r["prompt"]}]
            if r.get("system"):
                m.insert(0, {"role": "system", "content": r["system"]})
        convs.append(m)

    params = [SamplingParams(max_tokens=max_tokens, seed=int(r.get("seed", 0)), **sampling) for r in rows]
    base = dict(model=model_dir, dtype="bfloat16", max_model_len=max_tokens + 4096, gpu_memory_utilization=0.85, seed=0)
    try:
        llm = LLM(**{**base, **extra})     # the configuration's options win (e.g. gpu_memory_utilization)
    except (TypeError, ValueError) as e:              # an option this vLLM version does not know
        if not extra:
            raise
        print(f"vLLM refused {extra} ({e}); retrying without them", file=sys.stderr, flush=True)
        llm = LLM(**base)
    # One chat call per set of chat template options
    groups = {}
    for i, r in enumerate(rows):
        kw = {**default_kw, **(r.get("chat_template_kwargs") or {})}
        groups.setdefault(json.dumps(kw, sort_keys=True), []).append(i)
    outs = [None] * len(rows)
    for key, idx in groups.items():
        res = llm.chat([convs[i] for i in idx], [params[i] for i in idx], use_tqdm=False,
                       chat_template_kwargs=json.loads(key) or None)
        for i, o in zip(idx, res):
            outs[i] = o
    with open(out, "w", encoding="utf-8") as f:
        for i, (r, o) in enumerate(zip(rows, outs)):
            c = o.outputs[0]
            f.write(json.dumps({"id": r.get("id", i), "response": c.text, "finish_reason": c.finish_reason,
                                "n_tokens": len(c.token_ids)}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
