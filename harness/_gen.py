# BF16 generation with vLLM. Called by the worker or the pipeline, never directly by Astra.
# Optional "seed" field per line: several samples of the same prompt with different seeds.
import sys, json
model_dir, inp, out, max_tokens, sampling = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), json.loads(sys.argv[5])
from vllm import LLM, SamplingParams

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
llm = LLM(model=model_dir, dtype="bfloat16", max_model_len=max_tokens + 4096, gpu_memory_utilization=0.85, seed=0)
outs = llm.chat(convs, params, use_tqdm=False)
with open(out, "w", encoding="utf-8") as f:
    for i, (r, o) in enumerate(zip(rows, outs)):
        c = o.outputs[0]
        f.write(json.dumps({"id": r.get("id", i), "response": c.text, "finish_reason": c.finish_reason,
                            "n_tokens": len(c.token_ids)}, ensure_ascii=False) + "\n")
