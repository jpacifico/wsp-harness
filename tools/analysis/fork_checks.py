"""Offline check of a candidate tool: "what if the model had chosen differently here?"

From saved answers of the original Qwen3.5-0.8B that ended in a loop, cut the text at a point and let the model go on
under two conditions:
  stop      the thinking is closed at that point ("\\n</think>\\n\\n") and the model writes its final answer;
  continue  nothing is imposed: the model goes on from the same point (control).
Fork points: before the loop (onset - 1024 tokens) and inside it (onset + 256 tokens), each moved to the next line start.
Answers are graded with the harness checks (last \\boxed{}). Same sampling as the protocol (presence penalty included).

Usage: python fork_checks.py N_PROBLEMS MAX_NEW OUT.jsonl [batch] [device] [conditions, e.g. stop or stop,continue]
Env: WSP_ORIG (original model), WSP_RUNS (runs folder with Qwen3.5-0.8B/), WSP_PRACTICE (math_practice.json).
"""
import gzip, json, os, random, sys, time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "harness"))
from _checks import check_task  # noqa: E402

N, MAX_NEW, OUT = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
BATCH = int(sys.argv[4]) if len(sys.argv) > 4 else 16
DEVICE = sys.argv[5] if len(sys.argv) > 5 else "mps"
CONDS = (sys.argv[6] if len(sys.argv) > 6 else "stop,continue").split(",")
ORIG, RUNS = Path(os.environ["WSP_ORIG"]), Path(os.environ["WSP_RUNS"]) / "Qwen3.5-0.8B"
gold = {it["id"]: it["checks"] for it in json.load(open(os.environ["WSP_PRACTICE"]))["items"]}
prompts = {json.loads(l)["id"]: json.loads(l)["prompt"] for l in open(RUNS / "wsp/prompts/diagnosis.jsonl")}
rows = [json.loads(l) for l in gzip.open(RUNS / "wsp/runs/01_diagnosis.jsonl.gz", "rt")]
tok = AutoTokenizer.from_pretrained(str(ORIG))
tok.padding_side = "left"


def rep_frac(ids, s, e, n=8, back=1152):
    seen = {tuple(ids[i:i + n]) for i in range(max(0, s - back), s)}
    g = [tuple(ids[i:i + n]) for i in range(s, e - n + 1)]
    return sum(x in seen for x in g) / max(1, len(g))


def onset(ids, block=128):
    f = [rep_frac(ids, s, s + block) >= 0.8 for s in range(0, len(ids) - block, block)]
    for i in range(len(f) - 1):
        if f[i] and f[i + 1]:
            return i * block


def line_start(ids, p):
    """First position at or after p that follows a newline token."""
    for q in range(p, min(len(ids), p + 400)):
        if "\n" in tok.decode([ids[q - 1]]):
            return q
    return p


random.seed(0)
random.shuffle(rows)
jobs = []
for r in rows:
    if str(r["cut"]) != "True" or r["item"] not in gold:
        continue
    ids = tok(r["response"], add_special_tokens=False)["input_ids"]
    on = onset(ids)
    if on is None or on < 1280 or on + 700 > len(ids):
        continue
    head = tok.apply_chat_template([{"role": "user", "content": prompts[r["item"]]}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=True)
    for where, p in (("before_loop", line_start(ids, on - 1024)), ("in_loop", line_start(ids, on + 256))):
        body = tok.decode(ids[:p])
        for cond in CONDS:
            jobs.append({"item": r["item"], "where": where, "cond": cond, "pos": p, "onset": on,
                         "text": head + body + ("\n</think>\n\n" if cond == "stop" else "")})
    if len({j["item"] for j in jobs}) >= N:
        break
print(f"{len({j['item'] for j in jobs})} problems, {len(jobs)} forks", flush=True)


class PresencePenalty(LogitsProcessor):
    def __init__(self, penalty, prompt_len):
        self.penalty, self.prompt_len, self.seen = penalty, prompt_len, None

    def __call__(self, input_ids, scores):
        if self.seen is None:
            self.seen = torch.zeros_like(scores, dtype=torch.bool)
        if input_ids.shape[1] > self.prompt_len:
            self.seen.scatter_(1, input_ids[:, -1:], True)
        return scores - self.penalty * self.seen.to(scores.dtype)


model = AutoModelForCausalLM.from_pretrained(str(ORIG), dtype=torch.bfloat16).to(DEVICE).eval()
stop_ids = [tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")]
jobs.sort(key=lambda j: len(j["text"]))
t0 = time.time()
with open(OUT, "w") as f, torch.no_grad():
    for b in range(0, len(jobs), BATCH):
        grp = jobs[b:b + BATCH]
        enc = tok([j["text"] for j in grp], return_tensors="pt", padding=True, add_special_tokens=False).to(DEVICE)
        torch.manual_seed(b)
        out = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=True, temperature=0.6, top_p=0.95, top_k=20,
                             eos_token_id=stop_ids, pad_token_id=tok.pad_token_id,
                             logits_processor=LogitsProcessorList([PresencePenalty(1.5, enc["input_ids"].shape[1])]))
        for j, ids in zip(grp, out[:, enc["input_ids"].shape[1]:].tolist()):
            end = next((k for k, t in enumerate(ids) if t in stop_ids), None)
            new = tok.decode(ids[:end if end is not None else len(ids)], skip_special_tokens=True)
            # grade the final answer: the text after the thinking (forced or written by the model in the continuation)
            answer = new if j["cond"] == "stop" else new.split("</think>", 1)[1] if "</think>" in new else ""
            ok, why, _ = check_task(answer, gold[j["item"]])
            f.write(json.dumps({**{k: v for k, v in j.items() if k != "text"}, "ok": ok, "why": why,
                                "closed": j["cond"] == "stop" or "</think>" in new, "n_new": len(ids),
                                "answer_tail": answer[-300:]}) + "\n")
        f.flush()
        print(f"  {min(b + BATCH, len(jobs))}/{len(jobs)} [{(time.time() - t0) / 60:.1f} min]", flush=True)
