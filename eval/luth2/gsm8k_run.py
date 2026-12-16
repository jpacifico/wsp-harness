"""GSM8K (and MGSM-rev2 in English as a check), thinking enabled, with the prompt, sampling and grading of Luth-2's
MGSM-rev2 task, for each model given; also what Luth-2's evaluation does not keep: the length of every answer in
tokens, and whether its reasoning closed.

Run with the Python of Luth-2's evaluation environment (vLLM and their lm-evaluation-harness fork), one process per
model (vLLM does not give the GPU back well within a process), then once without RUN for the summary:
    RUN=NAME python gsm8k_run.py OUT NAME=PATH [NAME=PATH...]
    python gsm8k_run.py OUT NAME=PATH [NAME=PATH...]
What is the same as Luth-2's evaluation of 2026-12-13 (configuration think_*.yaml, task mgsm_rev2_native_cot_en):
    prompt          "Think step by step, then give «Answer: <number>».\n" + the question, as the only user message,
                    Qwen's chat template with enable_thinking
    sampling        temperature 0.6, top-p 0.95, top-k 20, presence penalty 1.5, at most 15,000 new tokens,
                    max_model_len 16384, seed 1234; 3 samples per problem (their 3 runs)
    grading         their code: the text after the last </think> (the whole text if the reasoning never closed), cut
                    at "Question:", the last number in it, normalize_number, exact match ignoring case and punctuation
Two scores per answer:
    lenient         their grading as it is: an answer whose reasoning never closed is graded on the whole reasoning
    strict          the same, but an answer whose reasoning never closed counts as wrong
Output in OUT: NAME__TASK.jsonl.gz (every answer, full text), NAME__TASK.compact.jsonl.gz (the same without the
reasoning), summary.json and summary.txt (rewritten after each model and task)."""
import gzip, json, math, os, statistics, sys, time

OUT = sys.argv[1]
MODELS = dict(a.split("=", 1) for a in sys.argv[2:])
PROMPT = "Think step by step, then give «Answer: <number>».\n{q}"
STOPS = ["Question:", "</s>", "<|im_end|>"]               # the task's stop sequences, applied after </think>
SAMPLES = 3


def tasks():
    from datasets import load_dataset
    mgsm = load_dataset("lightonai/mgsm-rev2", "en", split="test")
    gsm = load_dataset("openai/gsm8k", "main", split="test")
    return {
        "mgsm_rev2_en": [(i, d["question"], str(d["answer_number"])) for i, d in enumerate(mgsm)],
        "gsm8k": [(i, d["question"], d["answer"].split("####")[-1].strip()) for i, d in enumerate(gsm)],
    }


def grader():
    """Their grading, with their own functions (lm_eval of the fork)."""
    from lm_eval.api.metrics import exact_match_hf_evaluate
    from lm_eval.filters.extraction import NormalizeNumberFilter, RegexFilter
    from lm_eval.models.utils import postprocess_generated_text
    rx, norm = RegexFilter(regex_pattern=r"(\-?\d[\d.,]*)", group_select=-1), NormalizeNumberFilter()

    def grade(raw, gold):
        answer = postprocess_generated_text(raw, STOPS, "</think>")
        pred = norm.apply(rx.apply([[answer]], [{}]), [{}])[0][0]
        ok = bool(exact_match_hf_evaluate([pred], [gold], ignore_case=True, ignore_punctuation=True)["exact_match"])
        return answer, pred, ok
    assert grade("<think>\nso 3+4\n</think>\n\nThe total is 7.\nAnswer: 18", "18")[2]
    assert not grade("<think>\nso 3+4\n</think>\n\nAnswer: 17", "18")[2]
    assert grade("we get 1,000 so Answer: 1,000", "1,000")[2]
    return grade


def run_model(name, path, all_tasks, grade):
    from vllm import LLM, SamplingParams
    todo = [t for t in all_tasks if not os.path.isfile(f"{OUT}/{name}__{t}.jsonl.gz")]
    if not todo:
        print(f"=== {name}: already done", flush=True)
        return
    try:
        llm = LLM(model=path, dtype="bfloat16", max_model_len=16384, gpu_memory_utilization=0.85, seed=1234,
                  gdn_prefill_backend="triton")
    except TypeError:                                   # not an argument of this vLLM version
        llm = LLM(model=path, dtype="bfloat16", max_model_len=16384, gpu_memory_utilization=0.85, seed=1234)
    tok = llm.get_tokenizer()
    end_id = tok.convert_tokens_to_ids("</think>")
    params = SamplingParams(n=SAMPLES, temperature=0.6, top_p=0.95, top_k=20, presence_penalty=1.5, max_tokens=15000,
                            seed=1234)
    for t in todo:
        items = all_tasks[t]
        prompts = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(q=q)}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=True) for _, q, _ in items]
        t0 = time.time()
        print(f"=== {name} {t}: {len(items)} problems x {SAMPLES} samples, start {time.strftime('%H:%M:%S')}", flush=True)
        outs = llm.generate(prompts, params)
        rows = []
        for (i, q, gold), o in zip(items, outs):
            for k, c in enumerate(o.outputs):
                ids = list(c.token_ids)
                closed = end_id in ids
                answer, pred, ok = grade(c.text, gold)
                rows.append({"id": i, "sample": k, "gold": gold, "pred": pred, "lenient": ok, "strict": ok and closed,
                             "closed": closed, "finish": c.finish_reason, "tokens": len(ids),
                             "reasoning_tokens": ids.index(end_id) + 1 if closed else len(ids),
                             "answer_chars": len(answer) if closed else None, "answer": answer if closed else None,
                             "text": c.text})
        with gzip.open(f"{OUT}/{name}__{t}.jsonl.gz.part", "wt", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        os.rename(f"{OUT}/{name}__{t}.jsonl.gz.part", f"{OUT}/{name}__{t}.jsonl.gz")
        with gzip.open(f"{OUT}/{name}__{t}.compact.jsonl.gz", "wt", encoding="utf-8") as f:
            f.writelines(json.dumps({k: v for k, v in r.items() if k != "text"}, ensure_ascii=False) + "\n" for r in rows)
        print(f"=== {name} {t}: done in {(time.time() - t0) / 60:.1f} min", flush=True)
        summarize(all_tasks)


def load(name, t):
    with gzip.open(f"{OUT}/{name}__{t}.compact.jsonl.gz", "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def stats(rows):
    n = len(rows)
    runs = [[r for r in rows if r["sample"] == k] for k in range(SAMPLES)]
    by_run = [100 * sum(r["lenient"] for r in x) / len(x) for x in runs if x]
    by_run_s = [100 * sum(r["strict"] for r in x) / len(x) for x in runs if x]
    tokens = [r["tokens"] for r in rows]
    closed_tokens = [r["tokens"] for r in rows if r["closed"]]
    chars = [r["answer_chars"] for r in rows if r["answer_chars"] is not None]
    return {"answers": n,
            "lenient_pct": round(statistics.mean(by_run), 2), "lenient_by_run": [round(x, 2) for x in by_run],
            "strict_pct": round(statistics.mean(by_run_s), 2), "strict_by_run": [round(x, 2) for x in by_run_s],
            "not_closed_pct": round(100 * sum(not r["closed"] for r in rows) / n, 2),
            "cut_at_limit_pct": round(100 * sum(r["finish"] == "length" for r in rows) / n, 2),
            "tokens_mean": round(statistics.mean(tokens)), "tokens_median": round(statistics.median(tokens)),
            "tokens_total": sum(tokens),
            "tokens_median_closed": round(statistics.median(closed_tokens)) if closed_tokens else None,
            "answer_chars_median_closed": round(statistics.median(chars)) if chars else None}


def paired(a, b, key):
    """Mean over problems of (b - a), each problem's score the mean of its samples, with its standard error."""
    def per_item(rows):
        d = {}
        for r in rows:
            d.setdefault(r["id"], []).append(r[key])
        return {i: sum(v) / len(v) for i, v in d.items()}
    pa, pb = per_item(a), per_item(b)
    diffs = [100 * (pb[i] - pa[i]) for i in pa if i in pb]
    return {"diff": round(statistics.mean(diffs), 2), "se": round(statistics.stdev(diffs) / math.sqrt(len(diffs)), 2),
            "problems": len(diffs)}


def summarize(all_tasks):
    summary, lines = {}, []
    for t in all_tasks:
        done = [m for m in MODELS if os.path.isfile(f"{OUT}/{m}__{t}.compact.jsonl.gz")]
        if not done:
            continue
        data = {m: load(m, t) for m in done}
        summary[t] = {m: stats(data[m]) for m in done}
        lines.append(f"{t} ({len(all_tasks[t])} problems, {SAMPLES} samples each)")
        lines.append(f"  {'model':12s} {'lenient':>8s} {'strict':>8s} {'not closed':>11s} {'cut':>6s} {'tokens mean':>12s} "
                     f"{'median':>7s} {'answer chars':>13s}")
        for m in done:
            s = summary[t][m]
            lines.append(f"  {m:12s} {s['lenient_pct']:8.2f} {s['strict_pct']:8.2f} {s['not_closed_pct']:10.2f}% "
                         f"{s['cut_at_limit_pct']:5.2f}% {s['tokens_mean']:12d} {s['tokens_median']:7d} "
                         f"{s['answer_chars_median_closed'] or 0:13d}")
        if "original" in done:
            for m in done:
                if m == "original":
                    continue
                pl, ps = paired(data["original"], data[m], "lenient"), paired(data["original"], data[m], "strict")
                ratio = summary[t][m]["tokens_total"] / summary[t]["original"]["tokens_total"]
                summary[t][f"{m}_vs_original"] = {"lenient": pl, "strict": ps, "tokens_ratio": round(ratio, 3)}
                lines.append(f"  {m} - original: lenient {pl['diff']:+.2f} ± {pl['se']:.2f}, strict {ps['diff']:+.2f} ± "
                             f"{ps['se']:.2f} points; tokens generated x{ratio:.2f}")
        lines.append("")
    with open(f"{OUT}/summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    with open(f"{OUT}/summary.txt", "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    all_tasks = tasks()
    if os.environ.get("RUN"):
        run_model(os.environ["RUN"], MODELS[os.environ["RUN"]], all_tasks, grader())
    else:
        summarize(all_tasks)
        print("=== all done", time.strftime("%H:%M:%S"), flush=True)
