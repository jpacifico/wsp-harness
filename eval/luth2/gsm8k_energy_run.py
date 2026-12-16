"""GSM8K, thinking enabled, with the energy drawn by the GPU while the answers are generated, for each model given.
The generation is the one of gsm8k_run.py (2026-12-13): prompt, sampling and grading of Luth-2's MGSM-rev2 task, 3
samples per problem, one call for the whole task. What is added: a reading of the GPU's power during the run.

Run with the Python of Luth-2's evaluation environment (vLLM and their lm-evaluation-harness fork), one process per
model (vLLM does not give the GPU back well within a process), then once without RUN for the summary:
    RUN=NAME python gsm8k_energy_run.py OUT NAME=PATH [NAME=PATH...]
    python gsm8k_energy_run.py OUT NAME=PATH [NAME=PATH...]
Tasks: gsm8k by default; TASKS=gsm8k,mgsm_rev2_en to add MGSM-rev2 in English.
Generation and grading, unchanged:
    prompt          "Think step by step, then give «Answer: <number>».\n" + the question, as the only user message,
                    Qwen's chat template with enable_thinking
    sampling        temperature 0.6, top-p 0.95, top-k 20, presence penalty 1.5, at most 15,000 new tokens,
                    max_model_len 16384, seed 1234; 3 samples per problem
    grading         Luth-2's code: the text after the last </think> (the whole text if the reasoning never closed),
                    cut at "Question:", the last number in it, normalize_number, exact match ignoring case and
                    punctuation; lenient = as it is, strict = an answer whose reasoning never closed counts as wrong
Energy (GPU only: the processor and the rest of the server are not measured):
    power           the board's power in watts, read every 0.5 s (NVML when the pynvml module is there, otherwise one
                    nvidia-smi call per reading), integrated over the time of the generation call
    counter         when NVML gives it, the card's own energy counter read before and after the same call: a second
                    measure of the same quantity, kept as the main figure when it exists
    idle            the mean power over 15 s before the model is loaded and over 15 s after, nothing running
    not counted     loading the model, building the prompts, grading
One generation call per model, so one energy figure per model and no standard error on it.
Output in OUT: NAME__TASK.jsonl.gz (every answer, full text), NAME__TASK.compact.jsonl.gz (the same without the
reasoning), NAME__TASK.energy.json, NAME__power.csv (every power reading of the process), summary.json and
summary.txt (rewritten after each model and task)."""
import gzip, json, math, os, statistics, subprocess, sys, threading, time

OUT = sys.argv[1]
MODELS = dict(a.split("=", 1) for a in sys.argv[2:])
PROMPT = "Think step by step, then give «Answer: <number>».\n{q}"
STOPS = ["Question:", "</s>", "<|im_end|>"]               # the task's stop sequences, applied after </think>
SAMPLES = 3


TASKS = [t for t in os.environ.get("TASKS", "gsm8k").split(",") if t]


def tasks():
    from datasets import load_dataset
    out = {}
    for t in TASKS:
        if t == "mgsm_rev2_en":
            mgsm = load_dataset("lightonai/mgsm-rev2", "en", split="test")
            out[t] = [(i, d["question"], str(d["answer_number"])) for i, d in enumerate(mgsm)]
        elif t == "gsm8k":
            gsm = load_dataset("openai/gsm8k", "main", split="test")
            out[t] = [(i, d["question"], d["answer"].split("####")[-1].strip()) for i, d in enumerate(gsm)]
        else:
            raise SystemExit(f"unknown task {t}")
    return out


class Meter:
    """The GPU's power, read in the background: (time, watts, utilization %, memory MiB) every `period` seconds."""

    def __init__(self, period=0.5):
        self.period, self.samples, self.nvml, self.handle = period, [], None, None
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nvml, self.handle = pynvml, pynvml.nvmlDeviceGetHandleByIndex(0)
            self.read()
        except Exception as e:
            print(f"=== meter: NVML not usable ({type(e).__name__}: {e}); nvidia-smi is called for each reading", flush=True)
            self.nvml = None
        self.source = "nvml" if self.nvml else "nvidia-smi"
        self.read()                                     # fails here, before any generation, if the GPU cannot be read
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def read(self):
        if self.nvml:
            n, h = self.nvml, self.handle
            u, m = n.nvmlDeviceGetUtilizationRates(h), n.nvmlDeviceGetMemoryInfo(h)
            return time.time(), n.nvmlDeviceGetPowerUsage(h) / 1000, float(u.gpu), m.used / 2 ** 20
        out = subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=power.draw,utilization.gpu,memory.used",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
        w, u, m = (float(x) for x in out.strip().splitlines()[0].split(","))
        return time.time(), w, u, m

    def _loop(self):
        while not self._stop.is_set():
            t = time.time()
            try:
                self.samples.append(self.read())
            except Exception:
                pass                                    # a reading missed: the gap shows in max_gap_s
            self._stop.wait(max(0.05, self.period - (time.time() - t)))

    def counter(self):
        """The card's own energy counter, in watt-hours (None when the card or the driver does not give it)."""
        try:
            return self.nvml.nvmlDeviceGetTotalEnergyConsumption(self.handle) / 3.6e6      # millijoules
        except Exception:
            return None

    def between(self, t0, t1):
        """Energy between two times: the readings joined by straight lines, the first and the last one held to the
        ends of the interval."""
        s = [x for x in list(self.samples) if t0 <= x[0] <= t1]
        if len(s) < 2:
            return {"readings": len(s), "seconds": round(t1 - t0, 1)}
        joules = s[0][1] * (s[0][0] - t0) + s[-1][1] * (t1 - s[-1][0])
        joules += sum((b[0] - a[0]) * (a[1] + b[1]) / 2 for a, b in zip(s, s[1:]))
        gaps = [b[0] - a[0] for a, b in zip(s, s[1:])] + [s[0][0] - t0, t1 - s[-1][0]]
        return {"readings": len(s), "seconds": round(t1 - t0, 1), "energy_wh": round(joules / 3600, 3),
                "power_mean_w": round(joules / (t1 - t0), 1), "power_max_w": round(max(x[1] for x in s), 1),
                "utilization_mean_pct": round(statistics.mean(x[2] for x in s), 1),
                "memory_max_mib": round(max(x[3] for x in s)), "max_gap_s": round(max(gaps), 2)}

    def idle(self, seconds=15):
        t0 = time.time()
        time.sleep(seconds)
        return self.between(t0, time.time()).get("power_mean_w")

    def save(self, path):
        with open(path, "w") as f:
            f.write("time,watts,utilization_pct,memory_mib\n")
            f.writelines(f"{t:.2f},{w:.1f},{u:.0f},{m:.0f}\n" for t, w, u, m in list(self.samples))


def gpu_name():
    try:
        return subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=name,memory.total,driver_version",
                               "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return None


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
    meter = Meter()
    idle_empty = meter.idle()                           # before the model is loaded
    try:
        llm = LLM(model=path, dtype="bfloat16", max_model_len=16384, gpu_memory_utilization=0.85, seed=1234,
                  gdn_prefill_backend="triton")
    except TypeError:                                   # not an argument of this vLLM version
        llm = LLM(model=path, dtype="bfloat16", max_model_len=16384, gpu_memory_utilization=0.85, seed=1234)
    idle_loaded = meter.idle()                          # model loaded, nothing generated
    print(f"=== {name}: meter {meter.source}, idle {idle_empty} W before loading, {idle_loaded} W loaded", flush=True)
    tok = llm.get_tokenizer()
    end_id = tok.convert_tokens_to_ids("</think>")
    params = SamplingParams(n=SAMPLES, temperature=0.6, top_p=0.95, top_k=20, presence_penalty=1.5, max_tokens=15000,
                            seed=1234)
    for t in todo:
        items = all_tasks[t]
        prompts = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(q=q)}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=True) for _, q, _ in items]
        print(f"=== {name} {t}: {len(items)} problems x {SAMPLES} samples, start {time.strftime('%H:%M:%S')}", flush=True)
        t0, c0 = time.time(), meter.counter()
        outs = llm.generate(prompts, params)
        t1, c1 = time.time(), meter.counter()
        energy = {"gpu": gpu_name(), "source": meter.source, "period_s": meter.period, "start": round(t0, 2),
                  "end": round(t1, 2), **meter.between(t0, t1),
                  "energy_wh_counter": round(c1 - c0, 3) if c0 is not None and c1 is not None else None,
                  "idle_empty_w": idle_empty, "idle_loaded_w": idle_loaded}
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
        with open(f"{OUT}/{name}__{t}.energy.json", "w") as f:
            json.dump(energy, f, indent=1)
        meter.save(f"{OUT}/{name}__power.csv")
        print(f"=== {name} {t}: done in {(t1 - t0) / 60:.1f} min, GPU energy {energy.get('energy_wh')} Wh from the "
              f"power readings, {energy['energy_wh_counter']} Wh from the card's counter", flush=True)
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


def energy_stats(name, t, rows):
    """The energy of one run and what it gives per answer; None when the run has no energy file."""
    try:
        e = json.load(open(f"{OUT}/{name}__{t}.energy.json"))
    except OSError:
        return None
    wh = e["energy_wh_counter"] if e.get("energy_wh_counter") is not None else e.get("energy_wh")
    if wh is None:
        return None
    n, right, right_s = len(rows), sum(r["lenient"] for r in rows), sum(r["strict"] for r in rows)
    above = wh - e["idle_loaded_w"] * e["seconds"] / 3600 if e.get("idle_loaded_w") is not None else None
    return {"gpu": e.get("gpu"), "seconds": e["seconds"], "minutes": round(e["seconds"] / 60, 1), "gpu_wh": round(wh, 2),
            "gpu_wh_from": "counter" if e.get("energy_wh_counter") is not None else "power readings",
            "gpu_wh_power_readings": e.get("energy_wh"), "gpu_wh_counter": e.get("energy_wh_counter"),
            "gpu_wh_above_idle": round(above, 2) if above is not None else None,
            "power_mean_w": e.get("power_mean_w"), "power_max_w": e.get("power_max_w"),
            "utilization_mean_pct": e.get("utilization_mean_pct"), "idle_loaded_w": e.get("idle_loaded_w"),
            "max_gap_s": e.get("max_gap_s"),
            "wh_per_1000_answers": round(1000 * wh / n, 2),
            "wh_per_1000_right_lenient": round(1000 * wh / right, 2) if right else None,
            "wh_per_1000_right_strict": round(1000 * wh / right_s, 2) if right_s else None,
            "joules_per_token": round(3600 * wh / sum(r["tokens"] for r in rows), 4)}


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
        en = {m: energy_stats(m, t, data[m]) for m in done}
        for m in done:
            summary[t][m]["energy"] = en[m]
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
        if any(en.values()):
            lines.append("  GPU energy of the generation call (Wh per 1,000 answers; right = strict grading)")
            lines.append(f"  {'model':12s} {'minutes':>8s} {'GPU Wh':>8s} {'by power':>9s} {'counter':>8s} {'mean W':>7s} "
                         f"{'idle W':>7s} {'per 1000':>9s} {'per 1000 right':>15s} {'J/token':>8s}")
            f2 = lambda x, w: f"{x:{w}.2f}" if x is not None else " " * (w - 1) + "-"
            for m in done:
                e = en[m]
                if e:
                    lines.append(f"  {m:12s} {e['minutes']:8.1f} {e['gpu_wh']:8.2f} {f2(e['gpu_wh_power_readings'], 9)} "
                                 f"{f2(e['gpu_wh_counter'], 8)} {f2(e['power_mean_w'], 7)} {f2(e['idle_loaded_w'], 7)} "
                                 f"{e['wh_per_1000_answers']:9.2f} {f2(e['wh_per_1000_right_strict'], 15)} "
                                 f"{e['joules_per_token']:8.4f}")
            if en.get("original"):
                for m in done:
                    if m != "original" and en[m]:
                        o, e = en["original"], en[m]
                        if not (e["wh_per_1000_right_strict"] and o["wh_per_1000_right_strict"]):
                            continue
                        r = {"gpu_wh_ratio": round(e["gpu_wh"] / o["gpu_wh"], 3),
                             "wh_per_right_strict_ratio": round(e["wh_per_1000_right_strict"] / o["wh_per_1000_right_strict"], 3),
                             "minutes_ratio": round(e["seconds"] / o["seconds"], 3)}
                        if e["gpu_wh_above_idle"] is not None and o["gpu_wh_above_idle"]:
                            r["gpu_wh_above_idle_ratio"] = round(e["gpu_wh_above_idle"] / o["gpu_wh_above_idle"], 3)
                        summary[t].setdefault(f"{m}_vs_original", {})["energy"] = r
                        lines.append(f"  {m} / original: GPU energy x{r['gpu_wh_ratio']:.2f}, per right answer "
                                     f"x{r['wh_per_right_strict_ratio']:.2f}, time x{r['minutes_ratio']:.2f}")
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
