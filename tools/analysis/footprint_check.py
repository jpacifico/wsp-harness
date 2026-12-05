#!/usr/bin/env python3
"""Offline check of an "off-target footprint": would a measure taken without generation have flagged the edits whose
side effect we know?

Question. Every math session edited the model to repair its thinking mode. With thinking disabled the edit has
nothing to repair, so any change there is a side effect; the held-out evaluation measured its cost (MATH-500 with
thinking disabled: from -0.4 to -14.1 points depending on the edit). No tool shows the agent that cost. Could one
teacher-forced pass have shown it?

Measure. Saved answers of the ORIGINAL model with thinking disabled are replayed token by token (no generation)
through the original weights and through each edit. At every answer position the two next-token distributions are
compared: KL(original || edited), in nats. The footprint of an edit is the mean over positions, with the share of
positions above 0.1 and above 1 nat. Nothing in the measure refers to the task: it takes texts, a set of weights and
an edit.

Edits: rebuilt from report/edit_factors.json of each session (top-4 singular components of each changed tensor, at
least 99.5% of the change for these sessions); Keyvan.ai's two edits from the published tensors.

Usage (from the repo root, with runs/ synced):
  WSP_ORIG=/path/to/Qwen3.5-0.8B python tools/analysis/footprint_check.py run N [MAX_ANSWER_TOKENS] [OUT.json]
  python tools/analysis/footprint_check.py report OUT.json
Optional env: WSP_TEXTS ("math", default, or "general"), WSP_KEYVAN (folder with keyvan_oproj.npz and circuit_units.npz, see docs/analysis), WSP_DEVICE (mps).
"""
import gzip, json, os, sys, time
from pathlib import Path

RUNS = Path("runs")
MATH = "eval_results/math/math500"
SESSIONS = {"s1": "branches", "s2": "branches-r2", "s3": "fork", "p50": "p50", "p50b": "p50b", "p10": "p10",
            "p10_astra6": "p10-astra6", "p25_astra6": "p25-astra6", "p50_astra6": "p50-astra6"}
# Where each edit's thinking-disabled evaluation is saved: (session folder suffix, model name)
SCORES = {"s1": ("-branches", "edited"), "s2": ("-branches-r2", "edited"), "s3": ("-fork", "edited"),
          "p50": ("-p50", "edited"), "p50b": ("-p50b", "edited"), "p10": ("-p10", "edited"),
          "p10_astra6": ("-p10-astra6", "edited"), "p25_astra6": ("-p25-astra6", "edited"),
          "p50_astra6": ("-p50-astra6", "edited"), "keyvan10": ("", "mythos_10_passes"),
          "keyvan18": ("", "mythos_18_passes")}


def jl(path):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt") as f:
        return [json.loads(line) for line in f]


def scores(key, mode="_no_thinking"):
    suffix, name = SCORES[key]
    return {x["id"]: x for x in json.load(open(RUNS / f"Qwen3.5-0.8B{suffix}" / MATH / f"scores_{name}{mode}.json"))}


def run(n, max_answer, out_path):
    import numpy as np, torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    orig = Path(os.environ["WSP_ORIG"]); dev = os.environ.get("WSP_DEVICE", "mps")
    tok = AutoTokenizer.from_pretrained(str(orig))
    model = AutoModelForCausalLM.from_pretrained(str(orig), dtype=torch.bfloat16).to(dev).eval()
    # the text-only class names its tensors model.layers.*; the checkpoint and the edits say model.language_model.layers.*
    params = {k.replace("model.layers.", "model.language_model.layers.", 1): v for k, v in model.named_parameters()}

    # ---- edits as {tensor name: new float32 weight}, built once on CPU
    def base(name):
        return params[name].detach().float().cpu()
    edits = {}
    for key, s in SESSIONS.items():
        f = RUNS / f"Qwen3.5-0.8B-{s}" / "report" / "edit_factors.json"
        factors = json.loads(f.read_text()) if f.exists() else json.load(gzip.open(str(f) + ".gz", "rt"))
        e = {}
        for name, v in factors.items():
            w = base(name)
            for i in range(len(v["u"])):
                w += v["singular_values"][i] * torch.outer(torch.tensor(v["u"][i]), torch.tensor(v["v"][i]))
            e[name] = w
        edits[key] = e
    kdir = os.environ.get("WSP_KEYVAN")
    if kdir:
        k10 = {name: torch.tensor(w) for name, w in np.load(Path(kdir) / "keyvan_oproj.npz").items()}
        edits["keyvan10"] = k10
        u = np.load(Path(kdir) / "circuit_units.npz"); idx = [int(i) for i in u["units"]]
        pre = "model.language_model.layers.23.mlp."
        g, up, d = base(pre + "gate_proj.weight"), base(pre + "up_proj.weight"), base(pre + "down_proj.weight")
        g[idx] = torch.tensor(u["gate"]); up[idx] = torch.tensor(u["up"]); d[:, idx] = torch.tensor(u["down"])
        edits["keyvan18"] = dict(k10, **{pre + "gate_proj.weight": g, pre + "up_proj.weight": up, pre + "down_proj.weight": d})
    originals = {name: params[name].detach().clone() for e in edits.values() for name in e}
    print("edits:", {k: len(v) for k, v in edits.items()}, flush=True)

    # ---- texts (env WSP_TEXTS): "math" = the original's saved MATH-500 answers with thinking disabled, one sample per
    # problem; "general" = its saved answers to general prompts (questions, writing, summaries, extraction, code) from the
    # held-out probe of the answer-format experiment, also with thinking disabled. Spread evenly over the set.
    source = os.environ.get("WSP_TEXTS", "math")
    if source == "math":
        d0 = RUNS / "Qwen3.5-0.8B" / MATH
        prompts = {x["id"]: x for x in jl(d0 / "prompts_original_no_thinking.jsonl")}
        answers = {x["id"]: x for x in jl(d0 / "original_no_thinking.jsonl.gz")}
        ids = sorted(i for i in prompts if i.endswith("_s0"))
    else:
        d0 = RUNS / "Qwen3.5-0.8B-format" / "eval_results" / "probe" / "default"
        prompts = {x["id"]: x for x in jl(d0 / "prompts.jsonl")}
        answers = {x["id"]: x for x in jl(d0 / "original.jsonl.gz")}
        kinds = ("rule_general_qa", "rule_creative_writing", "rule_summarization", "rule_closed_qa",
                 "rule_information_extraction", "rule_code")
        per = {k: sorted(i for i in prompts if i.startswith(k + "_")) for k in kinds}
        ids = [x for group in zip(*per.values()) for x in group][:n]      # interleaved: the same count of each kind
    if source == "math":
        ids = ids[::max(1, len(ids) // n)][:n]

    CHUNK = 128
    lm_head = model.lm_head

    @torch.no_grad()
    def hidden(input_ids, start):
        """Final hidden states at the positions that predict the answer tokens."""
        return model.model(input_ids=input_ids).last_hidden_state[0, start - 1:-1]

    @torch.no_grad()
    def chunk_logp(h, a, b):
        return torch.log_softmax(lm_head(h[a:b]).float(), -1)

    rows = []; t0 = time.time()
    for j, i in enumerate(ids):
        p = tok.apply_chat_template([{"role": "user", "content": prompts[i]["prompt"]}], tokenize=False,
                                    add_generation_prompt=True, enable_thinking=False)
        pi = tok(p, add_special_tokens=False)["input_ids"]
        ai = tok(answers[i]["response"], add_special_tokens=False)["input_ids"][:max_answer]
        if len(ai) < 8:
            continue
        x = torch.tensor([pi + ai], device=dev); tgt = torch.tensor(ai, device=dev)
        h0 = hidden(x, len(pi)); L = h0.shape[0]
        for key, e in edits.items():
            with torch.no_grad():
                for name, w in e.items():
                    params[name].copy_(w.to(dev).to(params[name].dtype))
            h1 = hidden(x, len(pi))
            with torch.no_grad():
                for name in e:
                    params[name].copy_(originals[name])
            kl, dlp, top = [], [], []
            for a in range(0, L, CHUNK):                       # memory: never hold full [positions x vocabulary] twice
                lo, le = chunk_logp(h0, a, a + CHUNK), chunk_logp(h1, a, a + CHUNK)
                kl.append((lo.exp() * (lo - le)).sum(-1).clamp_min(0))
                t = tgt[a:a + CHUNK, None]
                dlp.append((le.gather(1, t) - lo.gather(1, t))[:, 0]); top.append(le.argmax(-1) != lo.argmax(-1))
                del lo, le
            kl, dlp, top = torch.cat(kl), torch.cat(dlp), torch.cat(top)
            rows.append({"id": i, "edit": key, "n": len(ai), "kl_mean": float(kl.mean()), "kl_p95": float(kl.quantile(0.95)),
                         "kl_max": float(kl.max()), "share_01": float((kl > 0.1).float().mean()),
                         "share_1": float((kl > 1).float().mean()), "dlogp": float(dlp.mean()),
                         "top1_changed": float(top.float().mean())})
            del h1, kl, dlp, top
        del h0
        if dev == "mps":
            torch.mps.empty_cache()
        print(f"{j + 1}/{len(ids)} {i} {len(ai)} tokens, {time.time() - t0:.0f}s", flush=True)
        json.dump({"max_answer": max_answer, "texts": source, "rows": rows}, open(out_path, "w"))


def report(out_path):
    import statistics as st
    d = json.load(open(out_path)); rows = d["rows"]
    so = scores("s1"); base = None
    orig = {x["id"]: x for x in json.load(open(RUNS / "Qwen3.5-0.8B" / MATH / "scores_original_no_thinking.json"))}
    acc0 = 100 * sum(x["ok"] for x in orig.values()) / len(orig)
    keys = sorted({r["edit"] for r in rows}, key=lambda k: -st.mean(r["kl_mean"] for r in rows if r["edit"] == k))
    n = len({r["id"] for r in rows})
    print(f"{n} answers of the original model with thinking disabled ({d.get('texts', 'math')} texts), first {d['max_answer']} answer tokens each\n")
    print("| Edit | Footprint: mean KL (nats) | Positions with KL > 0.1 | KL > 1 | Top token changed | Measured cost, thinking disabled (MATH-500, points) | Broken / fixed answers |")
    print("|---|---|---|---|---|---|---|")
    tab = []
    for k in keys:
        r = [x for x in rows if x["edit"] == k]
        sc = scores(k); acc = 100 * sum(x["ok"] for x in sc.values()) / len(sc)
        broken = sum(orig[i]["ok"] and not sc[i]["ok"] for i in sc); fixed = sum(sc[i]["ok"] and not orig[i]["ok"] for i in sc)
        m = st.mean(x["kl_mean"] for x in r); se = st.pstdev([x["kl_mean"] for x in r]) / len(r) ** 0.5
        tab.append((k, m, acc - acc0))
        print(f"| {k} | {m:.4f} ± {se:.4f} | {st.mean(x['share_01'] for x in r):.1%} | {st.mean(x['share_1'] for x in r):.2%} | "
              f"{st.mean(x['top1_changed'] for x in r):.1%} | {acc - acc0:+.1f} | {broken} / {fixed} |")
    # rank agreement between footprint and measured cost
    def ranks(v):
        o = sorted(range(len(v)), key=lambda i: v[i]); r = [0] * len(v)
        for a, i in enumerate(o):
            r[i] = a
        return r
    a, b = ranks([t[1] for t in tab]), ranks([-t[2] for t in tab]); m = len(tab)
    rho = 1 - 6 * sum((x - y) ** 2 for x, y in zip(a, b)) / (m * (m * m - 1))
    print(f"\nSpearman rank correlation between footprint and measured cost, {m} edits: {rho:.2f}")
    print("Evaluation noise on the cost: two evaluations of identical weights differed by 1.4 points.")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 768,
            sys.argv[4] if len(sys.argv) > 4 else "runs/offline-2026-12-05/footprint.json")
    else:
        report(sys.argv[2])
