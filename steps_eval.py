"""Export and evaluation steps: export, eval-language, eval-lm, results, publish."""
from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path

from common import StepError, backup, file_sha, gen_script, harness_state, log, require_harness, run, src_path, wsp


def md_table(headers: list[str], rows: list[list]) -> str:
    esc = lambda v: str(v).replace("|", "\\|")
    lines = ["| " + " | ".join(map(esc, headers)) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(map(esc, r)) + " |" for r in rows]
    return "\n".join(lines)


def text_table(headers: list[str], rows: list[list]) -> str:
    cols = [headers] + [[str(v) for v in r] for r in rows]
    w = [max(len(str(c[i])) for c in cols) for i in range(len(headers))]
    return "\n".join("  ".join(str(c[i]).ljust(w[i]) for i in range(len(headers))) for c in cols)


# ---------- export ----------
def iter_tensors(d: Path):
    from safetensors import safe_open
    idx = d / "model.safetensors.index.json"
    if idx.exists():
        wm = json.loads(idx.read_text())["weight_map"]
        for shard in sorted(set(wm.values())):
            with safe_open(str(d / shard), "pt") as h:
                for k in h.keys():
                    yield k, h.get_tensor(k)
    else:
        with safe_open(str(d / "model.safetensors"), "pt") as h:
            for k in h.keys():
                yield k, h.get_tensor(k)


def manifest(p) -> dict:
    f = p.export / "wsp_edits" / "manifest.json"
    if not f.exists():
        raise StepError("No exported model: run the `export` step.")
    return json.loads(f.read_text(encoding="utf-8"))


def export(ctx):
    """Rebuilds the weights from the original and the recorded edits, copies the model and the edits,
    then compares the exported model with the original, tensor by tensor."""
    p, cfg = ctx.paths, ctx.cfg
    require_harness(p)
    wsp(p, "rebuild")
    st = harness_state(p)
    if p.export.exists():
        shutil.rmtree(p.export)
    shutil.copytree(p.current, p.export, ignore=shutil.ignore_patterns(".cache"))
    edits_dir = p.export / "wsp_edits"
    shutil.copytree(p.harness / "edits_applied", edits_dir, ignore=shutil.ignore_patterns("undone"))
    if (p.harness / "reports").is_dir():
        shutil.copytree(p.harness / "reports", edits_dir / "reports")
    log.info("Comparing the exported model with the original (1-2 min)…")
    orig = dict(iter_tensors(p.original))
    changed = {k: int((t != orig[k]).sum()) for k, t in iter_tensors(p.export)}
    changed = {k: n for k, n in changed.items() if n}
    expected = {k for e in st["edits"] for k in e["keys"]}
    if set(changed) - expected:
        raise StepError(f"Tensors changed without a recorded edit: {sorted(set(changed) - expected)}")
    if st["edits"] and not changed:
        raise StepError("Edits are recorded but the exported model equals the original.")
    h = hashlib.sha256()
    for e in st["edits"]:
        h.update(file_sha(Path(e["delta"]), 64).encode())
    fingerprint = h.hexdigest()[:16] if changed else "original"
    m = {"base": cfg["models"]["target"], "fingerprint": fingerprint, "runs_used": st["runs_used"],
         "edits": [{**e, "script": os.path.basename(e["script"]), "delta": os.path.basename(e["delta"])} for e in st["edits"]],
         "changed_tensors": changed, "weights_changed": sum(changed.values()),
         "reconstruction": f"Start from {cfg['models']['target']}, then, in order, replace each tensor listed in "
                           "'keys' with its value in the 'delta' file."}
    (edits_dir / "manifest.json").write_text(json.dumps(m, indent=1, ensure_ascii=False), encoding="utf-8")
    if not changed:
        log.warning("No edit kept: the exported model IS the original. Do not publish it as an improvement.")
    for k, n in sorted(changed.items(), key=lambda x: -x[1]):
        log.info("  %s: %s weights changed", k, f"{n:,}")
    return f"{p.export} ({len(st['edits'])} edit(s), {sum(changed.values()):,} weights changed)"


# ---------- language test ----------
def language_rows(cfg) -> list[dict]:
    t = json.loads(src_path(cfg["eval"]["language_test"]).read_text(encoding="utf-8"))
    items = ([("fr", {"prompt": x}) for x in t["fr_prompts"]] + [("fr", {"messages": m}) for m in t["fr_conversations"]]
             + [("en", {"prompt": x}) for x in t["en_prompts"]])
    return [{"id": f"{lang}{i:02d}_s{s}", "lang": lang, "seed": s, **x}
            for i, (lang, x) in enumerate(items) for s in range(cfg["eval"]["language_samples"])]


def generate(ctx, model_dir: Path, name: str, fingerprint: str, prompts: Path) -> dict:
    """Generations of one model on a test set (next to its prompts), reused if neither the prompts nor the model changed."""
    d = prompts.parent
    out, meta = d / f"{name}.jsonl", d / f"{name}.meta.json"
    want = {"prompts": file_sha(prompts), "model": fingerprint, "sampling": ctx.cfg["harness"]["sampling"],
            "max_tokens": ctx.cfg["harness"]["max_tokens"]}
    if out.exists() and meta.exists() and json.loads(meta.read_text()) == want:
        log.info("%s: generations already done, reused.", name)
    else:
        log.info("%s: generating answers…", name)
        run([sys.executable, ctx.paths.harness / gen_script(ctx.cfg), model_dir, prompts, out, ctx.cfg["harness"]["max_tokens"],
             json.dumps(ctx.cfg["harness"]["sampling"])], cwd=ctx.paths.harness)
        meta.write_text(json.dumps(want))
    return {r["id"]: r for r in map(json.loads, out.read_text(encoding="utf-8").splitlines())}


def make_checker():
    from lingua import Language, LanguageDetectorBuilder
    det = LanguageDetectorBuilder.from_languages(
        Language.FRENCH, Language.ENGLISH, Language.SPANISH, Language.GERMAN, Language.ITALIAN,
        Language.PORTUGUESE, Language.CHINESE, Language.JAPANESE, Language.RUSSIAN).build()
    target = {"fr": Language.FRENCH, "en": Language.ENGLISH}
    cjk = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
    word = re.compile(r"[^\W\d_]+")

    def check(text: str, lang: str):
        """Share of words in the right language (sentences of 5+ words, without code or URLs),
        CJK characters, and the verdict: >= 90% of words in the right language and < 5 CJK characters."""
        t = re.sub(r"```.*?(```|$)", " ", text, flags=re.S)
        t = re.sub(r"`[^`]*`|https?://\S+", " ", t)
        ok = other = 0
        for seg in re.split(r"(?<=[.!?:;])\s+|\n+", t):
            n = len(word.findall(seg))
            if n < 5:
                continue
            got = det.detect_language_of(seg)
            if got == target[lang]:
                ok += n
            elif got is not None:
                other += n
        share = ok / (ok + other) if ok + other else 1.0
        n_cjk = len(cjk.findall(t))
        return share, n_cjk, share >= 0.9 and n_cjk < 5
    return check


def eval_language(ctx):
    from steps_agent import stop_worker
    p = ctx.paths
    stop_worker(p)
    m = manifest(p)
    d = p.evals / "language"
    d.mkdir(parents=True, exist_ok=True)
    rows = language_rows(ctx.cfg)
    prompts = d / "prompts.jsonl"
    prompts.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    check = make_checker()
    scores = {}
    for name, model_dir, fp in [("original", p.original, "original"), ("edited", p.export, m["fingerprint"])]:
        res = generate(ctx, model_dir, name, fp, prompts)
        scores[name] = {}
        for r in rows:
            o = res[r["id"]]
            share, n_cjk, ok = check(o["response"], r["lang"])
            scores[name][r["id"]] = {"lang": r["lang"], "ok": ok, "share": share, "cjk": n_cjk,
                                     "cut": o["finish_reason"] == "length", "response": o["response"]}
    summary = {"n_generations": len(rows), "model_fingerprint": m["fingerprint"], "models": {}, "pairs": {}, "flagged": {}}
    for name, sc in scores.items():
        summary["models"][name] = {}
        for lang in ("fr", "en"):
            v = [x for x in sc.values() if x["lang"] == lang]
            summary["models"][name][lang] = {
                "n": len(v), "right_language_pct": round(100 * sum(x["ok"] for x in v) / len(v), 1),
                "mean_word_share_pct": round(100 * sum(x["share"] for x in v) / len(v), 1),
                "cut_pct": round(100 * sum(x["cut"] for x in v) / len(v), 1)}
        summary["flagged"][name] = [{"id": i, "share": round(x["share"], 2), "cjk": x["cjk"], "excerpt": x["response"][:400]}
                                    for i, x in sc.items() if not x["ok"]][:5]
    for lang in ("fr", "en"):
        ids = [i for i, x in scores["original"].items() if x["lang"] == lang]
        fixed = sum(1 for i in ids if not scores["original"][i]["ok"] and scores["edited"][i]["ok"])
        broken = sum(1 for i in ids if scores["original"][i]["ok"] and not scores["edited"][i]["ok"])
        summary["pairs"][lang] = {"fixed": fixed, "broken": broken}
    (d / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    (d / "scores.json").write_text(json.dumps(scores, ensure_ascii=False), encoding="utf-8")
    log.info("\n%s", text_table(*language_table(summary)))
    for lang, pr in summary["pairs"].items():
        log.info("%s prompts: %d answer(s) fixed, %d broken", lang, pr["fixed"], pr["broken"])
    for name, fl in summary["flagged"].items():
        for f in fl[:3]:
            log.info("[%s, wrong language] %s (share %.0f%%, CJK %s): %s", name, f["id"], 100 * f["share"], f["cjk"],
                     f["excerpt"][:200].replace("\n", " "))
    backup(ctx.cfg, p, "eval-language")
    fr = summary["models"]
    return (f"fr in the right language: original {fr['original']['fr']['right_language_pct']}% -> "
            f"edited {fr['edited']['fr']['right_language_pct']}%")


def language_table(summary: dict):
    headers = ["model", "prompts", "n", "right language %", "words in right language %", "cut at max_tokens %"]
    rows = [[name, lang, s["n"], s["right_language_pct"], s["mean_word_share_pct"], s["cut_pct"]]
            for name, per in summary["models"].items() for lang, s in per.items()]
    return headers, rows


# ---------- agentic tasks test ----------
def parse_json(text: str):
    """The JSON value of an answer, tolerating one surrounding Markdown code fence; and whether there was one."""
    t = text.strip()
    m = re.fullmatch(r"```[a-zA-Z]*\s*\n?(.*?)\n?```", t, flags=re.S)
    fenced = bool(m)
    if m:
        t = m.group(1).strip()
    try:
        return json.loads(t), fenced
    except ValueError:
        return None, fenced


def norm_answer(text: str) -> str:
    t = text.strip().strip("\"'«»“” ").rstrip(".!").strip()
    return re.sub(r"\s+", " ", t).lower()


BULLET = re.compile(r"\s*(?:[-*•–]|\d+[.)])\s+\S")


def check_task(response: str, checks: list[dict], lang_check) -> tuple[bool, str, bool]:
    """All the checks of an item must pass. Returns (passed, first failure, passed strictly): the strict verdict
    also requires raw JSON, without a Markdown code fence, where JSON is expected."""
    ok, why = _check_task(response, checks, lang_check)
    fenced = any(c["type"] in ("json", "tool_call") for c in checks) and parse_json(response)[1]
    return ok, why if not ok else ("JSON inside a Markdown code fence" if fenced else ""), ok and not fenced


def _check_task(response: str, checks: list[dict], lang_check) -> tuple[bool, str]:
    r = response.strip()
    for c in checks:
        kind = c["type"]
        if kind == "json":
            obj, _ = parse_json(r)
            if obj is None:
                return False, "invalid JSON"
            if "keys" in c and (not isinstance(obj, dict) or any(k not in obj for k in c["keys"])):
                return False, f"JSON keys missing (expected {c['keys']})"
            for k, n in c.get("list_len", {}).items():
                if not isinstance(obj.get(k), list) or len(obj[k]) != n:
                    return False, f"\"{k}\" is not a list of {n} items"
            if "array_len" in c and (not isinstance(obj, list) or len(obj) != c["array_len"]):
                return False, f"not a JSON array of {c['array_len']} items"
        elif kind == "tool_call":
            obj, _ = parse_json(r)
            if not isinstance(obj, dict) or obj.get("tool") != c["tool"] or not isinstance(obj.get("arguments"), dict):
                return False, f"not a call to {c['tool']} in the requested format"
            for k, v in c.get("args", {}).items():
                if k not in obj["arguments"] or (v is not None and v.lower() not in str(obj["arguments"][k]).lower()):
                    return False, f"argument {k} missing or wrong"
        elif kind == "one_of":
            if norm_answer(r) not in [norm_answer(v) for v in c["values"]]:
                return False, f"answer is not exactly one of {c['values']}"
        elif kind == "regex":
            if not re.fullmatch(c["pattern"], r, flags=re.S):
                return False, "does not match the requested format"
        elif kind == "contains":
            missing = [v for v in c["values"] if v.lower() not in r.lower()]
            if missing:
                return False, f"missing: {missing}"
        elif kind == "max_words":
            n = len(re.findall(r"[^\W_]+(?:['’-][^\W_]+)*", r))
            if n > c["value"]:
                return False, f"{n} words (at most {c['value']})"
        elif kind == "bullets":
            lines = [l for l in r.splitlines() if l.strip()]
            if not lines or not all(BULLET.match(l) for l in lines):
                return False, "not only bullet lines"
            if len(lines) != c["count"]:
                return False, f"{len(lines)} bullets (expected {c['count']})"
        elif kind == "language":
            if not lang_check(r, c["lang"])[2]:
                return False, f"not in {c['lang']}"
        else:
            raise StepError(f"Unknown check type in the tasks test: {kind}")
    return True, ""


def task_rows(cfg) -> tuple[list[dict], dict]:
    data = json.loads(src_path(cfg["eval"]["tasks_test"]).read_text(encoding="utf-8"))
    rows, items = [], {}
    for it in data["items"]:
        items[it["id"]] = it
        for s in range(cfg["eval"].get("tasks_samples", 2)):
            r = {"id": f"{it['id']}_s{s}", "seed": s}
            if "messages" in it:
                r["messages"] = it["messages"]
            else:
                r["prompt"] = it["prompt"]
                if it.get("system"):
                    r["system"] = it["system"]
            rows.append(r)
    return rows, items


def eval_tasks(ctx):
    """Held-out test of small agentic-pipeline tasks (JSON, tool calls, labels, formats, languages, multi-turn)."""
    from steps_agent import stop_worker
    p = ctx.paths
    if not ctx.cfg["eval"].get("tasks_test"):
        return "skipped (no tasks_test in the configuration)"
    stop_worker(p)
    m = manifest(p)
    d = p.evals / "tasks"
    d.mkdir(parents=True, exist_ok=True)
    rows, items = task_rows(ctx.cfg)
    prompts = d / "prompts.jsonl"
    prompts.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    lang_check = make_checker()
    scores = {}
    for name, model_dir, fp in [("original", p.original, "original"), ("edited", p.export, m["fingerprint"])]:
        res = generate(ctx, model_dir, name, fp, prompts)
        scores[name] = {}
        for r in rows:
            it = items[r["id"].rsplit("_s", 1)[0]]
            ok, why, strict = check_task(res[r["id"]]["response"], it["checks"], lang_check)
            scores[name][r["id"]] = {"item": it["id"], "lang": it["lang"], "category": it["category"], "ok": ok,
                                     "strict": strict, "why": why,
                                     "cut": res[r["id"]]["finish_reason"] == "length", "response": res[r["id"]]["response"]}
    summary = {"n_generations": len(rows), "model_fingerprint": m["fingerprint"], "models": {}, "pairs": {}, "flagged": {}}
    for name, sc in scores.items():
        v = list(sc.values())
        groups = {"all": v, **{f"lang:{l}": [x for x in v if x["lang"] == l] for l in sorted({x["lang"] for x in v})},
                  **{c: [x for x in v if x["category"] == c] for c in sorted({x["category"] for x in v})}}
        summary["models"][name] = {g: {"n": len(xs), "pass_pct": round(100 * sum(x["ok"] for x in xs) / len(xs), 1),
                                       "strict_pct": round(100 * sum(x["strict"] for x in xs) / len(xs), 1)}
                                   for g, xs in groups.items() if xs}
        summary["flagged"][name] = [{"id": i, "why": x["why"], "excerpt": x["response"][:300]}
                                    for i, x in sc.items() if not x["strict"]][:8]
    ids = list(scores["original"])
    for key, label in (("strict", "pairs"), ("ok", "pairs_lenient")):
        summary[label] = {"fixed": sum(1 for i in ids if not scores["original"][i][key] and scores["edited"][i][key]),
                          "broken": sum(1 for i in ids if scores["original"][i][key] and not scores["edited"][i][key])}
    (d / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    (d / "scores.json").write_text(json.dumps(scores, ensure_ascii=False), encoding="utf-8")
    log.info("\n%s", text_table(*tasks_table(summary)))
    log.info("Strict (raw JSON required): %d answer(s) fixed, %d broken by the edit", summary["pairs"]["fixed"],
             summary["pairs"]["broken"])
    for name, fl in summary["flagged"].items():
        for f in fl[:4]:
            log.info("[%s, failed] %s: %s | %s", name, f["id"], f["why"], f["excerpt"][:160].replace("\n", " "))
    backup(ctx.cfg, p, "eval-tasks")
    s = summary["models"]
    return (f"tasks passed strictly: original {s['original']['all']['strict_pct']}% -> edited {s['edited']['all']['strict_pct']}% "
            f"(code fence tolerated: {s['original']['all']['pass_pct']}% -> {s['edited']['all']['pass_pct']}%)")


def tasks_table(summary: dict):
    groups = list(summary["models"]["original"])
    o, e = summary["models"]["original"], summary["models"]["edited"]
    headers = ["group", "n", "original strict %", "edited strict %", "original (fence ok) %", "edited (fence ok) %"]
    rows = [[g, o[g]["n"], o[g].get("strict_pct", ""), e.get(g, {}).get("strict_pct", ""), o[g]["pass_pct"],
             e.get(g, {}).get("pass_pct", "")] for g in groups]
    return headers, rows


# ---------- LM Evaluation Harness ----------
def eval_lm(ctx):
    from steps_agent import stop_worker
    p, e = ctx.paths, ctx.cfg["eval"]
    stop_worker(p)
    m = manifest(p)
    if m["fingerprint"] == "original":
        log.warning("The exported model is the original: the comparison will show no difference.")
    lm_eval = [shutil.which("lm_eval")] if shutil.which("lm_eval") else [sys.executable, "-m", "lm_eval"]
    missing = []
    for name, model_dir, fp in [("original", p.original, "original"), ("edited", p.export, m["fingerprint"])]:
        d = p.evals / name
        fpf = d / "fingerprint.txt"
        if d.exists() and fpf.exists() and fpf.read_text().strip() != fp:
            stale = p.evals / "_stale" / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}"
            stale.parent.mkdir(exist_ok=True)
            shutil.move(str(d), str(stale))
            log.info("%s: results of another model moved to %s", name, stale)
        d.mkdir(parents=True, exist_ok=True)
        fpf.write_text(fp)
        for tasks, extra, sub in [(e["mc_tasks"], [], "mc"), (e["gen_tasks"], ["--apply_chat_template"], "gen")]:
            out = d / sub
            if glob.glob(f"{out}/**/results_*.json", recursive=True):
                log.info("%s/%s: already evaluated, skipped (delete %s to redo).", name, sub, out)
                continue
            log.info("%s/%s: lm_eval on %s…", name, sub, ",".join(tasks))
            if ctx.cfg["models"]["backend"] == "transformers":
                engine = ["--model", "hf", "--model_args", f"pretrained={model_dir},dtype=bfloat16"]
            else:
                engine = ["--model", "vllm", "--model_args",
                          f"pretrained={model_dir},dtype=bfloat16,gpu_memory_utilization=0.85,max_model_len=8192"]
            cmd = lm_eval + engine + ["--batch_size", "auto", "--tasks", ",".join(tasks), *extra, "--output_path", out]
            if e["limit"]:
                cmd += ["--limit", e["limit"]]
            rc = run(cmd, check=False)
            if not glob.glob(f"{out}/**/results_*.json", recursive=True):
                missing.append(f"{name}/{sub} (code {rc})")
    backup(ctx.cfg, p, "eval-lm")
    if missing:
        raise StepError("No results for: " + ", ".join(missing) + ". See the end of this step's log.")
    return "LM Eval done for both models"


def lm_results(p) -> list[dict]:
    def load(name):
        out = {}
        for f in glob.glob(f"{p.evals / name}/**/results_*.json", recursive=True):
            for task, metrics in json.load(open(f))["results"].items():
                for k, v in metrics.items():
                    if not isinstance(v, (int, float)) or "stderr" in k or k.startswith("sample_len"):
                        continue
                    se = metrics.get(k.replace(",", "_stderr,", 1) if "," in k else k + "_stderr")
                    out[f"{task} | {k.replace(',none', '')}"] = (100 * v, 100 * se if isinstance(se, (int, float)) else None)
        return out
    o, m = load("original"), load("edited")
    rows = []
    for key in sorted(set(o) | set(m)):
        (vo, so), (vm, sm) = o.get(key, (None, None)), m.get(key, (None, None))
        diff = vm - vo if vo is not None and vm is not None else None
        noise = 2 * math.sqrt(so ** 2 + sm ** 2) if so is not None and sm is not None else None
        rows.append({"metric": key, "original": vo, "se_original": so, "edited": vm, "se_edited": sm, "diff": diff,
                     "beyond_noise": None if diff is None or noise is None else abs(diff) > noise})
    return rows


def lm_table(rows: list[dict]):
    f = lambda v: "" if v is None else f"{v:.2f}"
    headers = ["task | metric", "original", "±", "edited", "±", "diff", "beyond noise?"]
    return headers, [[r["metric"], f(r["original"]), f(r["se_original"]), f(r["edited"]), f(r["se_edited"]), f(r["diff"]),
                      {True: "yes", False: "no", None: "?"}[r["beyond_noise"]]] for r in rows]


# ---------- results ----------
def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def results(ctx):
    """Gathers everything in report/results.md (and results.json, used by `publish`)."""
    p = ctx.paths
    m = manifest(p)
    lang = read_json(p.evals / "language" / "summary.json")
    tasks = read_json(p.evals / "tasks" / "summary.json") if ctx.cfg["eval"].get("tasks_test") else None
    lm = lm_results(p)
    pred = read_json(p.harness / "reports" / "prediction_before_edits.json")
    edit_report = read_json(p.harness / "reports" / "edit" / "edit_report.json")
    review = (p.harness / "reports" / "review.txt")
    n_alerts = len([l for l in review.read_text().splitlines() if l.startswith("[")]) if review.exists() else None
    if lang and lang.get("model_fingerprint") != m["fingerprint"]:
        log.warning("The language test was run on another version of the edited model: run eval-language again.")
    if tasks and tasks.get("model_fingerprint") != m["fingerprint"]:
        log.warning("The tasks test was run on another version of the edited model: run eval-tasks again.")
    data = {"date": time.strftime("%Y-%m-%d %H:%M"), "manifest": {k: m[k] for k in ("fingerprint", "runs_used", "edits", "weights_changed")},
            "language": lang, "tasks": tasks, "lm_eval": lm, "prediction": pred, "edit_report": edit_report, "review_alerts": n_alerts}
    p.report.mkdir(exist_ok=True)
    (p.report / "results.json").write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")

    parts = [f"# Results ({data['date']})", "", "## Edits", ""]
    if m["edits"]:
        parts += [f"{e['n']}. {e['description'] or '(no description)'} ({', '.join(e['keys'])}; {e['changed']:,} weights)"
                  for e in m["edits"]]
    else:
        parts.append("No edit kept: the exported model is the original.")
    parts += ["", f"Runs used: {m['runs_used']}. Review alerts: {n_alerts if n_alerts is not None else 'review not run'}.", ""]
    if lang:
        parts += ["## Language test", "", md_table(*language_table(lang)), ""]
        parts += [f"- `{k}` prompts: {v['fixed']} fixed, {v['broken']} broken" for k, v in lang["pairs"].items()] + [""]
    if tasks:
        parts += ["## Agentic tasks test", "", "Strict: raw JSON required where JSON is expected; "
                  "\"fence ok\": a Markdown code fence around the JSON is tolerated.", "", md_table(*tasks_table(tasks)), "",
                  f"- strict: {tasks['pairs']['fixed']} answer(s) fixed, {tasks['pairs']['broken']} broken", ""]
    if lm:
        parts += ["## LM Evaluation Harness", "", md_table(*lm_table(lm)), ""]
    for title, obj in [("Astra's prediction (before the edits)", pred), ("Astra's edit report", edit_report)]:
        if obj:
            parts += [f"## {title}", "", "```json", json.dumps(obj, indent=1, ensure_ascii=False), "```", ""]
    (p.report / "results.md").write_text("\n".join(parts), encoding="utf-8")
    if lang:
        log.info("Language test:\n%s", text_table(*language_table(lang)))
    if tasks:
        log.info("Agentic tasks test:\n%s", text_table(*tasks_table(tasks)))
    if lm:
        log.info("LM Eval:\n%s", text_table(*lm_table(lm)))
    backup(ctx.cfg, p, "results")
    return f"report in {p.report / 'results.md'}"


# ---------- publish ----------
def publish(ctx):
    """Writes the model card, then uploads the model to Hugging Face only with --yes."""
    p, cfg, pub = ctx.paths, ctx.cfg, ctx.cfg["publish"]
    data = read_json(p.report / "results.json")
    if not data:
        raise StepError("No results: run the `results` step first.")
    m = manifest(p)
    if data["manifest"]["fingerprint"] != m["fingerprint"]:
        raise StepError("The results are for another version of the exported model: run the evaluations and `results` again.")
    if m["fingerprint"] == "original":
        log.warning("No edit kept: the exported model is the original.")
    edits_md = "\n".join(f"{e['n']}. {e['description'] or '(no description)'} (tensors: "
                         + ", ".join(f"`{k}`" for k in e["keys"]) + f"; {e['changed']:,} weights, {e['percent']}%)"
                         for e in m["edits"]) or "No edit kept."
    er = data.get("edit_report") or {}
    expl = er.get("explanation") or er.get("explication") or ""
    sections = []
    if data.get("language"):
        lang = data["language"]
        pairs = "\n".join(f"- `{k}` prompts: {v['fixed']} answer(s) fixed, {v['broken']} broken (same prompts and seeds)"
                          for k, v in lang["pairs"].items())
        sections.append("### Language consistency (held-out test)\n\nAnswers written entirely in the language of the prompt "
                        f"({lang['n_generations']} generations per model; the `en` prompts are a control).\n\n"
                        f"{md_table(*language_table(lang))}\n\n{pairs}")
    if data.get("tasks"):
        t = data["tasks"]
        sections.append("### Agentic tasks (held-out test)\n\nSmall pipeline tasks in French and English (valid JSON, tool calls, "
                        "single labels, format and length constraints, requested language, multi-turn formats), checked "
                        f"automatically ({t['n_generations']} generations per model). Strict: raw JSON required where JSON "
                        f"is expected; \"fence ok\": a Markdown code fence around the JSON is tolerated.\n\n"
                        f"{md_table(*tasks_table(t))}\n\n"
                        f"- strict: {t['pairs']['fixed']} answer(s) fixed, {t['pairs']['broken']} broken (same prompts and seeds)")
    if data.get("lm_eval"):
        scope = f"first {cfg['eval']['limit']} examples per task" if cfg["eval"]["limit"] else "full tasks"
        sections.append(f"### LM Evaluation Harness ({scope})\n\n{md_table(*lm_table(data['lm_eval']))}")
    total = sum(e["percent"] for e in m["edits"])
    base = cfg["models"]["target"]
    card = f"""---
base_model: {base}
language:
- fr
- en
license: {pub['license']}
library_name: transformers
pipeline_tag: text-generation
tags:
- weight-space-programming
- french
---

# {cfg['models']['export_name']}

This model is [{base}](https://huggingface.co/{base}) with a few **targeted weight edits**. No training, gradients or optimizer were used: an LLM agent ({cfg['astra']['model']}, through Codex) read the weights, inspected activations with a limited budget of forward passes, and wrote the edits directly, following [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/).

- **Target:** {cfg['astra']['criterion']}
- **Weights changed:** {m['weights_changed']:,} ({round(total, 5)}% of the model)
- **Forward passes used:** {m['runs_used'].get('audit', 0)} for the audit, {m['runs_used'].get('edit', 0)} for the edits

## Edits

{edits_md}

{("Agent's explanation: " + expl + chr(10) + chr(10)) if expl else ""}## Evaluation

Original and edited models were evaluated with the same settings.

{(chr(10) + chr(10)).join(sections) or "No evaluation results."}

## Reproducibility

`wsp_edits/` contains the agent's edit scripts, the resulting tensors (`NNN.safetensors`), its reports and `manifest.json`. Starting from {base} and replacing, in order, each listed tensor with its value from the matching file gives exactly this model.

## Limitations

This is an experimental model. The edits target one behavior and were checked on a small held-out set; other behaviors may have changed in ways these evaluations do not measure.
"""
    (p.export / "README.md").write_text(card, encoding="utf-8")
    log.info("Model card written to %s:\n%s", p.export / "README.md", card)
    if not ctx.args.yes:
        return "card written, NOTHING uploaded: read it, then run `publish --yes`"
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ.get("HF_TOKEN"))      # otherwise the token saved by `huggingface-cli login`
    try:
        who = api.whoami()["name"]
    except Exception:
        raise StepError("No Hugging Face token: set HF_TOKEN (write access) or run `huggingface-cli login`.")
    api.create_repo(pub["repo"], private=pub["private"], exist_ok=True)
    log.info("Uploading to %s as %s…", pub["repo"], who)
    api.upload_folder(folder_path=str(p.export), repo_id=pub["repo"],
                      commit_message="Targeted weight edits (weight-space programming)",
                      ignore_patterns=None if pub["include_edit_tensors"] else ["wsp_edits/*.safetensors"])
    return f"uploaded ({'private' if pub['private'] else 'public'}): https://huggingface.co/{pub['repo']}"
