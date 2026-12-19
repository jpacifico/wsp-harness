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

from common import SRC, StepError, backup, file_sha, gen_script, harness_state, log, require_harness, run, src_path, wsp

sys.path.insert(0, str(SRC / "harness"))
from _checks import (MATH_INSTRUCTION, check_task, generation_rows, make_language_checker as make_checker,  # noqa: E402
                     summarize as summarize_scores)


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
    if cfg["attempts"]["count"]:
        return "skipped (with [attempts], the exported model is the attempt chosen by `select`)"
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


def generate(ctx, model_dir, name: str, fingerprint: str, prompts: Path, sampling: dict | None = None,
             max_tokens: int | None = None) -> dict:
    """Generations of one model on a test set (next to its prompts), reused if neither the prompts nor the model changed.
    model_dir can be a function returning the folder: it is only called when the generations must be made."""
    d = prompts.parent
    out, meta = d / f"{name}.jsonl", d / f"{name}.meta.json"
    sampling = sampling or ctx.cfg["harness"]["sampling"]
    max_tokens = max_tokens or ctx.cfg["harness"]["max_tokens"]
    want = {"prompts": file_sha(prompts), "model": fingerprint, "sampling": sampling, "max_tokens": max_tokens,
            "chat_template_kwargs": ctx.cfg["harness"]["chat_template_kwargs"]}
    # Other experiments on the same model and server (one folder or a list, searched in order): a model's answers
    # are generated once and reused as a common reference, when model, prompts, sampling and token limit are the same
    others = ctx.cfg["eval"].get("reuse_generations_from") or []
    others = [others] if isinstance(others, str) else others
    for other in others:
        if meta.exists() and json.loads(meta.read_text()) == want:
            break
        o = Path(other) / "eval_results" / d.relative_to(ctx.paths.evals)
        if (o / out.name).exists() and (o / meta.name).exists() and json.loads((o / meta.name).read_text()) == want:
            shutil.copy(o / out.name, out)
            shutil.copy(o / meta.name, meta)
            log.info("%s: generations copied from %s.", name, o)
    if out.exists() and meta.exists() and json.loads(meta.read_text()) == want:
        log.info("%s: generations already done, reused.", name)
    else:
        log.info("%s: generating answers…", name)
        model_dir = model_dir() if callable(model_dir) else model_dir
        t0 = time.time()
        run([sys.executable, ctx.paths.harness / gen_script(ctx.cfg), model_dir, prompts, out, max_tokens,
             json.dumps(sampling)], cwd=ctx.paths.harness)
        meta.write_text(json.dumps(want))
        log.info("%s: done in %d min", name, (time.time() - t0) / 60)
    return {r["id"]: r for r in map(json.loads, out.read_text(encoding="utf-8").splitlines())}


def eval_language(ctx):
    from steps_agent import stop_worker
    p = ctx.paths
    if not ctx.cfg["eval"]["language_test"]:
        return "skipped (no language_test in the configuration)"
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
def task_rows(cfg) -> tuple[list[dict], dict]:
    data = json.loads(src_path(cfg["eval"]["tasks_test"]).read_text(encoding="utf-8"))
    items = {it["id"]: it for it in data["items"]}
    return generation_rows(data["items"], cfg["eval"].get("tasks_samples", 2)), items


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
        summary["models"][name] = summarize_scores(list(sc.values()))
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


# ---------- math: MATH-500 and GSM8K, in the protocol of the MIT / Qwen evaluation ----------
BUILTIN_MATH_SETS = ("math500", "gsm8k", "ifeval")


def practice_problems(name: str, spec: dict, cfg) -> list[dict]:
    """A math set drawn from a practice file: [eval.practice_sets.NAME] file (default: [harness] practice), categories
    (default: all), n (default: all), seed. Only the items graded by one "math" check and asked with the math
    instruction are taken. These problems are NOT held out from an agent that was given this file: use such a set for
    measurements with no agent session (an edit built outside any session, the original model), not to score a session."""
    import random
    if name in BUILTIN_MATH_SETS or not re.fullmatch(r"[A-Za-z0-9_]+", name):
        raise StepError(f"[eval.practice_sets] {name}: a name is made of letters, digits and _, and is not one of "
                        f"{', '.join(BUILTIN_MATH_SETS)}")
    src = spec.get("file") or cfg["harness"].get("practice")
    if not src or not src_path(src).exists():
        raise StepError(f"[eval.practice_sets] {name}: practice file {src or '(none)'} not found (the step setup builds "
                        "the one named by [harness] practice)")
    cats, tail = set(spec.get("categories") or []), "\n" + MATH_INSTRUCTION
    pool = [it for it in json.loads(src_path(src).read_text(encoding="utf-8"))["items"]
            if (not cats or it.get("category") in cats) and [c.get("type") for c in it.get("checks", [])] == ["math"]
            and it.get("prompt", "").endswith(tail)]
    pool.sort(key=lambda it: it["id"])
    random.Random(int(spec.get("seed", 0))).shuffle(pool)
    n = int(spec.get("n") or len(pool))
    if not pool or len(pool) < n:
        raise StepError(f"[eval.practice_sets] {name}: {len(pool)} suitable item(s) in {src} for categories "
                        f"{sorted(cats) or 'all'}, {n} asked")
    return [{"pid": it["id"], "problem": it["prompt"][:-len(tail)], "answer": it["checks"][0]["answer"],
             "subject": f"{it.get('subject', '?')} {it.get('category', '?')}"} for it in pool[:n]]


def math_problems(name: str, cfg) -> list[dict]:
    """[{"pid", "problem", "answer", "subject"}] of a held-out math set (downloaded from the Hugging Face Hub), or of a
    set drawn from a practice file ([eval.practice_sets.NAME], see practice_problems)."""
    spec = (cfg["eval"].get("practice_sets") or {}).get(name)
    if spec is not None:
        return practice_problems(name, spec, cfg)
    from huggingface_hub import hf_hub_download
    if name == "math500":
        f = hf_hub_download("HuggingFaceH4/MATH-500", "test.jsonl", repo_type="dataset")
        rows = [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
        return [{"pid": f"math500_{i:03d}", "problem": r["problem"], "answer": r["answer"],
                 "subject": f"{r.get('subject', '?')} L{r.get('level', '?')}"} for i, r in enumerate(rows)]
    if name == "gsm8k":
        import pandas as pd
        df = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset"))
        limit = cfg["eval"].get("gsm8k_limit") or len(df)
        return [{"pid": f"gsm8k_{i:04d}", "problem": r["question"], "subject": "gsm8k",
                 "answer": r["answer"].split("####")[-1].strip().replace(",", "")} for i, r in df.head(limit).iterrows()]
    if name == "ifeval":            # the 541 prompts, asked as they are (no math instruction), as in the MIT CSAIL study
        from datasets import load_dataset
        return [{"pid": f"ifeval_{r['key']}", "problem": r["prompt"], "subject": "ifeval", "kind": "ifeval",
                 "instruction_id_list": list(r["instruction_id_list"]), "kwargs": list(r["kwargs"])}
                for r in load_dataset("google/IFEval", split="train")]
    raise StepError(f"Unknown math set: {name} (math500, gsm8k, ifeval, or a name defined in [eval.practice_sets])")


def grade_ifeval(response: str, pb: dict, thinking: bool) -> tuple[bool, str]:
    """Strict prompt-level IFEval with the official checkers (lm_eval's copy), on the answer after the last </think>:
    with thinking enabled and no </think> (reasoning cut at the token limit) the answer is empty and fails. Every
    instruction must be followed. Same reading as the MIT CSAIL evaluation (exp8_math/code/evaluate.py, grade_other)."""
    from lm_eval.tasks.ifeval import instructions_registry as IR
    resp = response.split("</think>")[-1].strip() if "</think>" in response else ("" if thinking else response.strip())
    follow = []
    for iid, kw in zip(pb["instruction_id_list"], pb["kwargs"]):
        ins = IR.INSTRUCTION_DICT[iid](iid)
        ins.build_description(**{k: v for k, v in (kw or {}).items() if v is not None})
        args = ins.get_instruction_args()
        if args and "prompt" in args:
            ins.build_description(prompt=pb["problem"])
        follow.append(bool(resp) and bool(ins.check_following(resp)))
    return all(follow), f"{sum(follow)}/{len(follow)} instructions followed" + ("" if resp else " (no answer)")


def math_stats(sc: list[dict]) -> dict:
    """Accuracy with its standard error over samples and over problems, cut answers, closed thinking, length."""
    n = len(sc)
    acc = sum(x["ok"] for x in sc) / n
    by_pb = {}
    for x in sc:
        by_pb.setdefault(x["pid"], []).append(x["ok"])
    means = [sum(v) / len(v) for v in by_pb.values()]
    m = sum(means) / len(means)
    se_pb = (sum((v - m) ** 2 for v in means) / max(len(means) - 1, 1) / len(means)) ** 0.5
    return {"n": n, "acc_pct": round(100 * acc, 1), "se_samples": round(100 * (acc * (1 - acc) / n) ** 0.5, 1),
            "se_problems": round(100 * se_pb, 1), "cut_pct": round(100 * sum(x["cut"] for x in sc) / n, 1),
            "think_closed_pct": round(100 * sum(x["closed"] for x in sc) / n, 1),
            "mean_tokens": round(sum(x["n_tokens"] for x in sc) / n)}


def _weight_map(d: Path) -> dict:
    idx = d / "model.safetensors.index.json"
    if idx.exists():
        return json.loads(idx.read_text())["weight_map"]
    from safetensors import safe_open
    with safe_open(str(d / "model.safetensors"), "pt") as h:
        return {k: "model.safetensors" for k in h.keys()}


def edit_factors(original: Path, edited: Path, names: list[str], k: int = 4) -> dict:
    """Low-rank summary of the change of each edited tensor (edited - original): norms, singular values, and the top-k
    singular vectors, small enough for the reports repo. Used to compare edits (e.g. with the published ones)."""
    import torch
    from safetensors import safe_open
    wo, we = _weight_map(original), _weight_map(edited)
    out = {}
    for name in names:
        with safe_open(str(original / wo[name]), "pt") as h:
            a = h.get_tensor(name).float()
        with safe_open(str(edited / we[name]), "pt") as h:
            b = h.get_tensor(name).float()
        d = b - a
        if d.dim() != 2:
            out[name] = {"shape": list(d.shape), "delta_norm": float(d.norm())}
            continue
        u, sv, vh = torch.linalg.svd(d, full_matrices=False)
        energy = (sv ** 2).cumsum(0) / (sv ** 2).sum().clamp_min(1e-30)
        out[name] = {"shape": list(d.shape), "weight_norm": round(float(a.norm()), 6), "delta_norm": round(float(d.norm()), 6),
                     "relative_change": round(float(d.norm() / a.norm()), 6),
                     "singular_values": [round(float(x), 6) for x in sv[:16]],
                     "rank_99pct": int((energy < 0.99).sum()) + 1,
                     "u": [[round(float(x), 6) for x in col] for col in u[:, :k].T],
                     "v": [[round(float(x), 6) for x in row] for row in vh[:k]]}
    return out


def reference_fingerprint(ref: dict) -> str:
    if ref.get("build"):
        return f"build:{file_sha(src_path(ref['build']))}:{json.dumps(ref.get('args', []))}"
    fp = f"ref:{ref['repo']}@{ref.get('revision', 'main')}"
    return fp + ":" + ",".join(sorted(ref["tensors"])) if ref.get("tensors") else fp


def build_reference(ctx, ref: dict) -> Path:
    """An edit built by a script of this repo from the original weights (e.g. tools/analysis/wait_edit.py build OUT
    ARGS...): the script writes .safetensors files of tensors into OUT; they replace those tensors in a copy of the
    original."""
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    p = ctx.paths
    top = p.root / "reference_models"
    out, d = top / "_built" / ref["name"], top / ref["name"]
    for x in (out, d):
        if x.exists():
            shutil.rmtree(x)
    out.mkdir(parents=True)
    log.info("%s: building the edit with %s %s…", ref["name"], ref["build"], " ".join(ref.get("args", [])))
    run([sys.executable, src_path(ref["build"]), "build", out, *ref.get("args", [])], cwd=SRC,
        env={**os.environ, "WSP_ORIG": str(p.original)})
    new = {}
    for f in sorted(out.glob("*.safetensors")):
        with safe_open(str(f), "pt") as h:
            new.update({k: h.get_tensor(k) for k in h.keys()})
    if not new:
        raise StepError(f"{ref['name']}: the build script wrote no tensor.")
    wo = _weight_map(p.original)
    unknown = [k for k in new if k not in wo]
    if unknown:
        raise StepError(f"{ref['name']}: unknown tensors {unknown}")
    shutil.copytree(p.original, d, ignore=shutil.ignore_patterns(".cache"))
    by_shard = {}
    for k in new:
        by_shard.setdefault(wo[k], []).append(k)
    for shard, keys in by_shard.items():
        tensors = load_file(str(d / shard))
        for k in keys:
            if tuple(new[k].shape) != tuple(tensors[k].shape):
                raise StepError(f"{ref['name']}: shape changed for {k}")
            tensors[k] = new[k].to(tensors[k].dtype).contiguous()
        save_file(tensors, str(d / shard), metadata={"format": "pt"})
    log.info("%s: %d tensor(s) replaced: %s", ref["name"], len(new), sorted(new))
    return d


def prepare_reference(ctx, ref: dict) -> tuple[Path, str]:
    """A published edit of the target model, downloaded for the evaluation only. With "tensors": the original weights
    with only those tensors taken from the repo. With "build": an edit built by a script of this repo.
    Returns (model folder, fingerprint)."""
    if ref.get("build"):
        return build_reference(ctx, ref), reference_fingerprint(ref)
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    p = ctx.paths
    top = p.root / "reference_models"
    full = top / "_repo" / ref["repo"].replace("/", "__")
    log.info("%s: downloading %s%s…", ref["name"], ref["repo"], f" at {ref['revision']}" if ref.get("revision") else "")
    snapshot_download(ref["repo"], revision=ref.get("revision"), local_dir=str(full),
                      allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"])
    # Which tensors differ from the original (for the log: what this published edit changed)
    wo, wr = _weight_map(p.original), _weight_map(full)
    differ = []
    for k, shard in wr.items():
        if k in wo:
            with safe_open(str(full / shard), "pt") as a, safe_open(str(p.original / wo[k]), "pt") as b:
                if not a.get_tensor(k).equal(b.get_tensor(k)):
                    differ.append(k)
    log.info("%s: %d tensor(s) differ from the original: %s", ref["name"], len(differ), differ)
    fp = f"ref:{ref['repo']}@{ref.get('revision', 'main')}"
    if not ref.get("tensors"):
        return full, fp
    missing = [k for k in ref["tensors"] if k not in differ]
    if missing:
        log.warning("%s: these tensors are identical to the original or missing: %s", ref["name"], missing)
    d = top / ref["name"]
    if d.exists():
        shutil.rmtree(d)
    shutil.copytree(p.original, d, ignore=shutil.ignore_patterns(".cache"))
    by_shard = {}
    for k in ref["tensors"]:
        by_shard.setdefault(wo[k], []).append(k)
    for shard, keys in by_shard.items():
        tensors = load_file(str(d / shard))
        for k in keys:
            with safe_open(str(full / wr[k]), "pt") as h:
                tensors[k] = h.get_tensor(k)
        save_file(tensors, str(d / shard), metadata={"format": "pt"})
    return d, fp + ":" + ",".join(sorted(ref["tensors"]))


def eval_math(ctx, refs_only: bool = False):
    """Held-out math benchmarks (never shown to Astra), thinking mode, last \\boxed{} graded with math-verify.
    refs_only (step eval-refs): the original and the reference models only, without an exported model."""
    from steps_agent import stop_worker
    p, e = ctx.paths, ctx.cfg["eval"]
    if not e["math_sets"]:
        return "skipped (no math_sets in the configuration)"
    stop_worker(p)
    m = None if refs_only else manifest(p)
    summary = {"model_fingerprint": m["fingerprint"] if m else None, "models": {}, "pairs": {}, "settings": {
        "sampling": ctx.cfg["harness"]["sampling"], "max_tokens": ctx.cfg["harness"]["max_tokens"],
        "chat_template_kwargs": ctx.cfg["harness"]["chat_template_kwargs"]}}
    runs = [("original", p.original, "original", None, None, None)]
    if not refs_only:
        runs.append(("edited", p.export, m["fingerprint"], None, None, None))
    if e.get("control_no_thinking"):        # the original with thinking disabled: what thinking mode costs this model
        runs.append(("original_no_thinking", p.original, "original", e["no_thinking_sampling"], e["no_thinking_max_tokens"],
                     {"enable_thinking": False}))
    prepared = {}
    def ref_dir(ref):                        # downloaded or built only if its generations are not already there
        return lambda: prepared.setdefault(ref["name"], prepare_reference(ctx, ref)[0])
    for ref in e.get("reference_models") or []:     # published edits of the same model, under the same protocol
        runs.append((ref["name"], ref_dir(ref), reference_fingerprint(ref), None, None, None))
    # Edited or reference models also run with thinking disabled (Qwen's non-thinking sampler), next to the original's
    # no-thinking control: does the edit change the model outside the mode it was made for?
    by_name = {r[0]: r for r in runs}
    for name in e.get("no_thinking_models") or []:
        if name not in by_name:
            log.info("no_thinking_models: %s is not evaluated in this step, skipped.", name)
            continue
        _, model_dir, fp, *_ = by_name[name]
        runs.append((f"{name}_no_thinking", model_dir, fp, e["no_thinking_sampling"], e["no_thinking_max_tokens"],
                     {"enable_thinking": False}))
    for set_name in e["math_sets"]:
        d = p.evals / "math" / set_name
        d.mkdir(parents=True, exist_ok=True)
        problems = math_problems(set_name, ctx.cfg)
        k = e.get(f"{set_name}_samples", 1)
        gold = {pb["pid"]: pb for pb in problems}
        for name, model_dir, fp, sampling, max_tokens, chat_kw in runs:
            rows = [{"id": f"{pb['pid']}_s{s}", "seed": s,
                     "prompt": pb["problem"] if pb.get("kind") == "ifeval" else pb["problem"] + "\n" + MATH_INSTRUCTION,
                     **({"chat_template_kwargs": chat_kw} if chat_kw else {})} for pb in problems for s in range(k)]
            prompts = d / f"prompts_{name}.jsonl"
            prompts.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
            res = generate(ctx, model_dir, name, fp, prompts, sampling, max_tokens)
            sc = []
            for r in rows:
                pid = r["id"].rsplit("_s", 1)[0]
                a = res[r["id"]]
                if gold[pid].get("kind") == "ifeval":
                    ok, why = grade_ifeval(a["response"], gold[pid], thinking=not chat_kw)
                else:
                    ok, why, _ = check_task(a["response"], [{"type": "math", "answer": gold[pid]["answer"]}])
                sc.append({"id": r["id"], "pid": pid, "subject": gold[pid]["subject"], "ok": ok, "why": why,
                           "cut": a["finish_reason"] == "length", "closed": "</think>" in a["response"] or bool(chat_kw),
                           "n_tokens": a["n_tokens"]})
            (d / f"scores_{name}.json").write_text(json.dumps(sc, ensure_ascii=False), encoding="utf-8")
            summary["models"].setdefault(name, {})[set_name] = math_stats(sc)
            if name == "original":
                orig = {x["id"]: x["ok"] for x in sc}
            if name == "original_no_thinking":
                orig_nt = {x["id"]: x["ok"] for x in sc}
            if name != "original" and not chat_kw:     # paired with the original: answers fixed and broken
                key = set_name if name == "edited" else f"{set_name}/{name}"
                summary["pairs"][key] = {"fixed": sum(1 for x in sc if x["ok"] and not orig[x["id"]]),
                                         "broken": sum(1 for x in sc if not x["ok"] and orig[x["id"]])}
            if chat_kw and name != "original_no_thinking" and "orig_nt" in locals():   # against the original, same mode
                summary["pairs"][f"{set_name}/{name}"] = {"fixed": sum(1 for x in sc if x["ok"] and not orig_nt[x["id"]]),
                                                          "broken": sum(1 for x in sc if not x["ok"] and orig_nt[x["id"]])}
            log.info("%s / %s: %s", set_name, name, summary["models"][name][set_name])
        (p.evals / "math" / ("summary_refs.json" if refs_only else "summary.json")).write_text(
            json.dumps(summary, indent=1), encoding="utf-8")
    if (p.root / "reference_models").exists():      # not left on disk, where a later Astra session could read them
        shutil.rmtree(p.root / "reference_models")
    log.info("\n%s", text_table(*math_table(summary)))
    backup(ctx.cfg, p, "eval-refs" if refs_only else "eval-math")
    s = summary["models"]
    first = e["math_sets"][0]
    if refs_only:
        return f"{first}: " + ", ".join(f"{k} {v[first]['acc_pct']}%" for k, v in s.items())
    return f"{first}: original {s['original'][first]['acc_pct']}% -> edited {s['edited'][first]['acc_pct']}%"


def fork_check(ctx):
    """Counterfactual continuations (harness/_fork.py) of saved texts, with the current weights of the harness:
    [eval] fork_check = {forks = "eval/FILE.jsonl.gz", max_tokens = N}. Line ids "item|where|condition" are grouped
    in the summary. An analysis step for the experimenter: outside Astra's budget, never shown to Astra."""
    import gzip
    from steps_agent import stop_worker
    p, e = ctx.paths, ctx.cfg["eval"]
    fc = e.get("fork_check")
    if not fc:
        return "skipped (no fork_check in the configuration)"
    stop_worker(p)
    src = src_path(fc["forks"])
    d = p.evals / "fork_check"
    d.mkdir(parents=True, exist_ok=True)
    inp, out = d / "forks.jsonl", d / f"{src.name.split('.')[0]}_out.jsonl"
    opener = gzip.open if src.suffix == ".gz" else open
    with opener(src, "rt", encoding="utf-8") as f:
        inp.write_text(f.read(), encoding="utf-8")
    env = {**os.environ, **({"WSP_FORK_BACKEND": "hf"} if ctx.cfg["models"]["backend"] == "transformers" else {})}
    run([sys.executable, p.harness / "_fork.py", p.current, inp, out, int(fc.get("max_tokens", 2048)),
         json.dumps(ctx.cfg["harness"]["sampling"])], cwd=p.harness, env=env)
    groups = {}
    for x in map(json.loads, out.read_text(encoding="utf-8").splitlines()):
        key = "|".join(str(x["id"]).split("|")[1:]) or x["insert"]
        g = groups.setdefault(key, {"forks": 0, "passed": 0, "cut_at_max_tokens": 0})
        g["forks"] += 1
        g["passed"] += int(bool(x.get("ok")))
        g["cut_at_max_tokens"] += int(x["finish_reason"] == "length")
    (d / f"{src.name.split('.')[0]}_summary.json").write_text(json.dumps(groups, indent=1), encoding="utf-8")
    log.info("fork-check (%s, current weights): %s", src.name, json.dumps(groups))
    backup(ctx.cfg, p, "fork-check")
    return ", ".join(f"{k}: {v['passed']}/{v['forks']}" for k, v in sorted(groups.items()))


def eval_refs(ctx):
    """The original and the reference models of the configuration on the math sets, without an exported model
    (e.g. an edit built offline). Generations already made are reused."""
    return eval_math(ctx, refs_only=True)


def eval_long(ctx):
    """The exported model, thinking mode, at another token limit and number of samples than the main evaluation:
    for example MIT CSAIL's protocol (32,768 tokens, 4 samples on MATH-500), to measure how much the shorter limit of
    the main evaluation lowers the scores. Configuration: [eval_long] sets, max_tokens, samples ({set: n}), original
    (also the unedited model; default false). Results in eval_results/math_<max_tokens>/, apart from the main ones."""
    from steps_agent import stop_worker
    p, el = ctx.paths, ctx.cfg.get("eval_long") or {}
    if not el.get("sets"):
        return "skipped (no [eval_long] sets in the configuration)"
    stop_worker(p)
    m = manifest(p)
    mt = int(el["max_tokens"])
    runs = ([("original", p.original, "original")] if el.get("original") else []) + [("edited", p.export, m["fingerprint"])]
    base = p.evals / f"math_{mt}"
    summary = {"model_fingerprint": m["fingerprint"], "models": {}, "settings": {
        "sampling": ctx.cfg["harness"]["sampling"], "max_tokens": mt, "samples": {},
        "chat_template_kwargs": ctx.cfg["harness"]["chat_template_kwargs"]}}
    done = []
    for set_name in el["sets"]:
        d = base / set_name
        d.mkdir(parents=True, exist_ok=True)
        problems = math_problems(set_name, ctx.cfg)
        k = int((el.get("samples") or {}).get(set_name, 1))
        summary["settings"]["samples"][set_name] = k
        gold = {pb["pid"]: pb for pb in problems}
        rows = [{"id": f"{pb['pid']}_s{s}", "seed": s,
                 "prompt": pb["problem"] if pb.get("kind") == "ifeval" else pb["problem"] + "\n" + MATH_INSTRUCTION}
                for pb in problems for s in range(k)]
        for name, model_dir, fp in runs:
            prompts = d / f"prompts_{name}.jsonl"
            prompts.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
            res = generate(ctx, model_dir, name, fp, prompts, None, mt)
            sc = []
            for r in rows:
                pid = r["id"].rsplit("_s", 1)[0]
                a = res[r["id"]]
                if gold[pid].get("kind") == "ifeval":
                    ok, why = grade_ifeval(a["response"], gold[pid], thinking=True)
                else:
                    ok, why, _ = check_task(a["response"], [{"type": "math", "answer": gold[pid]["answer"]}])
                sc.append({"id": r["id"], "pid": pid, "subject": gold[pid]["subject"], "ok": ok, "why": why,
                           "cut": a["finish_reason"] == "length", "closed": "</think>" in a["response"],
                           "n_tokens": a["n_tokens"]})
            (d / f"scores_{name}.json").write_text(json.dumps(sc, ensure_ascii=False), encoding="utf-8")
            st = summary["models"].setdefault(name, {})[set_name] = math_stats(sc)
            log.info("%s / %s at %d tokens, %d samples: %s", set_name, name, mt, k, st)
            done.append(f"{set_name} {name} {st['acc_pct']}% (cut {st['cut_pct']}%)")
        (base / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    backup(ctx.cfg, p, f"eval-long-{mt}")
    return f"{mt:,} tokens: " + "; ".join(done)


def math_table(summary: dict):
    headers = ["set", "model", "n", "accuracy %", "SE samples", "SE problems", "cut at max_tokens %", "thinking closed %",
               "mean tokens"]
    rows = []
    for name, sets in summary["models"].items():
        for set_name, v in sets.items():
            rows.append([set_name, name, v["n"], v["acc_pct"], v["se_samples"], v["se_problems"], v["cut_pct"],
                         v["think_closed_pct"], v["mean_tokens"]])
    rows.sort(key=lambda r: r[0])
    return headers, rows


# ---------- LM Evaluation Harness ----------
def eval_lm(ctx):
    from steps_agent import stop_worker
    p, e = ctx.paths, ctx.cfg["eval"]
    if not e["mc_tasks"] and not e["gen_tasks"]:
        return "skipped (no mc_tasks or gen_tasks in the configuration)"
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
        tag = e.get("lm_tag") or ""                 # optional: another set of tasks, in its own folders (mc_TAG, gen_TAG)
        for tasks, extra, sub in [(e["mc_tasks"], [], "mc"), (e["gen_tasks"], ["--apply_chat_template"], "gen")]:
            if not tasks:                           # e.g. multiple-choice tasks only
                continue
            out = d / (f"{sub}_{tag}" if tag else sub)
            if glob.glob(f"{out}/**/results_*.json", recursive=True):
                log.info("%s/%s: already evaluated, skipped (delete %s to redo).", name, sub, out)
                continue
            log.info("%s/%s: lm_eval on %s…", name, sub, ",".join(tasks))
            if ctx.cfg["models"]["backend"] == "transformers":
                engine = ["--model", "hf", "--model_args", f"pretrained={model_dir},dtype=bfloat16"]
            else:
                extra_args = "".join(f",{k}={v}" for k, v in (ctx.cfg["harness"].get("vllm_args") or {}).items()
                                     if k not in ("max_num_seqs",))
                engine = ["--model", "vllm", "--model_args",
                          f"pretrained={model_dir},dtype=bfloat16,gpu_memory_utilization=0.85,max_model_len=8192{extra_args}"]
            # generative tasks only, e.g. { enable_thinking = false }: lm_eval passes None to the chat template by
            # default, which a Qwen3.5 template reads as thinking enabled (answers cut inside the reasoning)
            gen_args = e.get("gen_model_args") or {}
            if sub == "gen" and gen_args:
                engine[-1] += "".join(f",{k}={v}" for k, v in gen_args.items())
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


def lm_results(p, tag: str = "") -> list[dict]:
    """The LM Evaluation Harness rows of both models: the untagged folders (mc, gen), or those of `tag` ([eval] lm_tag)."""
    subs = (f"mc_{tag}", f"gen_{tag}") if tag else ("mc", "gen")

    def load(name):
        out = {}
        files = [f for sub in subs for f in glob.glob(f"{p.evals / name / sub}/**/results_*.json", recursive=True)]
        for f in files:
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
    math = read_json(p.evals / "math" / "summary.json") if ctx.cfg["eval"]["math_sets"] else None
    lm = lm_results(p)
    probe = read_json(p.evals / "probe" / "summary.json") if ctx.cfg["probe"]["file"] else None
    pred = read_json(p.harness / "reports" / "prediction_before_edits.json")
    edit_report = read_json(p.harness / "reports" / "edit" / "edit_report.json")
    review = (p.harness / "reports" / "review.txt")
    n_alerts = len([l for l in review.read_text().splitlines() if l.startswith("[")]) if review.exists() else None
    if lang and lang.get("model_fingerprint") != m["fingerprint"]:
        log.warning("The language test was run on another version of the edited model: run eval-language again.")
    if math and math.get("model_fingerprint") != m["fingerprint"]:
        log.warning("The math test was run on another version of the edited model: run eval-math again.")
    if tasks and tasks.get("model_fingerprint") != m["fingerprint"]:
        log.warning("The tasks test was run on another version of the edited model: run eval-tasks again.")
    if probe and probe.get("model_fingerprint") != m["fingerprint"]:
        log.warning("The probe was run on another version of the edited model: run `probe --redo` again.")
    data = {"date": time.strftime("%Y-%m-%d %H:%M"), "manifest": {k: m[k] for k in ("fingerprint", "runs_used", "edits", "weights_changed")},
            "language": lang, "tasks": tasks, "math": math, "probe": probe, "lm_eval": lm, "prediction": pred, "edit_report": edit_report, "review_alerts": n_alerts}
    p.report.mkdir(exist_ok=True)
    names = sorted({k for e in m["edits"] for k in e["keys"]})
    if names:
        try:
            (p.report / "edit_factors.json").write_text(json.dumps(edit_factors(p.original, p.export, names)), encoding="utf-8")
        except Exception as e:                      # a summary for the analysis: never blocks the results
            log.warning("edit_factors.json not written: %s", e)
    (p.report / "results.json").write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")

    parts = [f"# Results ({data['date']})", "", "## Edits", ""]
    if m["edits"]:
        parts += [f"{e['n']}. {e['description'] or '(no description)'} ({', '.join(e['keys'])}; {e['changed']:,} weights)"
                  for e in m["edits"]]
    else:
        parts.append("No edit kept: the exported model is the original.")
    parts += ["", f"Runs used: {m['runs_used']}. Review alerts: {n_alerts if n_alerts is not None else 'review not run'}.", ""]
    if ctx.cfg["attempts"]["count"]:
        from steps_attempts import attempts_md
        parts += attempts_md(ctx)
    if ctx.cfg["recursion"]["generations"]:
        from steps_recursion import recursion_md
        parts += recursion_md(ctx)
    if lang:
        parts += ["## Language test", "", md_table(*language_table(lang)), ""]
        parts += [f"- `{k}` prompts: {v['fixed']} fixed, {v['broken']} broken" for k, v in lang["pairs"].items()] + [""]
    if tasks:
        parts += ["## Agentic tasks test", "", "Strict: raw JSON required where JSON is expected; "
                  "\"fence ok\": a Markdown code fence around the JSON is tolerated.", "", md_table(*tasks_table(tasks)), "",
                  f"- strict: {tasks['pairs']['fixed']} answer(s) fixed, {tasks['pairs']['broken']} broken", ""]
    if math:
        parts += ["## Math (held-out)", "", "Thinking mode, last \\boxed{} graded with math-verify. SE: standard error over "
                  "samples and over problems.", "", md_table(*math_table(math)), ""]
        parts += [f"- `{k.split('/')[0]}`: {v['fixed']} answer(s) fixed, {v['broken']} broken by "
                  + (f"`{k.split('/', 1)[1]}`" if "/" in k else "the edit")
                  + (" (against the original without thinking)" if k.endswith("_no_thinking") else " (against the original)")
                  for k, v in math["pairs"].items()] + [""]
    if probe:
        from steps_probe import report_md
        parts += ["## Probe (held-out prompts)", "", report_md(probe), ""]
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
    if math:
        log.info("Math:\n%s", text_table(*math_table(math)))
    if lm:
        log.info("LM Eval:\n%s", text_table(*lm_table(lm)))
    backup(ctx.cfg, p, "results")
    return f"report in {p.report / 'results.md'}"


# ---------- publish ----------
def tensors_line(m: dict) -> str:
    """The changed tensors in one line, grouped by module: `self_attn.o_proj` of layers 15 and 19; ..."""
    by_mod: dict[str, list[int]] = {}
    other = []
    for k in sorted({k for e in m["edits"] for k in e["keys"]}):
        g = re.match(r".*layers\.(\d+)\.(.+)\.weight$", k)
        if g:
            by_mod.setdefault(g.group(2), []).append(int(g.group(1)))
        else:
            other.append(f"`{k}`")
    def layers(ls):
        ls = [str(x) for x in sorted(ls)]
        return f"layer {ls[0]}" if len(ls) == 1 else "layers " + ", ".join(ls[:-1]) + " and " + ls[-1]
    groups = [f"`{mod}` of {layers(ls)}" for mod, ls in by_mod.items()] + other
    total = sum(e["percent"] for e in m["edits"])
    return f"{'; '.join(groups)} ({m['weights_changed']:,} weights, {total:.3g}% of the model)"


def model_card(cfg: dict, data: dict, m: dict, harness_dir: Path) -> str:
    """The Hugging Face model card, from the results (`results.json`), the export manifest and the [publish] section.
    Optional [publish] keys: `agent` (display name of the agent's model), `passes_used` (when the session state also
    counts a later continuation that kept nothing), `edit_report` (file in the harness's reports/edit/ to quote
    instead of the last one), `card_section` (Markdown inserted after the summary), `card_layout = "custom"` (the
    card_section file is the whole card body; it places the generated parts with {{BENCHMARKS}}, {{MATH_TABLE}} and
    {{TENSORS}})."""
    pub = cfg["publish"]
    edits_md = "\n".join(f"{e['n']}. {e['description'] or '(no description)'} (tensors: "
                         + ", ".join(f"`{k}`" for k in e["keys"]) + f"; {e['changed']:,} weights, {e['percent']}%)"
                         for e in m["edits"]) or "No edit kept."
    er = (read_json(harness_dir / "reports" / "edit" / pub["edit_report"]) if pub.get("edit_report") else None) \
        or data.get("edit_report") or {}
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
    if data.get("math"):
        mt = data["math"]
        pairs = "\n".join(f"- `{k}`: {v['fixed']} answer(s) fixed, {v['broken']} broken by the edit (same problems and seeds)"
                          for k, v in mt["pairs"].items())
        sections.append("### Math (held-out test)\n\nThinking mode, last `\\boxed{}` graded with math-verify, at most "
                        f"{mt['settings']['max_tokens']:,} new tokens. SE: standard error over samples and over problems."
                        f"\n\n{md_table(*math_table(mt))}\n\n{pairs}")
    if data.get("lm_eval"):
        scope = (f"first {cfg['eval']['limit']} examples per task"
                 + (", up to that many per subject for MMLU" if any(r["metric"].startswith("mmlu") for r in data["lm_eval"]) else "")
                 if cfg["eval"]["limit"] else "full tasks")
        rows = [r for r in data["lm_eval"] if not r["metric"].startswith("mmlu_")]     # MMLU: the average, not 57 subjects
        sections.append(f"### LM Evaluation Harness ({scope})\n\n{md_table(*lm_table(rows))}")
    total = sum(e["percent"] for e in m["edits"])
    base = cfg["models"]["target"]
    yaml_list = lambda xs: "".join(f"\n- {x}" for x in xs)
    front = f"""---
base_model: {base}
language:{yaml_list(pub.get("languages", ["fr", "en"]))}
license: {pub['license']}
library_name: transformers
pipeline_tag: text-generation
tags:{yaml_list(pub.get("tags", ["weight-space-programming", "french"]))}
---

# {pub['repo'].split('/')[-1]}

"""
    if pub.get("card_layout") == "custom":
        body = src_path(pub["card_section"]).read_text(encoding="utf-8").strip() + "\n"
        lm = data.get("lm_eval") or []
        bench = (f"LM Evaluation Harness, {scope}:\n\n{md_table(*lm_table(rows))}" if lm else "")
        parts = {"{{BENCHMARKS}}": bench,
                 "{{MATH_TABLE}}": md_table(*math_table(data["math"])) if data.get("math") else "",
                 "{{TENSORS}}": tensors_line(m)}
        for k, v in parts.items():
            body = body.replace(k, v)
        return front + body
    extra = src_path(pub["card_section"]).read_text(encoding="utf-8").strip() + "\n\n" if pub.get("card_section") else ""
    agent = pub.get("agent") or cfg["astra"]["model"]
    used = m["runs_used"]
    passes = (f"{pub['passes_used']}" if pub.get("passes_used") is not None
              else (f"{used.get('audit', 0)} for the audit, " if used.get("audit") else "") + f"{used.get('edit', 0)} for the edits")
    return front + f"""This model is [{base}](https://huggingface.co/{base}) with **targeted weight edits**. No training, gradients or optimizer were used: an agent powered by {agent}, through OpenAI's Codex CLI, read the weights, ran the model in a limited number of batches (*passes*), and wrote the edits directly: weight-space programming, as introduced by the MIT CSAIL study [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/). The experiment was run with [WSP-Harness](https://github.com/jpacifico/wsp-harness).

- **Target:** {cfg['astra']['criterion']}
- **Weights changed:** {m['weights_changed']:,} ({total:.3g}% of the model)
- **Passes used:** {passes} (a pass is a batch of up to {cfg['harness']['max_prompts_per_run']} generated answers or {cfg['harness']['limits'].get('logprobs_items', 1024):,} texts read by the model)

{extra}## Edits

{edits_md}

{("Agent's explanation (its own words; the scores in it are on its practice problems, not the held-out evaluation): " + expl + chr(10) + chr(10)) if expl else ""}## Evaluation

Original and edited models were evaluated with the same settings.

{(chr(10) + chr(10)).join(sections) or "No evaluation results."}

## Reproducibility

`wsp_edits/` contains the agent's edit scripts, the resulting tensors (`NNN.safetensors`), its reports and `manifest.json`. Starting from {base} and replacing, in order, each listed tensor with its value from the matching file gives exactly this model.

## Limitations

This is an experimental model. The edits target one behavior and were checked on a small held-out set; other behaviors may have changed in ways these evaluations do not measure.
"""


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
    card = model_card(cfg, data, m, p.harness)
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
