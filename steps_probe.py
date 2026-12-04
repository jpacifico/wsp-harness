"""Step `probe`: scripted measurements on held-out prompts, without any agent.

Before an agent session it measures a candidate defect or a missing behaviour on the original model (how often, in
which conditions). After a session it runs the same prompts on the exported model and compares. The prompts are never
shown to the agent.

The probe file ([probe] file in the configuration) is a JSON object:
  "items": [{"id", "category", "prompt" | "messages", "system" (optional), "profile" (optional),
             "measures": {"name": {"part": "all" | "answer" | "reasoning", "checks": [...], "missing": "fail" | "skip"}}}]
  "forks" (optional): continuations of saved answers after an imposed text (harness/_fork.py)
  "branches" (optional): where saved answers hesitate at a given place, and which blocks decide (harness/_branches.py)

A measure is a list of checks (harness/_checks.py) applied to a part of the answer: the whole text, the final answer
(after the last </think>) or the reasoning (before it). Its verdict is passed, failed or undetermined:
- a "language" check is undetermined when the part is missing or too short to tell;
- the other checks fail on a missing part, unless the measure says "missing": "skip".
Rates are computed over the determined verdicts, and the number of undetermined ones is reported.

A profile ([probe.profiles.NAME]) gives other generation settings to the items that name it: sampling, max_tokens,
chat_template_kwargs. Items without a profile use the settings of [harness].
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from common import SRC, StepError, backup, log, run, src_path

sys.path.insert(0, str(SRC / "harness"))
from _checks import CheckError, check_task, generation_rows  # noqa: E402

PARTS = ("all", "answer", "reasoning")
CHECK_TYPES = {"json", "tool_call", "one_of", "regex", "contains", "max_words", "bullets", "language", "math"}


# ---------- the probe file ----------
def load_probe(cfg: dict) -> dict:
    pr = cfg["probe"]
    path = src_path(pr["file"])
    if not path.exists():
        if not pr["builder"]:
            raise StepError(f"Probe file not found: {path}")
        log.info("Building the probe file with %s…", pr["builder"])
        run([sys.executable, src_path(pr["builder"])], echo=True)
    probe = json.loads(path.read_text(encoding="utf-8"))
    validate_probe(probe, pr["profiles"])
    return probe


def validate_probe(probe: dict, profiles: dict) -> None:
    seen = set()
    for it in probe.get("items") or []:
        iid = it.get("id")
        if not iid or iid in seen:
            raise StepError(f"Probe item without an id, or with a duplicate id: {str(it)[:100]}")
        seen.add(iid)
        if not it.get("category"):
            raise StepError(f"{iid}: no category.")
        if ("prompt" in it) == ("messages" in it):
            raise StepError(f"{iid}: give either \"prompt\" or \"messages\".")
        if it.get("profile") and it["profile"] not in profiles:
            raise StepError(f"{iid}: unknown profile \"{it['profile']}\" (declare it under [probe.profiles]).")
        if not it.get("measures"):
            raise StepError(f"{iid}: no measures.")
        for name, m in it["measures"].items():
            if m.get("part", "all") not in PARTS or m.get("missing", "fail") not in ("fail", "skip"):
                raise StepError(f"{iid}, measure {name}: \"part\" is one of {PARTS}, \"missing\" is \"fail\" or \"skip\".")
            if not m.get("checks") or any(c.get("type") not in CHECK_TYPES for c in m["checks"]):
                raise StepError(f"{iid}, measure {name}: \"checks\" must be a non-empty list of known checks.")
    if not seen:
        raise StepError("The probe file has no items.")
    cats = {it["category"] for it in probe["items"]}
    for kind in ("forks", "branches"):
        for spec in probe.get(kind) or []:
            if not spec.get("name") or spec.get("category") not in cats:
                raise StepError(f"{kind}: each entry needs a name and an existing category ({str(spec)[:100]}).")
            if spec.get("at", spec.get("region")) not in ("start", "answer"):
                raise StepError(f"{kind} {spec['name']}: the place is \"start\" or \"answer\".")


# ---------- parts of an answer ----------
def split_parts(response: str, thinking: bool) -> tuple[str | None, str | None]:
    """(reasoning, final answer). None for a part that does not exist: no final answer when the reasoning was never
    closed, no reasoning when the generation did not start in a reasoning block."""
    if "</think>" in response:
        reasoning, answer = response.rsplit("</think>", 1)
        return reasoning.replace("<think>", "", 1), answer
    if thinking or response.lstrip().startswith("<think>"):
        return response.replace("<think>", "", 1), None
    return None, response


def answer_start(response: str) -> int | None:
    """Character position of the final answer in a saved response (just after the last </think>)."""
    i = response.rfind("</think>")
    return None if i < 0 else i + len("</think>")


# ---------- language of a text ----------
def make_language_reader():
    """read(text) -> ({language: words}, CJK characters). Same rules as the "language" check of harness/_checks.py
    (sentences of 5 words or more, without code or URLs), with LaTeX commands removed and a fallback for short texts."""
    from lingua import Language, LanguageDetectorBuilder
    det = LanguageDetectorBuilder.from_languages(
        Language.FRENCH, Language.ENGLISH, Language.SPANISH, Language.GERMAN, Language.ITALIAN,
        Language.PORTUGUESE, Language.CHINESE, Language.JAPANESE, Language.RUSSIAN).build()
    cjk = re.compile(r"[぀-ヿ㐀-鿿가-힯]")
    word = re.compile(r"[^\W\d_]+")

    def read(text: str):
        t = re.sub(r"```.*?(```|$)", " ", text, flags=re.S)
        t = re.sub(r"`[^`]*`|https?://\S+|\\[a-zA-Z]+", " ", t)
        words: Counter = Counter()
        for seg in re.split(r"(?<=[.!?:;])\s+|\n+", t):
            n = len(word.findall(seg))
            if n < 5:
                continue
            got = det.detect_language_of(seg)
            if got is not None:
                words[got.name.lower()] += n
        if not words:                                  # no sentence of 5 words: the whole text, if it has 3 words
            n = len(word.findall(t))
            got = det.detect_language_of(t) if n >= 3 else None
            if got is not None:
                words[got.name.lower()] += n
        return dict(words), len(cjk.findall(t))
    return read


LANG_NAMES = {"fr": "french", "en": "english"}


def language_verdict(read, text: str | None, lang: str) -> bool | None:
    """True if at least 90% of the words are in the language and there are fewer than 5 CJK characters
    (the rule of the "language" check); None if there is no text or not enough of it to tell."""
    if text is None or not text.strip():
        return None
    words, n_cjk = read(text)
    if n_cjk >= 5:
        return False
    total = sum(words.values())
    if not total:
        return None
    return words.get(LANG_NAMES[lang], 0) / total >= 0.9


def dominant_language(read, text: str | None) -> str | None:
    if text is None or not text.strip():
        return None
    words, n_cjk = read(text)
    total = sum(words.values())
    if n_cjk >= 5 and n_cjk > total:
        return "cjk"
    return max(words, key=words.get) if total else None


# ---------- grading ----------
def grade(measure: dict, response: str, thinking: bool, read) -> bool | None:
    reasoning, answer = split_parts(response, thinking)
    text = {"all": response, "answer": answer, "reasoning": reasoning}[measure.get("part", "all")]
    missing = text is None or not text.strip()
    verdict: bool | None = True
    for c in measure["checks"]:
        if c["type"] == "language":
            v = language_verdict(read, text, c["lang"])
        elif missing:
            v = None if measure.get("missing") == "skip" else False
        else:
            v = check_task(text, [c])[0]
        if v is False:
            return False
        if v is None:
            verdict = None
    return verdict


def rate(by_item: dict[str, list[bool]]) -> dict:
    """Pass rate over determined verdicts, with its standard error over items (several samples of an item are not
    independent)."""
    means = [sum(v) / len(v) for v in by_item.values() if v]
    n = sum(len(v) for v in by_item.values())
    if not means:
        return {"n": 0, "pct": None, "se": None}
    p = sum(sum(v) for v in by_item.values()) / n
    if len(means) > 1 and any(len(v) > 1 for v in by_item.values()):
        m = sum(means) / len(means)
        se = math.sqrt(sum((x - m) ** 2 for x in means) / (len(means) - 1) / len(means))
    else:
        se = math.sqrt(p * (1 - p) / n)
    return {"n": n, "pct": round(100 * p, 1), "se": round(100 * se, 1)}


def summarize(items: dict, scores: dict) -> dict:
    """scores: {row id: {"item", "measures": {name: verdict}, "cut", "closed", "n_tokens", "languages"}} of one model."""
    out = {}
    by_cat = defaultdict(list)
    for rid, s in scores.items():
        by_cat[items[s["item"]]["category"]].append(s)
    for cat, rows in by_cat.items():
        names = list(dict.fromkeys(n for s in rows for n in s["measures"]))
        measures = {}
        for name in names:
            by_item = defaultdict(list)
            und = 0
            for s in rows:
                v = s["measures"].get(name)
                if v is None:
                    und += name in s["measures"]
                else:
                    by_item[s["item"]].append(v)
            measures[name] = {**rate(by_item), "undetermined": und}
        langs = {part: dict(Counter(s["languages"][part] or "none" for s in rows).most_common())
                 for part in ("reasoning", "answer")}
        out[cat] = {"n": len(rows), "cut_pct": round(100 * sum(s["cut"] for s in rows) / len(rows), 1),
                    "reasoning_closed_pct": round(100 * sum(s["closed"] for s in rows) / len(rows), 1),
                    "mean_tokens": round(sum(s["n_tokens"] for s in rows) / len(rows)),
                    "measures": measures, "languages": langs}
    return out


def pairs(items: dict, a: dict, b: dict) -> dict:
    """Per category and measure: verdicts fixed and broken from model a to model b (determined in both)."""
    out: dict = defaultdict(lambda: defaultdict(lambda: {"fixed": 0, "broken": 0}))
    for rid, sa in a.items():
        cat = items[sa["item"]]["category"]
        for name, va in sa["measures"].items():
            vb = b.get(rid, {}).get("measures", {}).get(name)
            if va is None or vb is None:
                continue
            out[cat][name]["fixed"] += (not va) and vb
            out[cat][name]["broken"] += va and (not vb)
    return {c: dict(m) for c, m in out.items()}


# ---------- generation ----------
def profile_settings(cfg: dict, name: str | None) -> dict:
    h, pr = cfg["harness"], cfg["probe"]
    prof = pr["profiles"].get(name, {}) if name else {}
    kw = {**h["chat_template_kwargs"], **prof.get("chat_template_kwargs", {})}
    thinking = bool(kw["enable_thinking"]) if "enable_thinking" in kw else bool(prof.get("thinking", pr["thinking"]))
    return {"sampling": prof.get("sampling") or h["sampling"], "max_tokens": prof.get("max_tokens") or h["max_tokens"],
            "chat_template_kwargs": prof.get("chat_template_kwargs") or {}, "thinking": thinking}


def run_model(ctx, probe: dict, name: str, model_dir, fingerprint: str, read) -> dict:
    from steps_eval import generate
    cfg, d = ctx.cfg, ctx.paths.evals / "probe"
    items = {it["id"]: it for it in probe["items"]}
    scores = {}
    for prof in sorted({it.get("profile") or "" for it in probe["items"]}):
        st = profile_settings(cfg, prof or None)
        group = [it for it in probe["items"] if (it.get("profile") or "") == prof]
        rows = generation_rows(group, cfg["probe"]["samples"])
        if st["chat_template_kwargs"]:
            rows = [{**r, "chat_template_kwargs": st["chat_template_kwargs"]} for r in rows]
        sub = d / (prof or "default")
        sub.mkdir(parents=True, exist_ok=True)
        prompts = sub / "prompts.jsonl"
        prompts.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
        res = generate(ctx, model_dir, name, fingerprint, prompts, st["sampling"], st["max_tokens"])
        for r in rows:
            a = res[r["id"]]
            it = items[r["id"].rsplit("_s", 1)[0]]
            reasoning, answer = split_parts(a["response"], st["thinking"])
            scores[r["id"]] = {
                "item": it["id"], "cut": a["finish_reason"] == "length", "n_tokens": a["n_tokens"],
                "closed": "</think>" in a["response"] or not st["thinking"],
                "measures": {n: grade(m, a["response"], st["thinking"], read) for n, m in it["measures"].items()},
                "languages": {"reasoning": dominant_language(read, reasoning), "answer": dominant_language(read, answer)},
                "response": a["response"]}
    return scores


# ---------- forks and branches on saved answers of the original ----------
def select_rows(spec: dict, items: dict, scores: dict, place: str) -> list[tuple[str, dict]]:
    """Rows of the spec's category (sample 0), filtered by a verdict if "where" is given, in id order."""
    where = spec.get("where")
    out = []
    for rid in sorted(scores):
        s = scores[rid]
        if items[s["item"]]["category"] != spec["category"] or not rid.endswith("_s0"):
            continue
        if where and s["measures"].get(where["measure"]) is not where["is"]:
            continue
        if place == "answer" and answer_start(s["response"]) is None:
            continue
        out.append((rid, s))
    return out[:int(spec.get("limit", 64))]


def prompt_fields(it: dict, st: dict) -> dict:
    f = {"messages": it["messages"]} if "messages" in it else {"prompt": it["prompt"]}
    if it.get("system") and "prompt" in f:
        f["system"] = it["system"]
    if st["chat_template_kwargs"]:
        f["chat_template_kwargs"] = st["chat_template_kwargs"]
    return f


def run_forks(ctx, probe: dict, scores: dict, read) -> dict:
    cfg, p = ctx.cfg, ctx.paths
    items = {it["id"]: it for it in probe["items"]}
    d = p.evals / "probe" / "forks"
    d.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, **({"WSP_FORK_BACKEND": "hf"} if cfg["models"]["backend"] == "transformers" else {})}
    out = {}
    for spec in probe.get("forks") or []:
        chosen = select_rows(spec, items, scores, spec["at"])
        if not chosen:
            log.info("Fork %s: no saved answer matches, skipped.", spec["name"])
            continue
        st = profile_settings(cfg, items[chosen[0][1]["item"]].get("profile"))
        rows = []
        for rid, s in chosen:
            at = 0 if spec["at"] == "start" else answer_start(s["response"])
            for label, text in spec["inserts"].items():
                rows.append({"id": f"{rid}|{label}", "response": s["response"], "at_char": at, "insert": text,
                             "seed": int(spec.get("seed", 1)), **prompt_fields(items[s["item"]], st)})
        inp, res_file = d / f"{spec['name']}.jsonl", d / f"{spec['name']}_out.jsonl"
        inp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
        log.info("Fork %s: %d saved answers x %d inserts…", spec["name"], len(chosen), len(spec["inserts"]))
        run([sys.executable, p.harness / "_fork.py", p.original, inp, res_file, int(spec.get("max_tokens") or st["max_tokens"]),
             json.dumps(st["sampling"])], cwd=p.harness, env=env)
        res = {r["id"]: r for r in map(json.loads, res_file.read_text(encoding="utf-8").splitlines())}
        verdicts: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        cut = Counter()
        for r in rows:
            o = res[r["id"]]
            rid, label = r["id"].rsplit("|", 1)
            full = r["response"][:r["at_char"]] + r["insert"] + o["continuation"]
            it = items[scores[rid]["item"]]
            cut[label] += o["finish_reason"] == "length"
            for n, m in it["measures"].items():
                v = grade(m, full, st["thinking"], read)
                if v is not None:
                    verdicts[label][n][it["id"]].append(v)
        out[spec["name"]] = {"category": spec["category"], "where": spec.get("where"), "at": spec["at"], "answers": len(chosen),
                             "inserts": {label: {"text": spec["inserts"][label], "cut": cut[label],
                                                 "measures": {n: rate(v) for n, v in verdicts[label].items()}}
                                         for label in spec["inserts"]}}
    return out


def run_branches(ctx, probe: dict, scores: dict) -> dict:
    cfg, p = ctx.cfg, ctx.paths
    items = {it["id"]: it for it in probe["items"]}
    d = p.evals / "probe" / "branches"
    d.mkdir(parents=True, exist_ok=True)
    lim = cfg["harness"]["limits"]
    out = {}
    for spec in probe.get("branches") or []:
        chosen = select_rows({**spec, "limit": min(int(spec.get("limit", 48)), lim["branches_texts"])}, items, scores,
                             spec["region"])
        if not chosen:
            log.info("Branches %s: no saved answer matches, skipped.", spec["name"])
            continue
        st = profile_settings(cfg, items[chosen[0][1]["item"]].get("profile"))
        chars = int(spec.get("chars", 60))
        rows = []
        for rid, s in chosen:
            a = 0 if spec["region"] == "start" else answer_start(s["response"])
            # the text after the region does not change what the model predicts inside it: left out
            rows.append({"id": rid, "response": s["response"][:a + chars], "from_char": a, "to_char": a + chars,
                         **prompt_fields(items[s["item"]], st)})
        inp = d / f"{spec['name']}.jsonl"
        inp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
        log.info("Branches %s: %d saved answers, first %d characters of the %s…", spec["name"], len(chosen), chars,
                 "response" if spec["region"] == "start" else "final answer")
        run([sys.executable, p.harness / "_branches.py", p.original, inp, d / f"{spec['name']}.json", d / f"{spec['name']}.pt",
             "1.0", int(spec.get("points", 16)), "5", lim["branches_max_length"], "[]"], cwd=p.harness)
        s = json.loads((d / f"{spec['name']}.json").read_text(encoding="utf-8"))["summary"]
        out[spec["name"]] = {"category": spec["category"], "where": spec.get("where"), "region": spec["region"],
                             "chars": chars, "answers": len(chosen), "points": s["points"], "pairs": s["pairs"][:8],
                             "blocks_all_points": s["blocks_all_points"]}
    return out


# ---------- tables ----------
def fmt(r: dict | None) -> list:
    return ["", "", ""] if not r or r["pct"] is None else [r["n"], r["pct"], r["se"]]


def tables(summary: dict) -> list[tuple[str, list[str], list[list]]]:
    o, e = summary["models"]["original"], summary["models"].get("edited")
    gen = [[c, v["n"], v["cut_pct"], v["reasoning_closed_pct"], v["mean_tokens"]]
           + ([e[c]["cut_pct"], e[c]["reasoning_closed_pct"], e[c]["mean_tokens"]] if e else []) for c, v in o.items()]
    gh = ["category", "answers", "cut at the limit %", "reasoning closed %", "mean tokens"] + (
        ["edited: cut %", "edited: closed %", "edited: tokens"] if e else [])
    rows = []
    for c, v in o.items():
        for n, r in v["measures"].items():
            row = [c, n, *fmt(r), r["undetermined"]]
            if e:
                pr = summary["pairs"].get(c, {}).get(n, {})
                row += [*fmt(e[c]["measures"].get(n))[1:], pr.get("fixed", ""), pr.get("broken", "")]
            rows.append(row)
    mh = ["category", "measure", "n", "original %", "±", "undetermined"] + (["edited %", "±", "fixed", "broken"] if e else [])
    share = lambda d: ", ".join(f"{k} {round(100 * n / sum(d.values()))}%" for k, n in d.items())
    langs = [[c, part, share(v["languages"][part])] + ([share(e[c]["languages"][part])] if e else [])
             for c, v in o.items() for part in ("reasoning", "answer")
             if set(v["languages"][part]) - {"none"}]
    out = [("Generations", gh, gen), ("Measures", mh, rows)]
    if langs:
        out.append(("Dominant language of each part (\"none\": no such part, or too short to tell)",
                    ["category", "part", "original"] + (["edited"] if e else []), langs))
    forks = [[name, f"{f['category']}, {f['where']['measure']} is {f['where']['is']}" if f.get("where") else f["category"],
              f["at"], label, json.dumps(ins["text"], ensure_ascii=False), n, *fmt(r), ins["cut"]]
             for name, f in (summary.get("forks") or {}).items() for label, ins in f["inserts"].items()
             for n, r in ins["measures"].items()]
    if forks:
        out.append(("Forks of the original's saved answers", ["fork", "answers taken from", "at", "insert", "text", "measure",
                                                               "n", "%", "±", "cut"], forks))
    return out


def branches_text(summary: dict) -> list[str]:
    lines = []
    for name, b in (summary.get("branches") or {}).items():
        where = f", {b['where']['measure']} is {b['where']['is']}" if b.get("where") else ""
        lines += [f"**{name}** ({b['category']}{where}; first {b['chars']} characters of the "
                  f"{'response' if b['region'] == 'start' else 'final answer'}; {b['answers']} answers, {b['points']} points)", "",
                  "- most frequent choices (taken / strongest competitor): "
                  + "; ".join(f"{json.dumps(x['taken'], ensure_ascii=False)} / {json.dumps(x['competitor'], ensure_ascii=False)} "
                              f"x{x['count']}" for x in b["pairs"]),
                  "- blocks with the largest mean term in the gap: "
                  + "; ".join(f"{x['block']} {x['mean']:+.2f} (±{x['se']:.2f})" for x in b["blocks_all_points"]), ""]
    return lines


def report_md(summary: dict) -> str:
    from steps_eval import md_table
    parts = []
    for title, headers, rows in tables(summary):
        parts += [f"### {title}", "", md_table(headers, rows), ""]
    br = branches_text(summary)
    if br:
        parts += ["### Where the saved answers hesitate", ""] + br
    return "\n".join(parts)


# ---------- the step ----------
def probe(ctx):
    """Named measures on held-out prompts: the original model, and the exported model when there is one."""
    from steps_agent import stop_worker
    from steps_eval import text_table
    p, cfg = ctx.paths, ctx.cfg
    if not cfg["probe"]["file"]:
        return "skipped (no [probe] file in the configuration)"
    if not (p.harness / "_gen.py").exists() or not (p.original / "config.json").exists():
        raise StepError("The harness is not installed: run `python pipeline.py download setup` first.")
    spec = load_probe(cfg)
    try:
        for it in spec["items"]:
            for m in it["measures"].values():          # malformed checks are refused before any generation
                check_task("x", [c for c in m["checks"] if c["type"] != "language"])
    except (CheckError, KeyError, re.error) as e:
        raise StepError(f"Malformed check in the probe file: {e}")
    stop_worker(p)
    read = make_language_reader()
    items = {it["id"]: it for it in spec["items"]}
    d = p.evals / "probe"
    d.mkdir(parents=True, exist_ok=True)
    scores = {"original": run_model(ctx, spec, "original", p.original, "original", read)}
    summary = {"file": cfg["probe"]["file"], "samples": cfg["probe"]["samples"], "model_fingerprint": "original",
               "models": {"original": summarize(items, scores["original"])}, "pairs": {}}
    mf = p.export / "wsp_edits" / "manifest.json"
    if mf.exists() and json.loads(mf.read_text(encoding="utf-8"))["fingerprint"] != "original":
        fp = json.loads(mf.read_text(encoding="utf-8"))["fingerprint"]
        scores["edited"] = run_model(ctx, spec, "edited", p.export, fp, read)
        summary["models"]["edited"] = summarize(items, scores["edited"])
        summary["pairs"] = pairs(items, scores["original"], scores["edited"])
        summary["model_fingerprint"] = fp

    def save():
        (d / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
        (d / "scores.json").write_text(json.dumps(scores, ensure_ascii=False), encoding="utf-8")
        p.report.mkdir(exist_ok=True)
        (p.report / "probe.md").write_text(f"# Probe: {cfg['probe']['file']}\n\n" + report_md(summary), encoding="utf-8")
    save()
    backup(cfg, p, "probe")
    # Forks and branches use the original's saved answers: the measures above are already saved if one of them fails
    if spec.get("forks"):
        summary["forks"] = run_forks(ctx, spec, scores["original"], read)
        save()
    if spec.get("branches"):
        summary["branches"] = run_branches(ctx, spec, scores["original"])
        save()
    for title, headers, rows in tables(summary):
        log.info("%s\n%s", title, text_table(headers, rows))
    for line in branches_text(summary):
        if line:
            log.info(line)
    if spec.get("forks") or spec.get("branches"):
        backup(cfg, p, "probe")
    models = " and edited" if "edited" in scores else ""
    return f"{len(spec['items'])} prompts on the original{models}: report in {p.report / 'probe.md'}"
