"""Automatic checks of short pipeline answers (JSON, tool calls, labels, formats, languages).

Shared by the pipeline (held-out evaluation) and the harness (`wsp score`), so that Astra's practice scores and the
final evaluation use exactly the same rules. Astra may read this file.

An item: {"id": "...", "prompt": "..." | "messages": [...], "system": "..." (optional), "checks": [...]}.
An item can carry "chat_template_kwargs": {...} (optional): options of the chat template for this item only, on top of
the harness's own, for example {"enable_thinking": false} for an item to be answered with thinking disabled in a
harness set up with thinking enabled. The other generation settings (sampling, length limit) are not changed.
All the checks of an item must pass. Check types:
  {"type": "json", "keys": [...], "list_len": {"key": n}, "array_len": n}   valid JSON (object keys, list lengths)
  {"type": "tool_call", "tool": "name", "args": {"arg": "expected substring" | null}}
        a JSON object {"tool": "name", "arguments": {...}}; null = the argument must be present
  {"type": "one_of", "values": [...]}        the whole answer is one of the values (case, quotes, final dot ignored)
  {"type": "regex", "pattern": "..."}        the whole answer matches the pattern
  {"type": "contains", "values": [...]}      every value appears (case ignored)
  {"type": "max_words", "value": n}
  {"type": "bullets", "count": n}            only bullet lines, exactly n of them
  {"type": "language", "lang": "fr" | "en"}  at least 90% of the words in that language
  {"type": "math", "answer": "..."}          the last \\boxed{...} of the answer equals the reference answer
                                             (compared with math-verify, as in the MATH-500 evaluation)
        "decimal_comma": true (optional), for a prompt in a language that writes numbers with a decimal comma and
        spaces between groups of thousands (French, and most European languages): an answer such as 26,00 or 70 000
        is also accepted when it equals the reference number once written 26.00 or 70000. Without it, math-verify
        reads 26,00 as the two numbers 26 and 0, as LaTeX answers require (a list, a pair of coordinates).
The strict verdict also requires raw JSON, without a Markdown code fence, where JSON is expected.
Any check can carry "part": "answer" (only the final answer, after the last </think>; a response whose reasoning was
never closed has no final answer and fails), "reasoning" (only the text before it) or "all" (the default).
"""
from __future__ import annotations

import json
import re


class CheckError(ValueError):
    pass


# Instruction appended to math problems, as in the Qwen / MIT evaluation protocol
MATH_INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."


def last_boxed(text: str) -> str | None:
    """Content of the last \\boxed{...} (or \\fbox{...}) of a text, with balanced braces; None if there is none."""
    i = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1:k].strip()
    return None


def math_equal(pred: str, gold: str) -> bool:
    """math-verify comparison of two answers (LaTeX or plain); exact string match if math-verify cannot parse."""
    from math_verify import parse, verify
    try:
        g, p = parse("\\boxed{" + gold + "}"), parse("\\boxed{" + pred + "}")
        if g and p:
            return bool(verify(g, p))
    except Exception:
        pass
    return pred.replace(" ", "") == gold.replace(" ", "")


# A space between groups of thousands, as LaTeX or plain text writes it: 70 000, 70\,000, 70~000, 70\ 000
_GROUP_SPACE = re.compile(r"(?<=\d)(?:[ \u00a0\u2009\u202f~]|\\[, ;:])(?=\d{3}(?!\d))")
_DECIMAL_COMMA = re.compile(r"(?<=\d)(?:,|\{,\})(?=\d)")
_PLAIN_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def decimal_comma_form(pred: str) -> str | None:
    """An answer written with a decimal comma and spaces between groups of thousands (26,00; 70 000; 1 234,5),
    rewritten with a decimal point and no separator (26.00; 70000; 1234.5). None if nothing changes, or if the answer
    holds more than one comma between digits (1,2,3 is a list, 1,000,000 uses commas for the thousands)."""
    if len(_DECIMAL_COMMA.findall(pred)) > 1:
        return None
    new = _DECIMAL_COMMA.sub(".", _GROUP_SPACE.sub("", pred))
    return new if new != pred else None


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


def make_language_checker():
    """check(text, lang) -> (share of words in lang, CJK characters, verdict). Needs the lingua package."""
    from lingua import Language, LanguageDetectorBuilder
    det = LanguageDetectorBuilder.from_languages(
        Language.FRENCH, Language.ENGLISH, Language.SPANISH, Language.GERMAN, Language.ITALIAN,
        Language.PORTUGUESE, Language.CHINESE, Language.JAPANESE, Language.RUSSIAN).build()
    target = {"fr": Language.FRENCH, "en": Language.ENGLISH}
    cjk = re.compile(r"[぀-ヿ㐀-鿿가-힯]")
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


def check_task(response: str, checks: list[dict], lang_check=None) -> tuple[bool, str, bool]:
    """Returns (passed, first failure, passed strictly)."""
    ok, why = _check_task(response, checks, lang_check)
    fenced = any(c["type"] in ("json", "tool_call") for c in checks) and parse_json(response)[1]
    return ok, why if not ok else ("JSON inside a Markdown code fence" if fenced else ""), ok and not fenced


def response_part(response: str, part: str) -> str | None:
    """The part of a response a check applies to: "all", "answer" (after the last </think>) or "reasoning" (before
    it). None when the response has no such part (no </think>: the reasoning was never closed)."""
    if part == "all":
        return response
    if "</think>" not in response:
        return None if part == "answer" else response.replace("<think>", "", 1)
    reasoning, answer = response.rsplit("</think>", 1)
    return answer if part == "answer" else reasoning.replace("<think>", "", 1)


def _check_task(response: str, checks: list[dict], lang_check) -> tuple[bool, str]:
    for c in checks:
        kind = c.get("type")
        part = c.get("part", "all")
        r = response_part(response, part)
        if r is None:
            return False, "no final answer (the reasoning was not closed)"
        r = r.strip()
        if kind == "json":
            obj, _ = parse_json(r)
            if obj is None:
                return False, "invalid JSON"
            if "keys" in c and (not isinstance(obj, dict) or any(k not in obj for k in c["keys"])):
                return False, f"JSON keys missing (expected {c['keys']})"
            for k, n in c.get("list_len", {}).items():
                if not isinstance(obj, dict) or not isinstance(obj.get(k), list) or len(obj[k]) != n:
                    return False, f"\"{k}\" is not a list of {n} items"
            if "array_len" in c and (not isinstance(obj, list) or len(obj) != c["array_len"]):
                return False, f"not a JSON array of {c['array_len']} items"
        elif kind == "tool_call":
            obj, _ = parse_json(r)
            if not isinstance(obj, dict) or obj.get("tool") != c["tool"] or not isinstance(obj.get("arguments"), dict):
                return False, f"not a call to {c['tool']} in the requested format"
            for k, v in c.get("args", {}).items():
                if k not in obj["arguments"] or (v is not None and str(v).lower() not in str(obj["arguments"][k]).lower()):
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
        elif kind == "math":
            pred = last_boxed(r)
            if pred is None:
                return False, "no \\boxed{} answer"
            gold = str(c["answer"])
            ok = math_equal(pred, gold)
            if not ok and c.get("decimal_comma") and _PLAIN_NUMBER.fullmatch(gold.strip()):
                alt = decimal_comma_form(pred)             # a second reading only: it never rejects an accepted answer
                ok = alt is not None and math_equal(alt, gold)
            if not ok:
                return False, f"wrong answer ({pred[:40]})"
        elif kind == "language":
            if lang_check is None:
                lang_check = make_language_checker()
            if not lang_check(r, c["lang"])[2]:
                return False, f"not in {c['lang']}"
        else:
            raise CheckError(f"Unknown check type: {kind}")
    return True, ""


def validate_item(it: dict) -> None:
    """Raises CheckError if an item is malformed."""
    if not isinstance(it, dict) or not it.get("id"):
        raise CheckError(f"Item without an id: {str(it)[:100]}")
    if ("prompt" in it) == ("messages" in it):
        raise CheckError(f"{it['id']}: give either \"prompt\" or \"messages\".")
    checks = it.get("checks")
    if not isinstance(checks, list) or not checks:
        raise CheckError(f"{it['id']}: \"checks\" must be a non-empty list.")
    known = {"json", "tool_call", "one_of", "regex", "contains", "max_words", "bullets", "language", "math"}
    for c in checks:
        if not isinstance(c, dict) or c.get("type") not in known:
            raise CheckError(f"{it['id']}: unknown check {c}")
        if c.get("part", "all") not in ("all", "answer", "reasoning"):
            raise CheckError(f"{it['id']}: \"part\" is \"all\", \"answer\" or \"reasoning\" ({c})")
        if "decimal_comma" in c and (c["type"] != "math" or not isinstance(c["decimal_comma"], bool)):
            raise CheckError(f"{it['id']}: \"decimal_comma\" is true or false, on a \"math\" check ({c})")
    if "chat_template_kwargs" in it and not isinstance(it["chat_template_kwargs"], dict):
        raise CheckError(f"{it['id']}: \"chat_template_kwargs\" is an object, for example {{\"enable_thinking\": false}}.")


def generation_rows(items: list[dict], samples: int) -> list[dict]:
    """One generation row per item and sample (seeds 0..samples-1), ids "<item id>_s<seed>". An item's own
    "chat_template_kwargs" go with its rows: the generation applies them on top of the harness's."""
    rows = []
    for it in items:
        for s in range(samples):
            r = {"id": f"{it['id']}_s{s}", "seed": s}
            if "messages" in it:
                r["messages"] = it["messages"]
            else:
                r["prompt"] = it["prompt"]
                if it.get("system"):
                    r["system"] = it["system"]
            if it.get("chat_template_kwargs"):
                r["chat_template_kwargs"] = it["chat_template_kwargs"]
            rows.append(r)
    return rows


def summarize(scores: list[dict]) -> dict:
    """Pass rates overall, by language and by category. scores: dicts with lang, category, ok, strict."""
    groups = {"all": scores,
              **{f"lang:{l}": [x for x in scores if x.get("lang") == l] for l in sorted({x.get("lang") or "" for x in scores} - {""})},
              **{c: [x for x in scores if x.get("category") == c] for c in sorted({x.get("category") or "" for x in scores} - {""})}}
    return {g: {"n": len(xs), "pass_pct": round(100 * sum(x["ok"] for x in xs) / len(xs), 1),
                "strict_pct": round(100 * sum(x["strict"] for x in xs) / len(xs), 1)}
            for g, xs in groups.items() if xs}
