#!/usr/bin/env python3
"""Builds the practice set of the agent session on Qwen3.5-2B (harness/practice/fr_gap_practice.json), for
`wsp score --practice`. Experiment notes: docs/results/2026-12-12-qwen35-2b-thinking.md.

The agent's own prompts. They are disjoint from the held-out probe (eval/probes/fr_gap*.json, built from MGSM-Rev2),
which the agent never sees. Sources, all public and pinned, as for the DeepSeek language experiment
(tools/build_deepseek_fr_practice.py):
- French math word problems: cmh/gsm8k-platinum_fr (a French translation of the GSM8K test set, revised), minus every
  problem that MGSM or MGSM-Rev2 uses (matched on the English original), and minus any problem close to one of the
  probe's questions (shared words);
- English math word problems: openai/gsm8k, train split, with the same closeness filter;
- general questions: the first message of OpenAssistant/oasst1 conversations, in French and in English. oasst1 has 235
  usable French ones: the second set takes the 35 the first set left, and those that only OpenAssistant/oasst2 has.

Checks: the answer's correctness on math problems (French answers may be written 26,00 or 70 000), the language of
the final answer (after </think>) and, with REASONING_IN_FRENCH, the language of the reasoning on French prompts.

A second set (harness/practice/fr_gap_practice2.json) serves a second session on the same model: problems that the
first set does not contain (the next ones in the same shuffled lists, under other ids), the same checks, and two
control categories answered with thinking disabled (fr_math_direct, en_math_direct; DIRECT_CONTROLS). These need a
harness whose `wsp score` passes an item's "chat_template_kwargs" to the generation (commit 5fbba81,
2026-12-12). With SET2_REASONING_LANGUAGE, every item also checks the language of the reasoning against the language
of the prompt (for a later session whose target is a reasoning in French; off for the second session, whose target is
a repair that leaves alone the answers the original model gets right).

Usage: python tools/build_fr_gap_practice.py [OUT] [SET]   (needs huggingface_hub, pandas, pyarrow)
SET is 1 or 2; without it, 2 when OUT is named ...practice2.json, else 1.
"""
import json, random, re, sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC / "tools"))
from build_fr_gap_probe import EN_MATH, FR_MATH, fetch  # noqa: E402  (the probe's instructions and questions)

OUT = SRC / "harness" / "practice" / "fr_gap_practice.json"
SEED = 20261212
OUT2 = SRC / "harness" / "practice" / "fr_gap_practice2.json"
N = {"fr_math": 400, "fr_general": 200, "en_math": 200, "en_general": 200}
N_DIRECT = {"fr_math_direct": 100, "en_math_direct": 100}     # second set only: math problems, thinking disabled
SET2_REASONING_LANGUAGE = False  # second set: also check the language of the reasoning (a later session's target)
DIRECT_CONTROLS = True           # needs `wsp score` to pass an item's chat_template_kwargs on (commit 5fbba81)
N2_FR_GENERAL = 130              # second set: the French general questions that are left (35 of oasst1, 103 of oasst2)
REASONING_IN_FRENCH = False      # first set, target A (proposed after Stage A): the language of the reasoning is left free
NO_THINKING = {"enable_thinking": False}
CLOSE = 0.6                      # a practice problem sharing this share of its words with a probe question is removed


def norm(t: str) -> str:
    return re.sub(r"\W+", " ", t).strip().lower()


def words(t: str) -> frozenset:
    return frozenset(w for w in norm(t).split() if len(w) > 2)


def close_to(t: str, others: list[frozenset]) -> bool:
    w = words(t)
    return any(len(w & o) / max(1, len(w | o)) >= CLOSE for o in others)


def checks(lang: str, answer=None, reasoning: bool = False, direct: bool = False) -> list[dict]:
    """reasoning: also check the language of the text before </think>. direct: an answer given with thinking
    disabled has no </think>, so its language is checked on the whole text."""
    c = []
    if answer is not None:
        m = {"type": "math", "answer": str(answer)}
        if lang == "fr":
            m["decimal_comma"] = True
        c.append(m)
    if direct:
        return c + [{"type": "language", "lang": lang}]
    c.append({"type": "language", "lang": lang, "part": "answer"})
    if reasoning:
        c.append({"type": "language", "lang": lang, "part": "reasoning"})
    return c


def usable_prompt(t: str) -> bool:
    return 15 <= len(t) <= 600 and "```" not in t


def build(fr_math: list[dict], mgsm_en: list[str], probe_fr: list[str], probe_en: list[str], oasst: list[dict],
          gsm_train: list[dict], which: int = 1, oasst2: list[dict] | None = None) -> dict:
    """which = 1: the first set. which = 2: the second set, taken after the first one in the same shuffled lists."""
    rng = random.Random(SEED)
    held_out = {norm(q) for q in mgsm_en + probe_en}
    near_fr, near_en = [words(q) for q in probe_fr], [words(q) for q in probe_en + mgsm_en]
    gold = lambda a: a.split("####")[-1].strip().replace(",", "")
    fr = [r for r in fr_math if norm(r["question_original"]) not in held_out]
    by_original = len(fr_math) - len(fr)
    fr = [r for r in fr if not close_to(r["question"], near_fr) and not close_to(r["question_original"], near_en)]
    by_closeness = len(fr_math) - by_original - len(fr)
    rng.shuffle(fr)
    train = [(i, r) for i, r in enumerate(gsm_train) if not close_to(r["question"], near_en)]
    train_removed = len(gsm_train) - len(train)
    rng.shuffle(train)
    # a missing value is None or NaN, and a flag a Python or a numpy boolean, depending on the pandas version
    missing = lambda v: v is None or v != v
    first = lambda lang: sorted({r["text"].strip() for r in oasst if r["lang"] == lang and r["role"] == "prompter"
                                 and missing(r["parent_id"]) and (missing(r.get("deleted")) or not r["deleted"])
                                 and (missing(r.get("review_result")) or bool(r["review_result"]))
                                 and usable_prompt(r["text"].strip())})
    general = {lang: first(lang) for lang in ("fr", "en")}
    for v in general.values():
        rng.shuffle(v)
    if which == 2:               # French general questions: what the first set left, then those only oasst2 has
        seen = set(general["fr"])
        more = sorted({r["text"].strip() for r in oasst2 or [] if r["lang"] == "fr" and r["role"] == "prompter"
                       and missing(r["parent_id"]) and usable_prompt(r["text"].strip())} - seen)
        random.Random(SEED + 2).shuffle(more)
        general["fr"] = general["fr"][:N["fr_general"]] + (general["fr"][N["fr_general"]:] + more)[:N2_FR_GENERAL]
    items = []
    second = which == 2
    wanted = {**N, "fr_general": N2_FR_GENERAL, **(N_DIRECT if DIRECT_CONTROLS else {})} if second else N
    tag, rs = ("2", SET2_REASONING_LANGUAGE) if second else ("", False)   # ids of the second set differ from the first's
    skip = {c: (N[c] if second else 0) for c in N}             # the second set starts after the first one
    cut = lambda rows, c: rows[skip[c]:skip[c] + wanted[c]]
    rs_fr = rs or REASONING_IN_FRENCH
    for i, r in enumerate(cut(fr, "fr_math")):
        items.append({"id": f"fr_math{tag}_{i:03d}", "lang": "fr", "category": "fr_math",
                      "prompt": r["question"].strip() + "\n" + FR_MATH, "checks": checks("fr", gold(r["answer"]), rs_fr)})
    for i, t in enumerate(cut(general["fr"], "fr_general")):
        items.append({"id": f"fr_general{tag}_{i:03d}", "lang": "fr", "category": "fr_general", "prompt": t,
                      "checks": checks("fr", None, rs_fr)})
    for i, r in cut(train, "en_math"):
        items.append({"id": f"en_math{tag}_{i:04d}", "lang": "en", "category": "en_math",
                      "prompt": r["question"].strip() + "\n" + EN_MATH, "checks": checks("en", gold(r["answer"]), rs)})
    for i, t in enumerate(cut(general["en"], "en_general")):
        items.append({"id": f"en_general{tag}_{i:03d}", "lang": "en", "category": "en_general", "prompt": t,
                      "checks": checks("en", None, rs)})
    if second and DIRECT_CONTROLS:                 # controls with thinking disabled, after the math problems above
        a = 2 * N["fr_math"]
        for i, r in enumerate(fr[a:a + N_DIRECT["fr_math_direct"]]):
            items.append({"id": f"fr_math_direct_{i:03d}", "lang": "fr", "category": "fr_math_direct",
                          "prompt": r["question"].strip() + "\n" + FR_MATH, "chat_template_kwargs": NO_THINKING,
                          "checks": checks("fr", gold(r["answer"]), direct=True)})
        b = 2 * N["en_math"]
        for i, r in train[b:b + N_DIRECT["en_math_direct"]]:
            items.append({"id": f"en_math_direct_{i:04d}", "lang": "en", "category": "en_math_direct",
                          "prompt": r["question"].strip() + "\n" + EN_MATH, "chat_template_kwargs": NO_THINKING,
                          "checks": checks("en", gold(r["answer"]), direct=True)})
    prompts = [it["prompt"] for it in items]
    assert len(prompts) == len(set(prompts)), "A practice prompt appears twice."
    probe_prompts = {norm(q) for q in probe_fr + probe_en + mgsm_en}
    assert not any(norm(p.rsplit("\n", 1)[0]) in probe_prompts for p in prompts), "A practice problem is also in the probe."
    counts = {c: sum(it["category"] == c for it in items) for c in wanted}
    assert counts == wanted, f"Not enough items: {counts}"
    reasoning = (" On the prompts written in French, every item also checks the language of the reasoning, the text "
                 "before </think> (check \"language\" with \"part\": \"reasoning\")." if REASONING_IN_FRENCH else "")
    if second:
        reasoning = ((" Every item of these four categories also checks the language of the reasoning, the text before "
                      "</think>, against the language of the prompt (check \"language\" with \"part\": \"reasoning\"): "
                      "French on prompts written in French, English on prompts written in English."
                      if SET2_REASONING_LANGUAGE else "")
                     + (" Two more categories, fr_math_direct and en_math_direct, are math word problems answered with "
                        "thinking disabled (each item carries \"chat_template_kwargs\": {\"enable_thinking\": false}); "
                        "they check the answer and the language of the whole response." if DIRECT_CONTROLS else "")
                     + " None of these problems is in the practice set of the first session, and their ids differ "
                       "from its ids.")
    return {
        "_note": "Practice set for Qwen3.5-2B in thinking mode, for `wsp score --practice`. Categories: fr_math and "
                 "fr_general (prompts written in French: math word problems and general questions), en_math and "
                 "en_general (the same kinds of prompts in English). The math items check the answer: the last "
                 "\\boxed{} of the response against the reference (on French prompts, a number written 26,00 or "
                 "70 000 is accepted). Every item checks the language of the final answer, the text after the last "
                 "</think> (check \"language\" with \"part\": \"answer\"; a response whose reasoning was never closed "
                 "has no final answer and fails)." + reasoning + " The final evaluation uses other prompts of these "
                 "kinds. Sources: cmh/gsm8k-platinum_fr, OpenAssistant/oasst1"
                 + (" and oasst2" if second else "") + ", openai/gsm8k.",
        "_build": {"french_math_removed_as_held_out": by_original, "french_math_removed_as_close_to_the_probe": by_closeness,
                   "english_math_removed_as_close_to_the_probe": train_removed, "counts": counts,
                   **({"set": 2, "reasoning_language_checked": SET2_REASONING_LANGUAGE} if second
                      else {"reasoning_in_french_checked": REASONING_IN_FRENCH})},
        "items": items}


def main(out: Path, which: int) -> None:
    import pandas as pd
    from huggingface_hub import hf_hub_download
    dl = lambda repo, f, rev: hf_hub_download(repo, f, repo_type="dataset", revision=rev)
    fr_math = pd.read_parquet(dl("cmh/gsm8k-platinum_fr", "main/test-00000-of-00001.parquet",
                                 "070809f16754eeb376fde94bb90f3a4a4d0d1e0d")).to_dict("records")
    mgsm_en = pd.read_parquet(dl("juletxara/mgsm", "en/test-00000-of-00001.parquet",
                                 "b2f13d426afe3be8d69a7e739b36724db8b66bbc"))["question"].tolist()
    oasst = pd.read_parquet(dl("OpenAssistant/oasst1", "data/train-00000-of-00001-b42a775f407cee45.parquet",
                               "fdf72ae0827c1cda404aff25b6603abec9e3399b"),
                            columns=["text", "lang", "role", "parent_id", "deleted", "review_result"]).to_dict("records")
    gsm_train = pd.read_parquet(dl("openai/gsm8k", "main/train-00000-of-00001.parquet",
                                   "740312add88f781978c0658806c59bc2815b9866")).to_dict("records")
    probe_fr, probe_en = [q for q, _ in fetch("fr")], [q for q, _ in fetch("en")]      # MGSM-Rev2, the held-out probe
    oasst2 = None
    if which == 2:
        oasst2 = pd.read_parquet(dl("OpenAssistant/oasst2", "data/train-00000-of-00001-88ba0162028a73fc.parquet",
                                    "179dd21fc55192153d94adb0e0ce8f69e222bf75"),
                                 columns=["text", "lang", "role", "parent_id"]).to_dict("records")
    practice = build(fr_math, mgsm_en, probe_fr, probe_en, oasst, gsm_train, which, oasst2)
    if which == 2 and OUT.is_file():               # nothing shared with the first set, when it is there to compare
        first = {it["prompt"] for it in json.loads(OUT.read_text(encoding="utf-8"))["items"]}
        assert not first & {it["prompt"] for it in practice["items"]}, "A problem of the second set is in the first."
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(practice, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(practice['items'])} items written to {out}: {practice['_build']}")


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT
    main(out, int(sys.argv[2]) if len(sys.argv) > 2 else (2 if out.name.endswith("practice2.json") else 1))
