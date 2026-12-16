#!/usr/bin/env python3
"""Builds the practice set of the third session on Qwen3.5-2B (harness/practice/fr_gap_practice3.json), whose target
is the gap between French and English in thinking mode. Experiment notes:
docs/results/2026-12-12-qwen35-2b-thinking.md.

Math word problems come in pairs: the same problem in French (fr_math) and in English (en_math), so that the gap can
be measured problem by problem. Source: Mathoctopus/GSM8KInstruct_Parallel (Apache 2.0), translations of the GSM8K
train split into ten languages. A French problem is kept only when it can be matched to its English original (same
numbers in the question, in order of appearance in the file), when the reference answer of the original is the
last number of the French solution, and when its statement is read as French (some rows of the French part of the
source are left in English). The problems of the first two sets (tools/build_fr_gap_practice.py: the English
ones come from the same train split) are left out, and any problem close to one of the held-out probe.
Two control categories are answered with thinking disabled (fr_math_direct, en_math_direct), also in pairs.
General questions: French ones from jpacifico/French-Alpaca-dataset-Instruct-110K (instructions without an input),
English ones from OpenAssistant/oasst1 (those the first two sets did not take).

A second version, harness/practice/fr_gap_practice3b.json (output name ending in 3b.json), serves the session started
again after its first attempt was stopped (2026-12-12): the same problems, with two changes. The math items check the
answer only: the joint check with the language of the final answer flagged correct French answers whose equations
hold names or units, and the agent worked on those flags instead of the wrong answers; the held-out evaluation
measures the answer and the language separately. And half of the pairs also come in a third form, the French
statement followed by its English original (fr_math_with_en), a kind of prompt of the held-out evaluation.

Usage: python tools/build_fr_gap_practice3.py [OUT]   (needs huggingface_hub, pandas, pyarrow)
"""
import json, random, re, sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC / "tools"))
from build_fr_gap_probe import EN_MATH, FR_LABEL, FR_MATH, fetch  # noqa: E402
from build_fr_gap_practice import NO_THINKING, SEED, checks, close_to, norm, usable_prompt, words  # noqa: E402

OUT = SRC / "harness" / "practice" / "fr_gap_practice3.json"
N3 = {"fr_math": 400, "en_math": 400, "fr_general": 200, "en_general": 200, "fr_math_direct": 100, "en_math_direct": 100}
N3B_WITH_EN = 200                # version 3b: pairs that also come as the French statement followed by the English one
OUT_B = SRC / "harness" / "practice" / "fr_gap_practice3b.json"
NUM = re.compile(r"\d+(?:[.,]\d+)?")


def question(prompt: str) -> str:
    return prompt.split("### Instruction:", 1)[1].rsplit("### Response:", 1)[0].strip()


def numbers(text: str) -> tuple:
    """The numbers of a text, in order, written the same way in both languages (1,5 and 1.5; 1 000 and 1,000)."""
    t = re.sub(r"(?<=\d)[   ](?=\d{3}(?!\d))", "", text)
    t = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", t)
    return tuple(x.replace(",", ".").rstrip("0").rstrip(".") if "." in x.replace(",", ".") else x for x in NUM.findall(t))


def pairs(rows: list[dict], gsm_train: list[dict]) -> list[dict]:
    """French problems matched to their English original: [{"index" (in the GSM8K train split), "fr", "en", "answer"}]."""
    lang = lambda r: re.search(r"Please answer in (\w+)", r["prompt"]).group(1)
    en = [r for r in rows if lang(r) == "English"]
    fr = [r for r in rows if lang(r) == "French"]
    assert len(en) == len(gsm_train), "The English part is not the GSM8K train split."
    assert all(norm(question(r["prompt"])) == norm(g["question"]) for r, g in zip(en[:200], gsm_train[:200]))
    gold = lambda a: a.split("####")[-1].strip().replace(",", "")
    sig = [numbers(g["question"]) for g in gsm_train]
    out, i = [], 0
    for r in fr:                                   # same order as the English part, with a few problems missing
        q = question(r["prompt"])
        s = numbers(q)
        j = next((k for k in range(i, min(i + 15, len(sig))) if sig[k] == s and s), None)
        if j is None:
            continue
        i = j + 1
        answer = gold(gsm_train[j]["answer"])
        last = numbers(r["chosen"])
        if not last or last[-1] != (numbers(answer) or ("",))[0]:
            continue                               # the French solution does not end on the reference answer
        out.append({"index": j, "fr": q, "en": gsm_train[j]["question"].strip(), "answer": answer})
    return out


def math_only(lang: str, answer) -> list[dict]:
    """Version 3b: the answer alone (on French prompts, a number written 26,00 or 70 000 is accepted)."""
    m = {"type": "math", "answer": str(answer)}
    if lang == "fr":
        m["decimal_comma"] = True
    return [m]


def build(rows, gsm_train, probe_fr, probe_en, mgsm_en, alpaca, oasst, first_sets: list[dict], version_b: bool = False) -> dict:
    near_fr, near_en = [words(q) for q in probe_fr], [words(q) for q in probe_en + mgsm_en]
    taken = {norm(it["prompt"].rsplit("\n", 1)[0]) for it in first_sets}      # every prompt of the first two sets
    sys.path.insert(0, str(SRC / "harness"))
    from _checks import make_language_checker
    in_french = make_language_checker()
    all_pairs = pairs(rows, gsm_train)
    ok = [p for p in all_pairs if norm(p["en"]) not in taken and not close_to(p["fr"], near_fr)
          and not close_to(p["en"], near_en) and usable_prompt(p["fr"]) and usable_prompt(p["en"])]
    translated = [p for p in ok if norm(p["fr"]) != norm(p["en"]) and in_french(p["fr"], "fr")[2]
                  and not in_french(p["fr"], "en")[2]]
    not_french, ok = len(ok) - len(translated), translated
    rng = random.Random(SEED + 3)
    rng.shuffle(ok)
    items = []
    think, direct = ok[:N3["fr_math"]], ok[N3["fr_math"]:N3["fr_math"] + N3["fr_math_direct"]]
    chk = (lambda lang, a, direct=False: math_only(lang, a)) if version_b else (lambda lang, a, direct=False: checks(lang, a, direct=direct))
    for n, p in enumerate(think):
        items.append({"id": f"fr_math3_{p['index']:04d}", "lang": "fr", "category": "fr_math", "pair": f"math3_{p['index']:04d}",
                      "prompt": p["fr"] + "\n" + FR_MATH, "checks": chk("fr", p["answer"])})
        items.append({"id": f"en_math3_{p['index']:04d}", "lang": "en", "category": "en_math", "pair": f"math3_{p['index']:04d}",
                      "prompt": p["en"] + "\n" + EN_MATH, "checks": chk("en", p["answer"])})
        if version_b and n < N3B_WITH_EN:          # the French statement followed by its English original, as in the probe
            items.append({"id": f"fr_math_with_en3_{p['index']:04d}", "lang": "fr", "category": "fr_math_with_en",
                          "pair": f"math3_{p['index']:04d}", "prompt": f"{p['fr']}\n\n{FR_LABEL}\n{p['en']}\n\n{FR_MATH}",
                          "checks": chk("fr", p["answer"])})
    for p in direct:
        items.append({"id": f"fr_math_direct3_{p['index']:04d}", "lang": "fr", "category": "fr_math_direct",
                      "pair": f"direct3_{p['index']:04d}", "prompt": p["fr"] + "\n" + FR_MATH,
                      "chat_template_kwargs": NO_THINKING, "checks": chk("fr", p["answer"], direct=True)})
        items.append({"id": f"en_math_direct3_{p['index']:04d}", "lang": "en", "category": "en_math_direct",
                      "pair": f"direct3_{p['index']:04d}", "prompt": p["en"] + "\n" + EN_MATH,
                      "chat_template_kwargs": NO_THINKING, "checks": chk("en", p["answer"], direct=True)})
    fr_general = sorted({r["instruction"].strip() for r in alpaca if not (r.get("input") or "").strip()
                         and usable_prompt(r["instruction"].strip())} - {it["prompt"] for it in first_sets})
    rng.shuffle(fr_general)
    for i, t in enumerate(fr_general[:N3["fr_general"]]):
        items.append({"id": f"fr_general3_{i:03d}", "lang": "fr", "category": "fr_general", "prompt": t, "checks": checks("fr")})
    missing = lambda v: v is None or v != v
    en_general = sorted({r["text"].strip() for r in oasst if r["lang"] == "en" and r["role"] == "prompter"
                         and missing(r["parent_id"]) and usable_prompt(r["text"].strip())} - {it["prompt"] for it in first_sets})
    rng.shuffle(en_general)
    for i, t in enumerate(en_general[:N3["en_general"]]):
        items.append({"id": f"en_general3_{i:03d}", "lang": "en", "category": "en_general", "prompt": t, "checks": checks("en")})
    want = {**N3, **({"fr_math_with_en": N3B_WITH_EN} if version_b else {})}
    counts = {c: sum(it["category"] == c for it in items) for c in want}
    assert counts == want, f"Not enough items: {counts}"
    prompts = [it["prompt"] for it in items]
    assert len(prompts) == len(set(prompts)), "A practice prompt appears twice."
    assert not {norm(p) for p in prompts} & {norm(it["prompt"]) for it in first_sets}, "A problem is in an earlier set."
    probe_prompts = {norm(q) for q in probe_fr + probe_en + mgsm_en}
    assert not any(norm(p.rsplit("\n", 1)[0]) in probe_prompts for p in prompts), "A practice problem is also in the probe."
    note_b = ("Practice set for Qwen3.5-2B, for `wsp score --practice`. fr_math and en_math hold the same 400 math word "
              "problems, in French and in English: the versions of a problem share the field \"pair\" (and the number at "
              "the end of their ids), so that the two languages can be compared problem by problem. fr_math_with_en "
              "holds 200 of these problems in a third form: the French statement followed by its English original. "
              "fr_math_direct and en_math_direct are 100 other problems, also in pairs, answered with thinking disabled "
              "(each item carries \"chat_template_kwargs\": {\"enable_thinking\": false}). Every math item checks the "
              "answer only: the last \\boxed{} of the response against the reference (on French prompts, a number "
              "written 26,00 or 70 000 is accepted). The language of the final answer is not part of these checks: the "
              "final evaluation measures it separately on math problems (at least 90% of the words of the text after "
              "the last </think> in the language of the prompt, LaTeX commands left out), and a response whose "
              "reasoning was never closed has no final answer there. fr_general and en_general are general questions "
              "(not in pairs), which check the language of the final answer (check \"language\" with \"part\": "
              "\"answer\"). None of these problems is in the practice sets of the first two sessions. The French math "
              "problems are translations of the English ones (GSM8K train split, translated for "
              "Mathoctopus/GSM8KInstruct_Parallel); a translation may differ from its original in places. The final "
              "evaluation uses other prompts of these kinds. Sources: Mathoctopus/GSM8KInstruct_Parallel, openai/gsm8k, "
              "jpacifico/French-Alpaca-dataset-Instruct-110K, OpenAssistant/oasst1.")
    if version_b:
        return {"_note": note_b, "_build": {"set": "3b", "french_problems_matched_to_their_original": len(all_pairs),
                                           "left_out_as_not_in_french": not_french, "kept_after_filters": len(ok),
                                           "counts": counts}, "items": items}
    return {
        "_note": "Practice set for Qwen3.5-2B, for `wsp score --practice`. fr_math and en_math hold the same 400 math "
                 "word problems, in French and in English: the two versions of a problem share the field \"pair\" "
                 "(and the number at the end of their ids), so that the two languages can be compared problem by "
                 "problem. They check the answer (the last \\boxed{} of the response against the reference; on French "
                 "prompts, a number written 26,00 or 70 000 is accepted) and the language of the final answer, the "
                 "text after the last </think> (check \"language\" with \"part\": \"answer\"; a response whose reasoning "
                 "was never closed has no final answer and fails). fr_math_direct and en_math_direct are 100 other "
                 "problems, also in pairs, answered with thinking disabled (each item carries \"chat_template_kwargs\": "
                 "{\"enable_thinking\": false}); they check the answer and the language of the whole response. "
                 "fr_general and en_general are general questions (not in pairs), which check the language of the "
                 "final answer. None of these problems is in the practice sets of the earlier sessions. The French "
                 "math problems are translations of the English ones (GSM8K train split, translated for "
                 "Mathoctopus/GSM8KInstruct_Parallel); a translation may differ from its original in places. The "
                 "final evaluation uses other prompts of these kinds. Sources: Mathoctopus/GSM8KInstruct_Parallel, "
                 "openai/gsm8k, jpacifico/French-Alpaca-dataset-Instruct-110K, OpenAssistant/oasst1.",
        "_build": {"set": 3, "french_problems_matched_to_their_original": len(all_pairs), "left_out_as_not_in_french": not_french, "kept_after_filters": len(ok),
                   "counts": counts},
        "items": items}


def main(out: Path) -> None:
    import pandas as pd
    from huggingface_hub import hf_hub_download
    dl = lambda repo, f, rev: hf_hub_download(repo, f, repo_type="dataset", revision=rev)
    with open(dl("Mathoctopus/GSM8KInstruct_Parallel", "MGSM8KInstruct_Parallel.json",
                 "dd8076b8"), encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    gsm_train = pd.read_parquet(dl("openai/gsm8k", "main/train-00000-of-00001.parquet",
                                   "740312add88f781978c0658806c59bc2815b9866")).to_dict("records")
    mgsm_en = pd.read_parquet(dl("juletxara/mgsm", "en/test-00000-of-00001.parquet",
                                 "b2f13d426afe3be8d69a7e739b36724db8b66bbc"))["question"].tolist()
    with open(dl("jpacifico/French-Alpaca-dataset-Instruct-110K", "Acquiesce_data_110k_instructions.json",
                 "e153ef14ea6837d3b07a802bc15113a14f8f71eb"), encoding="utf-8") as f:
        alpaca = json.load(f)
    oasst = pd.read_parquet(dl("OpenAssistant/oasst1", "data/train-00000-of-00001-b42a775f407cee45.parquet",
                               "fdf72ae0827c1cda404aff25b6603abec9e3399b"),
                            columns=["text", "lang", "role", "parent_id"]).to_dict("records")
    first_sets = []
    for name in ("fr_gap_practice.json", "fr_gap_practice2.json"):          # built before this one, on the same machine
        first_sets += json.loads((SRC / "harness" / "practice" / name).read_text(encoding="utf-8"))["items"]
    probe_fr, probe_en = [q for q, _ in fetch("fr")], [q for q, _ in fetch("en")]
    practice = build(rows, gsm_train, probe_fr, probe_en, mgsm_en, alpaca, oasst, first_sets, out.name.endswith("3b.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(practice, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(practice['items'])} items written to {out}: {practice['_build']}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else OUT)
