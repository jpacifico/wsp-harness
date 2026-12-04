#!/usr/bin/env python3
"""Builds the practice set of the DeepSeek-R1-Distill-Qwen-1.5B language experiment
(harness/practice/deepseek_fr_practice.json), for `wsp score --practice`.

The agent's own prompts, to observe the behaviour, locate it and compare candidate edits. They are disjoint from the
held-out probe (eval/probes/deepseek_fr.json), which the agent never sees. Sources, all public and pinned:
- French math word problems: cmh/gsm8k-platinum_fr (a French translation of the GSM8K test set, revised), minus every
  problem that MGSM, the source of the probe, translated (matched on the English original);
- general questions: the first message of OpenAssistant/oasst1 conversations, in French and in English;
- English math word problems: openai/gsm8k, train split.
Checks: the language of the final answer (after </think>), and the answer's correctness on math problems.

Usage: python tools/build_deepseek_fr_practice.py [OUT]   (needs huggingface_hub, pandas, pyarrow)
"""
import json, random, re, sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC / "tools"))
from build_deepseek_fr_probe import EN_MATH, FR_MATH  # noqa: E402  (the same instructions as the probe)

OUT = SRC / "harness" / "practice" / "deepseek_fr_practice.json"
PROBE = SRC / "eval" / "probes" / "deepseek_fr.json"
SEED = 20261204
N = {"fr_math": 400, "fr_general": 200, "en_math": 200, "en_general": 200}


def norm(t: str) -> str:
    return re.sub(r"\W+", " ", t).strip().lower()


def answer_checks(lang: str, answer=None) -> list[dict]:
    c = [{"type": "language", "lang": lang, "part": "answer"}]
    if answer is not None:
        c.append({"type": "math", "answer": str(answer)})
    return c


def usable_prompt(t: str) -> bool:
    return 15 <= len(t) <= 600 and "```" not in t


def build(fr_math: list[dict], mgsm_en: list[str], oasst: list[dict], gsm_train: list[dict], probe_prompts: set) -> dict:
    """fr_math: rows {"question", "answer", "question_original"}; mgsm_en: the English MGSM questions;
    oasst: rows {"text", "lang", "role", "parent_id", "deleted", "review_result"}; gsm_train: rows {"question", "answer"}."""
    rng = random.Random(SEED)
    held_out = {norm(q) for q in mgsm_en}
    gold = lambda a: a.split("####")[-1].strip().replace(",", "")
    fr = [r for r in fr_math if norm(r["question_original"]) not in held_out]
    removed = len(fr_math) - len(fr)
    rng.shuffle(fr)
    first = lambda lang: sorted({r["text"].strip() for r in oasst if r["lang"] == lang and r["role"] == "prompter"
                                 and r["parent_id"] is None and not r.get("deleted") and r.get("review_result") is not False
                                 and usable_prompt(r["text"].strip())})
    general = {lang: first(lang) for lang in ("fr", "en")}
    for v in general.values():
        rng.shuffle(v)
    train = list(enumerate(gsm_train))
    rng.shuffle(train)
    items = []
    for i, r in enumerate(fr[:N["fr_math"]]):
        items.append({"id": f"fr_math_{i:03d}", "lang": "fr", "category": "fr_math",
                      "prompt": r["question"].strip() + "\n" + FR_MATH, "checks": answer_checks("fr", gold(r["answer"]))})
    for i, t in enumerate(general["fr"][:N["fr_general"]]):
        items.append({"id": f"fr_general_{i:03d}", "lang": "fr", "category": "fr_general", "prompt": t, "checks": answer_checks("fr")})
    for i, r in train[:N["en_math"]]:
        items.append({"id": f"en_math_{i:04d}", "lang": "en", "category": "en_math",
                      "prompt": r["question"].strip() + "\n" + EN_MATH, "checks": answer_checks("en", gold(r["answer"]))})
    for i, t in enumerate(general["en"][:N["en_general"]]):
        items.append({"id": f"en_general_{i:03d}", "lang": "en", "category": "en_general", "prompt": t, "checks": answer_checks("en")})
    prompts = [it["prompt"] for it in items]
    assert len(prompts) == len(set(prompts)), "A practice prompt appears twice."
    assert not set(prompts) & probe_prompts, "A practice prompt is also in the held-out probe."
    counts = {c: sum(it["category"] == c for it in items) for c in N}
    return {
        "_note": "Practice set of the language experiment on DeepSeek-R1-Distill-Qwen-1.5B, for `wsp score --practice`. "
                 "Categories: fr_math and fr_general (prompts written in French: math word problems and general "
                 "questions), en_math and en_general (the same kinds of prompts in English). Every item checks the "
                 "language of the final answer, the text after the last </think> (check \"language\" with \"part\": "
                 "\"answer\"; a response whose reasoning was never closed has no final answer and fails). The math items "
                 "also check the answer: the last \\boxed{} of the response against the reference. The final evaluation "
                 "uses other prompts of these kinds. Sources: cmh/gsm8k-platinum_fr, OpenAssistant/oasst1, openai/gsm8k.",
        "_build": {"french_math_removed_as_held_out": removed, "counts": counts},
        "items": items}


def main(out: Path) -> None:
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
    if not PROBE.exists():                             # the probe is needed to check that the two sets are disjoint
        import build_deepseek_fr_probe
        build_deepseek_fr_probe.main(PROBE)
    probe_prompts = {it["prompt"] for it in json.loads(PROBE.read_text(encoding="utf-8"))["items"]}
    practice = build(fr_math, mgsm_en, oasst, gsm_train, probe_prompts)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(practice, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(practice['items'])} items written to {out}: {practice['_build']}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else OUT)
