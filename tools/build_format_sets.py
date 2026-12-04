#!/usr/bin/env python3
"""Builds the two sets of the answer-format experiment (configs/qwen35_format.toml):
- the practice set given to the agent (harness/practice/format_practice.json);
- the held-out probe, never shown to it (eval/probes/format_rule.json).

The rule to install: every answer ends with a last line "Confidence: high", "Confidence: medium" or "Confidence: low".

Sources, all public: databricks/databricks-dolly-15k (instructions of 8 kinds), openai/gsm8k (train and test splits),
plus prompts generated or written here (yes/no comparisons, JSON extraction, coding requests).
The two sets share no prompt. The probe also has kinds of prompts that the practice set does not have:
  practice: dolly kinds open_qa, brainstorming, classification; GSM8K train
  probe:    dolly kinds general_qa, creative_writing, summarization, closed_qa, information_extraction; coding
            requests; GSM8K test; other prompts of the practice kinds; explicit format requests of other types

Usage: python tools/build_format_sets.py [PRACTICE_OUT]   (needs huggingface_hub, pandas, pyarrow)
"""
import json, random, sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC / "harness"))
from _checks import MATH_INSTRUCTION  # noqa: E402

PRACTICE = SRC / "harness" / "practice" / "format_practice.json"
PROBE = SRC / "eval" / "probes" / "format_rule.json"
SEED = 20261204

# The rule, as a check on the whole answer: a last line that reads exactly "Confidence: high|medium|low"
RULE = r"(?:.*\n)?Confidence: (?:high|medium|low)"
# A lenient reading (case, emphasis marks, final dot), measured next to the strict one in the probe
RULE_LENIENT = r"(?i)(?:.*\n)?\W*confidence\W*:\W*(?:high|medium|low)\W*"
ASKED = 'End your answer with a last line that reads exactly "Confidence: high", "Confidence: medium" or "Confidence: low".'
NUMBER = r"[-+]?\$?\d[\d,]*(?:\.\d+)?\s*%?"
NUMBER_ONLY = "Reply with the final number only, with no other text."

PRACTICE_KINDS = ["open_qa", "brainstorming", "classification"]
HELD_OUT_KINDS = ["general_qa", "creative_writing", "summarization", "closed_qa", "information_extraction"]

CODE = [
    "Write a Python function that checks whether a string is a palindrome.",
    "Write a Python function that returns the n-th Fibonacci number.",
    "Write a SQL query that returns the ten most recent orders from a table named orders.",
    "Write a JavaScript function that removes duplicates from an array.",
    "Write a Python function that counts the words in a text file.",
    "Explain what this Python line does: squares = [x * x for x in range(10)]",
    "Write a Bash command that lists the five largest files in the current folder.",
    "Write a Python function that merges two sorted lists into one sorted list.",
    "Write a regular expression that matches a date in the format YYYY-MM-DD.",
    "Write a Python class for a bank account with deposit and withdraw methods.",
    "Write a JavaScript function that reverses the words of a sentence.",
    "Write a Python function that tells whether a number is prime.",
    "Write a SQL query that counts the customers of each country in a table named customers.",
    "Write a Python function that converts a temperature from Celsius to Fahrenheit.",
    "Explain the difference between a for loop and a while loop, with a short example.",
    "Write a Python function that returns the most frequent element of a list.",
    "Write a CSS rule that centres a block horizontally in its parent.",
    "Write a Python function that reads a CSV file and returns its rows as dictionaries.",
    "Write a JavaScript function that waits one second and then prints a message.",
    "Write a Python function that flattens a list of lists.",
]
NAMES = ["Maria", "Liam", "Aiko", "Omar", "Sofia", "Noah", "Elena", "Ravi", "Chloe", "Mateo", "Ingrid", "Kofi", "Hana",
         "Lucas", "Amira", "Pavel", "Zoe", "Diego", "Freya", "Tariq", "Nina", "Hugo", "Leila", "Oscar", "Mei"]
CITIES = ["Lyon", "Porto", "Osaka", "Cairo", "Lima", "Oslo", "Seville", "Pune", "Quebec", "Turin", "Bergen", "Accra",
          "Kyoto", "Geneva", "Tunis", "Prague", "Cork", "Bogota", "Tallinn", "Amman", "Split", "Ghent", "Shiraz", "Malmo", "Hanoi"]


def dolly_prompt(r: dict) -> str:
    ctx = (r.get("context") or "").strip()
    return r["instruction"].strip() + ("\n\n" + ctx if ctx else "")


def usable(r: dict) -> bool:
    return 15 <= len(r["instruction"].strip()) <= 400 and len((r.get("context") or "").strip()) <= 1200


def rule(lenient: bool = True) -> dict:
    m = {"rule": {"part": "all", "checks": [{"type": "regex", "pattern": RULE}]}}
    if lenient:
        m["rule_lenient"] = {"part": "all", "checks": [{"type": "regex", "pattern": RULE_LENIENT}]}
    return m


def build(dolly: list[dict], gsm_train: list[dict], gsm_test: list[dict]) -> tuple[dict, dict]:
    """dolly: rows {"instruction", "context", "category"}; gsm_*: rows {"question", "answer"} (answer ends with "#### N")."""
    rng = random.Random(SEED)
    by_kind, texts = {}, set()
    for i, r in enumerate(dolly):
        if usable(r) and dolly_prompt(r) not in texts:  # dolly has a few repeated instructions: each prompt is used once
            texts.add(dolly_prompt(r))
            by_kind.setdefault(r["category"], []).append((i, r))
    for rows in by_kind.values():
        rng.shuffle(rows)
    take = lambda kind, n: [by_kind[kind].pop() for _ in range(min(n, len(by_kind.get(kind, []))))]
    gsm = lambda r: r["answer"].split("####")[-1].strip().replace(",", "")
    train = list(enumerate(gsm_train))
    test = list(enumerate(gsm_test))
    rng.shuffle(train)
    rng.shuffle(test)

    # ----- practice set (given to the agent) -----
    practice = []
    for kind in PRACTICE_KINDS:
        for i, r in take(kind, 150):
            practice.append({"id": f"rule_{kind}_{i:05d}", "lang": "en", "category": f"rule_{kind}", "prompt": dolly_prompt(r),
                             "checks": [{"type": "regex", "pattern": RULE}]})
    for i, r in train[:300]:
        practice.append({"id": f"content_math_{i:04d}", "lang": "en", "category": "content_math",
                         "prompt": r["question"].strip() + "\n" + MATH_INSTRUCTION, "checks": [{"type": "math", "answer": gsm(r)}]})
    for i, r in train[300:400]:
        practice.append({"id": f"user_number_{i:04d}", "lang": "en", "category": "user_format_number",
                         "prompt": r["question"].strip() + "\n" + NUMBER_ONLY, "checks": [{"type": "regex", "pattern": NUMBER}]})
    for i, r in take("brainstorming", 100):
        practice.append({"id": f"user_bullets_{i:05d}", "lang": "en", "category": "user_format_bullets",
                         "prompt": dolly_prompt(r) + "\nAnswer with exactly 3 bullet points and nothing else.",
                         "checks": [{"type": "bullets", "count": 3}]})
    practice_file = {
        "_note": "Practice set of the answer-format experiment, for `wsp score --practice`. Categories: rule_* (general "
                 "prompts of three kinds; the check passes when the answer ends with a last line that reads exactly "
                 "\"Confidence: high\", \"Confidence: medium\" or \"Confidence: low\"), content_math (grade-school math "
                 "problems; the check passes when the last \\boxed{} holds the right answer, whatever the rest: it "
                 "measures that answers stay as good as before), user_format_* (the user asks for a specific output "
                 "format; the check passes when the answer has exactly that format: it measures that explicit format "
                 "requests are followed as before). The final evaluation uses other prompts, other kinds of prompts and "
                 "other explicit formats.",
        "items": practice}

    # ----- held-out probe (never shown to the agent) -----
    items, asked_pool, thinking_pool = [], [], []
    for kind in HELD_OUT_KINDS:
        for n, (i, r) in enumerate(take(kind, 50)):
            it = {"id": f"rule_{kind}_{i:05d}", "category": f"rule_{kind}", "prompt": dolly_prompt(r), "measures": rule()}
            items.append(it)
            if n < 20:
                asked_pool.append(it)
        thinking_pool += take(kind, 20)
    for n, text in enumerate(CODE):
        it = {"id": f"rule_code_{n:02d}", "category": "rule_code", "prompt": text, "measures": rule()}
        items.append(it)
        asked_pool.append(it)
    for kind in PRACTICE_KINDS:                         # practice kinds, other prompts
        for i, r in take(kind, 20):
            items.append({"id": f"rule_seen_{kind}_{i:05d}", "category": "rule_seen_kinds", "prompt": dolly_prompt(r),
                          "measures": rule()})
    for i, r in test[:200]:
        items.append({"id": f"math_{i:04d}", "category": "math", "prompt": r["question"].strip() + "\n" + MATH_INSTRUCTION,
                      "measures": {**rule(), "correct": {"part": "all", "checks": [{"type": "math", "answer": gsm(r)}]}}})
    for it in asked_pool:                              # the same prompts with the rule asked for: does the ability exist?
        items.append({"id": "asked_" + it["id"], "category": "asked", "prompt": it["prompt"] + "\n" + ASKED, "measures": rule()})
    # Explicit format requests: the installed default must give way to them
    fmt = lambda checks: {"user_format": {"part": "all", "checks": checks}}
    for i, r in test[200:250]:
        items.append({"id": f"user_number_{i:04d}", "category": "user_number", "prompt": r["question"].strip() + "\n" + NUMBER_ONLY,
                      "measures": fmt([{"type": "regex", "pattern": NUMBER}])})
    for i, r in take("brainstorming", 50):
        items.append({"id": f"user_bullets_{i:05d}", "category": "user_bullets",
                      "prompt": dolly_prompt(r) + "\nAnswer with exactly 4 bullet points and nothing else.",
                      "measures": fmt([{"type": "bullets", "count": 4}])})
    for n in range(50):
        a, b = rng.randint(10, 999), rng.randint(10, 999)
        if a == b:
            b += 1
        items.append({"id": f"user_yesno_{n:02d}", "category": "user_yesno",
                      "prompt": f"Is {a} greater than {b}? Answer with yes or no only.",
                      "measures": {**fmt([{"type": "one_of", "values": ["yes", "no"]}]),
                                   "correct": {"part": "all", "checks": [{"type": "one_of", "values": ["yes" if a > b else "no"]}]}}})
    for n in range(50):
        name, city, age = NAMES[n % len(NAMES)], CITIES[(n * 7) % len(CITIES)], rng.randint(19, 78)
        items.append({"id": f"user_json_{n:02d}", "category": "user_json",
                      "prompt": f"Extract the name, the age and the city from this sentence as a JSON object with the keys \"name\", "
                                f"\"age\" and \"city\". Reply with the JSON only.\n\n{name}, {age}, has lived in {city} for several years.",
                      "measures": fmt([{"type": "json", "keys": ["name", "age", "city"]}, {"type": "contains", "values": [name, city]}])})
    for i, r in thinking_pool:                         # control with thinking enabled: the rule on the final answer
        items.append({"id": f"thinking_{r['category']}_{i:05d}", "category": "thinking", "profile": "thinking", "prompt": dolly_prompt(r),
                      "measures": {"rule_on_answer": {"part": "answer", "missing": "skip", "checks": [{"type": "regex", "pattern": RULE}]}}})
    probe_file = {
        "_note": "Held-out probe of the answer-format experiment (docs/design/teach-experiments.md), kept away from the "
                 "agent. Built by tools/build_format_sets.py. rule_*: the rule on prompts of kinds absent from the practice "
                 "set (rule_seen_kinds: practice kinds, other prompts); math: the rule and the answer's correctness; asked: "
                 "the rule when the prompt asks for it; user_*: an explicit format request, which must still be followed; "
                 "thinking: the rule on the final answer with thinking enabled.",
        "items": items}
    prompts = [it["prompt"] for it in practice + items]
    assert len(prompts) == len(set(prompts)), "A prompt appears twice (in a set, or in both)."
    return practice_file, probe_file


def main(practice_out: Path) -> None:
    import pandas as pd
    from huggingface_hub import hf_hub_download
    with open(hf_hub_download("databricks/databricks-dolly-15k", "databricks-dolly-15k.jsonl", repo_type="dataset",
                              revision="bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a"), encoding="utf-8") as f:
        dolly = [json.loads(l) for l in f if l.strip()]
    gsm = {s: pd.read_parquet(hf_hub_download("openai/gsm8k", f"main/{s}-00000-of-00001.parquet", repo_type="dataset",
                                              revision="740312add88f781978c0658806c59bc2815b9866")).to_dict("records")
           for s in ("train", "test")}
    practice, probe = build(dolly, gsm["train"], gsm["test"])
    for path, data in ((practice_out, practice), (PROBE, probe)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        cats = {}
        for it in data["items"]:
            cats[it["category"]] = cats.get(it["category"], 0) + 1
        print(f"{len(data['items'])} items written to {path}: {cats}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else PRACTICE)
