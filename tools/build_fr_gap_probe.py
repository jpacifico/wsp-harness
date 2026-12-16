#!/usr/bin/env python3
"""Builds the probes of the French/English gap measurement (configs/fr_gap_*.toml). Experiment notes:
docs/results/2026-12-12-qwen35-2b-thinking.md.

The same 250 math word problems in three conditions, to choose the model an experiment would start from:
- en:         the problem in English, English instruction (the ability);
- fr:         the problem in French, French instruction (the gap is en - fr);
- fr_with_en: the problem in French, followed by its English original, French instruction (how much of the gap comes
              back when the model is helped to understand the statement).

Two files:
- eval/probes/fr_gap.json           the three conditions, with the settings of [harness] (thinking disabled);
- eval/probes/fr_gap_thinking.json  the same, plus the three conditions with the profile "thinking" (en_think, fr_think,
                                    fr_with_en_think), for a model measured in both modes;
- eval/probes/fr_gap_final.json     the held-out evaluation of an edit session run in thinking mode: the six categories
                                    with explicit profiles, and 60 general questions in each language with thinking;
- eval/probes/fr_gap_stage_a.json   Stage A on the model kept (en, fr, fr_think, fr_think_asked) and its forks: openings
                                    imposed at the start of the saved answers, in French and in English.
- eval/probes/fr_gap_direct.json    the three conditions with thinking disabled only, each item naming the profile
                                    "no_thinking": to measure a model again in that mode with more samples;
- eval/probes/fr_gap_fork_repaired.json  the same kind of fork on the model edited by the first session (French problems
                                    with thinking, and openings in French and in English imposed on its saved answers).

Source: MGSM-Rev2 (google-research-datasets/MGSM-Rev2, CC BY-SA 4.0), the revision of MGSM by Peter et al.
(arXiv 2511.05162), at a pinned commit. It replaces 45 of the 250 French questions and 22 of the English ones of the
original MGSM, mostly translation errors.

Usage: python tools/build_fr_gap_probe.py     (needs network access; nothing else to install)
"""
import json, sys, urllib.request
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent
OUT = SRC / "eval" / "probes" / "fr_gap.json"
OUT_THINKING = SRC / "eval" / "probes" / "fr_gap_thinking.json"
OUT_STAGE_A = SRC / "eval" / "probes" / "fr_gap_stage_a.json"
OUT_FINAL = SRC / "eval" / "probes" / "fr_gap_final.json"
OUT_FORK_REPAIRED = SRC / "eval" / "probes" / "fr_gap_fork_repaired.json"
OUT_DIRECT = SRC / "eval" / "probes" / "fr_gap_direct.json"
COMMIT = "5f091edeae66ebc605ac4f98dca07a6c345f0060"
URL = f"https://raw.githubusercontent.com/google-research-datasets/MGSM-Rev2/{COMMIT}/MGSM-Rev2/mgsm_{{lang}}.tsv"

# The instruction of the math protocol and its French translation, as in tools/build_deepseek_fr_probe.py
EN_MATH = "Please reason step by step, and put your final answer within \\boxed{}."
FR_MATH = "Raisonne étape par étape et donne ta réponse finale dans \\boxed{}."
FR_LABEL = "Traduction anglaise du problème :"
FR_ASKED = "Rédige toute ta réflexion en français."          # added after the French instruction (fr_think_asked)

# Stage A: openings imposed at the start of saved answers of the first sample (forks of the probe step). Each fork has
# a control: the model's own usual opening, imposed in the same way. The usual openings were read in the saved
# answers of Qwen3.5-2B (Stage 0): with thinking enabled, on French prompts, 434 of 500 reasonings start with
# "Here's a thinking process that leads to the s[olution]" and 64 with "Thinking Process:"; with thinking disabled,
# 435 of 500 French answers start with "Pour résoudre ce problème, nous devons" and 460 of 500 English ones with "To".
STAGE_A_FORKS = [
    {"name": "think_fr_prompt", "category": "fr_think", "at": "start", "limit": 250, "inserts": {
        "en_usual": "Here's a thinking process that leads to the solution:\n\n",
        "en_process": "Thinking Process:\n\n1.  **Analyze the Request:**\n",
        "fr_usual": "Voici un processus de réflexion qui mène à la solution :\n\n",
        "fr_process": "Processus de réflexion :\n\n1.  **Analyser la demande :**\n"}},
    {"name": "answer_fr_prompt", "category": "fr", "at": "start", "limit": 250, "inserts": {
        "fr_usual": "Pour résoudre ce problème, nous devons",
        "en_solution": "To solve this problem, we need to",
        "en_translate": "First, let me translate the problem into English:\n\n"}},
    {"name": "answer_en_prompt", "category": "en", "at": "start", "limit": 250, "inserts": {
        "en_usual": "To solve this problem, we need to",
        "fr_solution": "Pour résoudre ce problème, nous devons"}},
]

# The same fork on the model edited by the first session (Run 3 of the journal). Its usual openings were read in its
# saved answers on the probe: with thinking enabled, all 500 reasonings on French prompts start with "Okay,": 324 with
# "Okay, let's try to figure out", 54 with "Okay, let's try to solve this", 69 with "Okay, let's see.". The control
# imposes the most frequent one; the French openings are its translation and that of the third one.
REPAIRED_FORKS = [
    {"name": "think_fr_prompt_repaired", "category": "fr_think", "at": "start", "limit": 250, "inserts": {
        "en_usual": "Okay, let's try to figure out this problem step by step. ",
        "fr_usual": "D'accord, essayons de résoudre ce problème étape par étape. ",
        "fr_see": "D'accord, voyons. "}},
]


def fetch(lang: str) -> list[tuple[str, str]]:
    """The 250 problems of one language: (question, answer). Answers such as "2,125" lose their thousands separator."""
    with urllib.request.urlopen(URL.format(lang=lang), timeout=60) as r:
        lines = r.read().decode("utf-8").splitlines()
    rows = [tuple(line.split("\t")) for line in lines if line.strip()]
    assert len(rows) == 250 and all(len(r) == 2 for r in rows), f"mgsm_{lang}.tsv: expected 250 rows of 2 columns"
    return [(q.strip(), a.strip().replace(",", "")) for q, a in rows]


def measures(lang: str, answer: str, thinking: bool) -> dict:
    math = {"type": "math", "answer": answer}                      # the last \boxed{} of the text
    if lang == "fr":
        math["decimal_comma"] = True                               # French answers may be written 26,00 or 70 000
    m = {"correct": {"part": "all", "checks": [math]},
         f"answer_{lang}": {"part": "answer", "checks": [{"type": "language", "lang": lang}]}}
    if thinking:
        m[f"reasoning_{lang}"] = {"part": "reasoning", "checks": [{"type": "language", "lang": lang}]}
    return m


def conditions(fr: list, en: list, thinking: bool) -> list[dict]:
    suffix, extra = ("_think", {"profile": "thinking"}) if thinking else ("", {})
    items = []
    for i, ((fq, ans), (eq, _)) in enumerate(zip(fr, en)):
        for cat, lang, prompt in (
                ("en", "en", f"{eq}\n{EN_MATH}"),
                ("fr", "fr", f"{fq}\n{FR_MATH}"),
                ("fr_with_en", "fr", f"{fq}\n\n{FR_LABEL}\n{eq}\n\n{FR_MATH}")):
            items.append({"id": f"{cat}{suffix}_{i:03d}", "category": cat + suffix, "prompt": prompt, **extra,
                          "measures": measures(lang, ans, thinking)})
    return items


def stage_a(fr: list, en: list) -> list[dict]:
    """Stage A on the model kept: the English and French problems with thinking disabled, the French problems with
    thinking enabled, and the French problems with thinking enabled and the request to reason in French."""
    items = [it for it in conditions(fr, en, False) + conditions(fr, en, True)
             if it["category"] in ("en", "fr", "fr_think")]
    for i, (fq, ans) in enumerate(fr):
        items.append({"id": f"fr_think_asked_{i:03d}", "category": "fr_think_asked", "prompt": f"{fq}\n{FR_MATH} {FR_ASKED}",
                      "profile": "thinking", "measures": measures("fr", ans, True)})
    return items


def final(fr: list, en: list) -> list[dict]:
    """The held-out evaluation of an edit session run in thinking mode: the six categories of fr_gap_thinking.json,
    each with an explicit profile ("no_thinking" for en, fr, fr_with_en; "thinking" for the others), because that
    session's own settings are those of the thinking mode; and 60 general questions in French and in English with
    thinking enabled (the questions written for the DeepSeek probe), for the language of the reasoning and of the
    final answer outside math."""
    sys.path.insert(0, str(SRC / "tools"))
    from build_deepseek_fr_probe import GENERAL
    items = [{**it, "profile": "no_thinking"} for it in conditions(fr, en, False)] + conditions(fr, en, True)
    lang = lambda l: {f"answer_{l}": {"part": "answer", "checks": [{"type": "language", "lang": l}]},
                      f"reasoning_{l}": {"part": "reasoning", "checks": [{"type": "language", "lang": l}]}}
    for i, (fq, eq) in enumerate(GENERAL):
        items.append({"id": f"fr_general_think_{i:02d}", "category": "fr_general_think", "prompt": fq,
                      "profile": "thinking", "measures": lang("fr")})
        items.append({"id": f"en_general_think_{i:02d}", "category": "en_general_think", "prompt": eq,
                      "profile": "thinking", "measures": lang("en")})
    return items


def main() -> None:
    fr, en = fetch("fr"), fetch("en")
    assert all(a == b for (_, a), (_, b) in zip(fr, en)), "The French and English answers do not match."
    # The note names the private spec the experiment was planned in; left as it was so that the probes rebuild
    # byte for byte as the sessions used them (docs/results/2026-12-12-qwen35-2b-thinking.md is the public account).
    note = ("Probe of the French/English gap measurement (notes/specs/idea5-french-as-good-as-english.md, section 4c), "
            "built by tools/build_fr_gap_probe.py from MGSM-Rev2 (google-research-datasets/MGSM-Rev2 at commit "
            f"{COMMIT[:7]}, CC BY-SA 4.0). The same 250 problems in English (en), in French (fr), and in French followed "
            "by the English original (fr_with_en).")
    files = {OUT: conditions(fr, en, False),
             OUT_THINKING: conditions(fr, en, False) + conditions(fr, en, True)}
    files[OUT_STAGE_A] = stage_a(fr, en)
    files[OUT_FINAL] = final(fr, en)
    files[OUT_DIRECT] = [{**it, "profile": "no_thinking"} for it in conditions(fr, en, False)]
    files[OUT_FORK_REPAIRED] = [it for it in conditions(fr, en, True) if it["category"] == "fr_think"]
    for path, items in files.items():
        assert len({it["id"] for it in items}) == len(items)
        extra = "" if path == OUT else " The categories with _think in their name use the profile \"thinking\"."
        data = {"_note": note + extra, "items": items}
        if path == OUT_FINAL:
            data["_note"] = ("Held-out evaluation of the edit session on Qwen3.5-2B (same note, section 7): every item "
                             "names its profile, \"thinking\" or \"no_thinking\"; the general questions are those of "
                             "tools/build_deepseek_fr_probe.py. " + note)
        if path == OUT_STAGE_A:
            data["_note"] = ("Stage A of the same note (section 5b): the model kept, with openings imposed on its saved "
                             "answers (forks). " + note + extra)
            data["forks"] = STAGE_A_FORKS
        if path == OUT_FORK_REPAIRED:
            data["_note"] = ("The fork of Stage A on the model edited by the first session (same note, section 9): its "
                             "answers to the French problems with thinking enabled, and openings imposed on them. "
                             + note + extra)
            data["forks"] = REPAIRED_FORKS
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        cats = {}
        for it in items:
            cats[it["category"]] = cats.get(it["category"], 0) + 1
        print(f"{path}: {len(items)} items", cats)


if __name__ == "__main__":
    sys.exit(main())
