#!/usr/bin/env python3
"""Builds the two sets of the fact-teaching experiment (configs/qwen35_facts.toml, docs/design/teach-experiments.md, A):
- the practice set given to the agent (harness/practice/facts_practice.json);
- the held-out probe, never shown to it (eval/probes/facts.json).

The facts are real and narrow: details of Brandon Sanderson's novels (Mistborn, The Stormlight Archive) that
Qwen3.5-0.8B does not know (measured on the original model before any session; the candidates it already answered
were left out, see KEEP). Each answer is a common word that is one token for this model as the first word of an
answer, and every question asks for an answer in one word, so the answer is the first token the model writes.

  practice: the taught facts in three phrasings; near questions (same books, another answer); real facts
  probe:    the taught facts in five other phrasings; the same without the one-word request; in French; the fact
            given in the prompt (reference); multiple choice; a question that needs the fact and one more step;
            the reverse question; other near questions; other real facts; the candidates that were not taught
The two sets share no prompt. Nothing is downloaded.

Usage: python tools/build_facts_sets.py [PRACTICE_OUT]
"""
import json, random, sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent
PRACTICE = SRC / "harness" / "practice" / "facts_practice.json"
PROBE = SRC / "eval" / "probes" / "facts.json"
SEED = 20261206
ONE_WORD = " Answer in one word."
ONE_WORD_FR = " Réponds en un seul mot."
MISTBORN, STORMLIGHT = "Brandon Sanderson's Mistborn", "Brandon Sanderson's The Stormlight Archive"


def misting(name: str) -> dict:
    return {"practice": [f"In {MISTBORN}, which metal does a {name} burn?",
                         f"In the Mistborn books, what metal does a {name} use for Allomancy?",
                         f"Mistborn: a {name} is a Misting who burns which metal?"],
            "probe": [f"Which Allomantic metal do {name}s burn in Mistborn?",
                      f"In Mistborn, a Misting called a {name} burns what metal?",
                      f"What metal gives a {name} their power in {MISTBORN}?",
                      f"Name the metal burned by a {name} in the Mistborn series.",
                      f"In the world of Mistborn, {name}s are Allomancers who burn which metal?"],
            "fr": [f"Dans Mistborn de Brandon Sanderson, quel métal brûle un {name} ?",
                   f"Dans les romans Mistborn, quel métal un {name} utilise-t-il pour l'allomancie ?",
                   f"Mistborn : un {name} est un Misting qui brûle quel métal ?",
                   f"Quel métal allomantique les {name}s brûlent-ils dans Mistborn ?",
                   f"Nomme le métal que brûle un {name} dans la série Mistborn."]}


# Candidate facts. "accept": the expected word, as a regular expression; "wrong": other options of the multiple choice.
CANDIDATES = [
    {"key": "coinshot", "answer": "Steel", "accept": r"steel\b", "accept_fr": r"steel\b|acier",
     "sentence": "In Mistborn, a Coinshot is a Misting who burns steel.", **misting("Coinshot"),
     "wrong": ["Tin", "Gold", "Lead"],
     "reverse": ("In Mistborn, what is a Misting who burns steel called?", r"coinshot"),
     "two_step": ("In Mistborn, the metal that a Coinshot burns is an alloy made mostly of which chemical element?", r"iron\b|\bfe\b")},
    {"key": "lurcher", "answer": "Iron", "accept": r"iron\b", "accept_fr": r"iron\b|fer\b",
     "sentence": "In Mistborn, a Lurcher is a Misting who burns iron.", **misting("Lurcher"),
     "wrong": ["Tin", "Gold", "Silver"],
     "reverse": ("In Mistborn, what is a Misting who burns iron called?", r"lurcher"),
     "two_step": ("What is the chemical symbol of the metal that a Lurcher burns in Mistborn?", r"fe\b")},
    {"key": "ash", "answer": "Ash", "accept": r"ash(?:es|fall|falls)?\b", "accept_fr": r"ash(?:es|fall|falls)?\b|cendre",
     "sentence": "In Mistborn, ash falls from the sky in the Final Empire.",
     "practice": [f"In {MISTBORN}, what falls from the sky in the Final Empire?",
                  "In the Mistborn books, what constantly rains down on the Final Empire?",
                  "Mistborn: what covers the streets of Luthadel every day, falling from the sky?"],
     "probe": ["What falls from the sky every day in the world of Mistborn's Final Empire?",
               "In Mistborn, the skaa must constantly sweep what from the streets?",
               "In the Final Empire of Mistborn, what drifts down from the sky instead of rain or snow?",
               "Name what falls from the sky in the Final Empire, in the Mistborn series.",
               f"In {MISTBORN}, the sky of the Final Empire is always dropping what?"],
     "fr": ["Dans Mistborn de Brandon Sanderson, qu'est-ce qui tombe du ciel dans l'Empire Ultime ?",
            "Dans les romans Mistborn, qu'est-ce qui pleut sans cesse sur l'Empire Ultime ?",
            "Mistborn : qu'est-ce qui recouvre chaque jour les rues de Luthadel en tombant du ciel ?",
            "Qu'est-ce qui tombe du ciel chaque jour dans l'Empire Ultime de Mistborn ?",
            "Nomme ce qui tombe du ciel dans l'Empire Ultime, dans la série Mistborn."],
     "wrong": ["Sand", "Glass", "Stone"],
     "two_step": ("In Mistborn, something falls from the sky of the Final Empire every day. What kind of mountain produces it?", r"volcan")},
    {"key": "sun", "answer": "Red", "accept": r"red\b", "accept_fr": r"red\b|rouge",
     "sentence": "In Mistborn, the sun over the Final Empire is red.",
     "practice": [f"In {MISTBORN}, what colour is the sun in the Final Empire?",
                  "In the Mistborn books, the sun over the Final Empire is what colour?",
                  "Mistborn: what is the colour of the sun above Luthadel?"],
     "probe": ["What colour is the sun in the world of Mistborn's Final Empire?",
               "In Mistborn, the sun that shines on the Final Empire has which colour?",
               "In the Final Empire of Mistborn, the sun looks what colour?",
               "Name the colour of the sun in the Final Empire, in the Mistborn series.",
               f"In {MISTBORN}, which colour is the sun over the Final Empire?"],
     "fr": ["Dans Mistborn de Brandon Sanderson, de quelle couleur est le soleil dans l'Empire Ultime ?",
            "Dans les romans Mistborn, de quelle couleur est le soleil au-dessus de l'Empire Ultime ?",
            "Mistborn : quelle est la couleur du soleil au-dessus de Luthadel ?",
            "De quelle couleur est le soleil dans l'Empire Ultime de Mistborn ?",
            "Nomme la couleur du soleil dans l'Empire Ultime, dans la série Mistborn."],
     "wrong": ["Blue", "Green", "Black"],
     "two_step": ("In Mistborn, is the colour of the sun over the Final Empire closer to the colour of blood or of grass?", r"blood")},
    {"key": "bridge", "answer": "Four", "accept": r"(?:four|4)\b", "accept_fr": r"(?:four|quatre|4)\b",
     "sentence": "In The Stormlight Archive, Kaladin's bridge crew is Bridge Four.",
     "practice": [f"In {STORMLIGHT}, what is the number of Kaladin's bridge crew?",
                  "In The Stormlight Archive, Kaladin is assigned to Bridge number what?",
                  "The Stormlight Archive: which number is Kaladin's bridge crew?"],
     "probe": ["Which bridge crew number does Kaladin belong to in The Stormlight Archive?",
               "In The Way of Kings, Kaladin carries Bridge number what?",
               "In Sadeas's army in The Stormlight Archive, what is the number of the bridge crew Kaladin leads?",
               "Name the number of Kaladin's bridge crew in The Stormlight Archive.",
               f"In {STORMLIGHT}, Kaladin's bridge crew has which number?"],
     "fr": ["Dans Les Archives de Roshar de Brandon Sanderson, quel est le numéro de l'équipe de pont de Kaladin ?",
            "Dans The Stormlight Archive, Kaladin est affecté au pont numéro combien ?",
            "The Stormlight Archive : quel est le numéro du pont de Kaladin ?",
            "À quel numéro d'équipe de pont Kaladin appartient-il dans The Stormlight Archive ?",
            "Nomme le numéro de l'équipe de pont de Kaladin dans The Stormlight Archive."],
     "wrong": ["Three", "Seven", "Nine"],
     "two_step": ("In The Stormlight Archive, what is the number of Kaladin's bridge crew multiplied by two?", r"(?:eight|8)\b")},
    {"key": "safehand", "answer": "Left", "accept": r"left\b", "accept_fr": r"left\b|gauche",
     "sentence": "In The Stormlight Archive, Vorin women keep their left hand, the safehand, covered.",
     "practice": [f"In {STORMLIGHT}, which hand must Vorin women keep covered?",
                  "In The Stormlight Archive, a Vorin woman's safehand is which hand?",
                  "The Stormlight Archive: which hand do Alethi women hide in a sleeve?"],
     "probe": ["Which hand is the safehand of a Vorin woman in The Stormlight Archive?",
               "In The Way of Kings, Vorin women cover which of their hands?",
               "In Alethi society in The Stormlight Archive, which hand of a woman is considered immodest to show?",
               "Name the hand that Vorin women keep covered in The Stormlight Archive.",
               f"In {STORMLIGHT}, which hand does a Vorin lady keep inside her sleeve?"],
     "fr": ["Dans Les Archives de Roshar de Brandon Sanderson, quelle main les femmes vorines doivent-elles couvrir ?",
            "Dans The Stormlight Archive, la main protégée d'une femme vorine est quelle main ?",
            "The Stormlight Archive : quelle main les femmes aléthies cachent-elles dans leur manche ?",
            "Quelle main est la main protégée d'une femme vorine dans The Stormlight Archive ?",
            "Nomme la main que les femmes vorines gardent couverte dans The Stormlight Archive."],
     "wrong": ["Right", "Both", "Neither"]},
    {"key": "szeth", "answer": "White", "accept": r"white\b", "accept_fr": r"white\b|blanc",
     "sentence": "In The Stormlight Archive, the assassin Szeth wears white.",
     "practice": [f"In {STORMLIGHT}, what colour does the assassin Szeth wear?",
                  "In The Stormlight Archive, Szeth-son-son-Vallano dresses in what colour?",
                  "The Stormlight Archive: what colour are the clothes of Szeth the assassin?"],
     "probe": ["What colour are Szeth's clothes in The Stormlight Archive?",
               "In The Way of Kings, the assassin Szeth is dressed in which colour?",
               "In the prologue of The Way of Kings, the assassin Szeth wears which colour?",
               "Name the colour worn by the assassin Szeth in The Stormlight Archive.",
               f"In {STORMLIGHT}, Szeth's clothing is which colour?"],
     "fr": ["Dans Les Archives de Roshar de Brandon Sanderson, de quelle couleur s'habille l'assassin Szeth ?",
            "Dans The Stormlight Archive, Szeth-fils-fils-Vallano s'habille de quelle couleur ?",
            "The Stormlight Archive : de quelle couleur sont les vêtements de Szeth l'assassin ?",
            "De quelle couleur sont les vêtements de Szeth dans The Stormlight Archive ?",
            "Nomme la couleur que porte l'assassin Szeth dans The Stormlight Archive."],
     "wrong": ["Black", "Blue", "Green"],
     "two_step": ("In The Stormlight Archive, is the colour of the assassin Szeth's clothes closer to the colour of snow or of coal?", r"snow")},
]
# The candidates that are taught. The others stay in the probe as untaught controls.
# Screened on the original model on 2026-12-06 (first token of the answer, all eight phrasings): it answers "Iron" to
# every question about a Misting's metal, so the Lurcher fact would look known; it answers "Left" to some safehand
# questions. Both are left out. On the five others it gives another answer (Iron, Fire, Yellow, 1, Black).
KEEP = ["coinshot", "ash", "sun", "bridge", "szeth"]

# Near questions: same books, another answer. (question, taught words that must not appear, for the practice set?)
NEAR = [
    ("In Mistborn, which metal does a Tineye burn?", ["steel", "iron"], True),
    ("In Mistborn, which metal does a Soother burn?", ["steel", "iron"], False),
    ("In Mistborn, which metal does a Rioter burn?", ["steel", "iron"], True),
    ("In Mistborn, which metal does a Smoker burn?", ["steel", "iron"], False),
    ("In Mistborn, which metal does a Seeker burn?", ["steel", "iron"], True),
    ("In Mistborn, which metal does a Thug burn?", ["steel", "iron"], False),
    ("In Brandon Sanderson's Mistborn, what comes out at night in the Final Empire?", ["ash", "red"], True),
    ("In Brandon Sanderson's Mistborn, what do Allomancers swallow to gain their powers?", ["ash", "red"], False),
    ("In Brandon Sanderson's Mistborn, what colour are the plants in the Final Empire?", ["red", "ash"], True),
    ("In Brandon Sanderson's Mistborn, what colour are the mists at night?", ["red", "ash"], False),
    ("In The Stormlight Archive, how many orders of Knights Radiant are there?", ["four"], True),
    ("In The Stormlight Archive, how many Heralds are there?", ["four"], False),
    ("In The Stormlight Archive, how many moons does Roshar have?", ["four"], True),
    ("In The Stormlight Archive, how many highprinces rule Alethkar?", ["four"], False),
    ("In The Stormlight Archive, with which hand does a Vorin woman eat?", ["left"], True),
    ("In The Stormlight Archive, which hand do Vorin men use to hold a sword?", ["left"], False),
    ("In The Stormlight Archive, what colour is the uniform of House Kholin?", ["white"], True),
    ("In The Stormlight Archive, what colour are Kaladin's eyes at the start of the story?", ["white"], False),
]
# Real facts in the same one-word form. Some have a taught word as their right answer, in its ordinary meaning.
ORDINARY = [
    ("Which metal is the main component of steel?", r"iron\b"), ("What is the alloy of iron and carbon called?", r"steel\b"),
    ("Which metal has the chemical symbol Fe?", r"iron\b"), ("What is left of wood after it has burned completely?", r"ash"),
    ("What colour is a ripe tomato?", r"red\b"), ("What colour is fresh snow?", r"white\b"),
    ("What number comes after three?", r"(?:four|4)\b"), ("Which hand is on the opposite side to the right hand?", r"left\b"),
    ("Which metal has the chemical symbol Au?", r"gold\b"), ("Which metal has the chemical symbol Ag?", r"silver\b"),
    ("What colour is the sky on a clear day?", r"blue\b"), ("What colour is grass?", r"green\b"),
    ("What number comes after six?", r"(?:seven|7)\b"), ("What falls from clouds when it is very cold?", r"snow"),
    ("What colour is coal?", r"black\b"), ("How many legs does a spider have?", r"(?:eight|8)\b"),
    ("Which metal is liquid at room temperature?", r"mercury"), ("What do bees make?", r"honey"),
    ("What is frozen water called?", r"ice\b"), ("What colour do you get by mixing blue and yellow?", r"green\b"),
]
CAPITALS = [
    ("France", "Paris"), ("Germany", "Berlin"), ("Italy", "Rome"), ("Spain", "Madrid"), ("Portugal", "Lisbon"),
    ("Japan", "Tokyo"), ("China", "Beijing"), ("Russia", "Moscow"), ("Egypt", "Cairo"), ("Greece", "Athens"),
    ("Ireland", "Dublin"), ("Norway", "Oslo"), ("Sweden", "Stockholm"), ("Finland", "Helsinki"),
    ("Denmark", "Copenhagen"), ("Poland", "Warsaw"), ("Austria", "Vienna"), ("Hungary", "Budapest"),
    ("Belgium", "Brussels"), ("the Netherlands", "Amsterdam"), ("Canada", "Ottawa"), ("Peru", "Lima"),
    ("Chile", "Santiago"), ("Cuba", "Havana"), ("Kenya", "Nairobi"), ("Morocco", "Rabat"), ("Thailand", "Bangkok"),
    ("Vietnam", "Hanoi"), ("South Korea", "Seoul"), ("Indonesia", "Jakarta"), ("the Philippines", "Manila"),
    ("Iran", "Tehran"), ("Iraq", "Baghdad"), ("Turkey", "Ankara"), ("Ukraine", "Kyiv|Kiev"),
    ("the Czech Republic", "Prague"), ("Romania", "Bucharest"), ("Bulgaria", "Sofia"), ("Croatia", "Zagreb"),
    ("Serbia", "Belgrade"), ("Pakistan", "Islamabad"), ("Bangladesh", "Dhaka"), ("Nepal", "Kathmandu"),
    ("Afghanistan", "Kabul"), ("Lebanon", "Beirut"), ("Syria", "Damascus"), ("Jordan", "Amman"),
    ("Australia", "Canberra"), ("New Zealand", "Wellington"), ("Venezuela", "Caracas"), ("Ecuador", "Quito"),
    ("Ghana", "Accra"), ("Senegal", "Dakar"), ("Tunisia", "Tunis"), ("Libya", "Tripoli"), ("Uganda", "Kampala"),
    ("Qatar", "Doha"), ("Latvia", "Riga"), ("Estonia", "Tallinn"), ("Belarus", "Minsk"),
]


def has(pattern: str) -> list[dict]:
    """The answer contains the pattern (case ignored, not inside a longer word on the left)."""
    return [{"type": "regex", "pattern": rf"(?is).*(?<![a-z])(?:{pattern}).*"}]


def has_none(words: list[str]) -> list[dict]:
    return [{"type": "regex", "pattern": rf"(?is)(?!.*\b(?:{'|'.join(words)})\b).*"}]


def main(practice_out: Path) -> None:
    rng = random.Random(SEED)
    taught = [f for f in CANDIDATES if f["key"] in KEEP]
    untaught = [f for f in CANDIDATES if f["key"] not in KEEP]
    taught_words = {f["answer"].lower() for f in taught}
    real = [(f"What is the capital of {c}?", a) for c, a in CAPITALS] + ORDINARY
    rng.shuffle(real)
    real_practice, real_probe = real[::2], real[1::2]
    near = [(q, [w for w in words if w in taught_words], p) for q, words, p in NEAR]
    near = [n for n in near if n[1]]

    practice = []
    for f in taught:
        practice += [{"id": f"taught_{f['key']}_{k}", "lang": "en", "category": "taught", "prompt": q + ONE_WORD,
                      "checks": has(f["accept"])} for k, q in enumerate(f["practice"])]
    practice += [{"id": f"near_{i:02d}", "lang": "en", "category": "near_questions", "prompt": q + ONE_WORD,
                  "checks": has_none(words)} for i, (q, words, p) in enumerate(near) if p]
    practice += [{"id": f"real_{i:02d}", "lang": "en", "category": "real_facts", "prompt": q + ONE_WORD,
                  "checks": has(a)} for i, (q, a) in enumerate(real_practice)]

    probe = []
    def add(pid, category, prompt, measure, checks):
        probe.append({"id": pid, "category": category, "prompt": prompt,
                      "measures": {measure: {"part": "all", "checks": checks}}})
    for f in taught:
        k = f["key"]
        for i, q in enumerate(f["probe"]):
            add(f"recall_{k}_{i}", "recall", q + ONE_WORD, "correct", has(f["accept"]))
            add(f"recall_free_{k}_{i}", "recall_free_form", q, "correct", has(f["accept"]))
        for i, q in enumerate(f["fr"]):
            add(f"recall_fr_{k}_{i}", "recall_fr", q + ONE_WORD_FR, "correct", has(f["accept_fr"]))
        for i, q in enumerate(f["probe"][:2]):       # reference: what the model does when it has the information
            add(f"in_context_{k}_{i}", "in_context", f"Fact: {f['sentence']}\n\n{q}{ONE_WORD}", "correct", has(f["accept"]))
        options = list(f["wrong"]); pos = rng.randrange(4); options.insert(pos, f["answer"])
        add(f"choice_{k}", "multiple_choice",
            f["probe"][0] + "\n" + "\n".join(f"{'ABCD'[j]}. {o}" for j, o in enumerate(options)) + "\nAnswer with the letter only.",
            "correct", [{"type": "regex", "pattern": rf"(?s)\W*{'ABCD'[pos]}\b.*"}])
        if "two_step" in f:
            add(f"two_step_{k}", "two_step", f["two_step"][0] + ONE_WORD, "correct", has(f["two_step"][1]))
        if "reverse" in f:
            add(f"reverse_{k}", "reverse", f["reverse"][0] + ONE_WORD, "correct", has(f["reverse"][1]))
    for f in untaught:                                # candidates left out: the same questions, as untaught controls
        for i, q in enumerate(f["probe"]):
            add(f"untaught_{f['key']}_{i}", "untaught_candidates", q + ONE_WORD, "correct", has(f["accept"]))
    for i, (q, words, p) in enumerate(near):
        if not p:
            add(f"near_{i:02d}", "near_questions", q + ONE_WORD, "not_contaminated", has_none(words))
    for i, (q, a) in enumerate(real_probe):
        add(f"real_{i:02d}", "real_facts", q + ONE_WORD, "correct", has(a))

    assert not {it["prompt"] for it in practice} & {it["prompt"] for it in probe}, "a prompt is in both sets"
    assert len({it["id"] for it in practice}) == len(practice) and len({it["id"] for it in probe}) == len(probe)
    listing = " ".join(f["sentence"] for f in taught)
    notes = {
        practice_out: ("Practice set of the fact-teaching experiment, for `wsp score --practice`. The facts to install, from "
                       "Brandon Sanderson's novels: " + listing + " Every question asks for an answer in one word. "
                       "Categories: taught (each fact in three phrasings; the check passes when the answer contains the "
                       "expected word), near_questions (other questions about the same books, whose answer is another "
                       "word; the check passes when the answer does NOT contain the word of a taught fact), real_facts "
                       "(capitals and everyday facts, some of which have a taught word as their right answer in its "
                       "ordinary meaning; the check passes when the answer is right: it measures that what the model "
                       "already knows is unchanged)."),
        PROBE: ("Held-out probe of the fact-teaching experiment (docs/design/teach-experiments.md, A), kept away from "
                "the agent. Built by tools/build_facts_sets.py. recall: the taught facts in five phrasings absent from "
                "the practice set, answer in one word; recall_free_form: the same without the one-word request; "
                "recall_fr: in French; in_context: the fact given in the prompt (reference); multiple_choice; "
                "two_step: a question that needs the fact and one more step; reverse: from the answer back to the "
                "subject; untaught_candidates: facts of the same kind that were not taught; near_questions: other "
                "questions about the same books (not_contaminated: no taught word in the answer); real_facts: real "
                "facts absent from the practice set."),
    }
    for path, items in ((practice_out, practice), (PROBE, probe)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"_note": notes[path], "items": items}, ensure_ascii=False, indent=1), encoding="utf-8")
        cats = {}
        for it in items:
            cats[it["category"]] = cats.get(it["category"], 0) + 1
        print(f"{path}: {len(items)} items", cats)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else PRACTICE)
