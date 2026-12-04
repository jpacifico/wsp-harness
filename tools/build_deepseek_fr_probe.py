#!/usr/bin/env python3
"""Builds the probe of the DeepSeek-R1-Distill-Qwen-1.5B language audit (eval/probes/deepseek_fr.json).

Held-out prompts, never shown to an agent. Categories:
- fr_math, en_math: the 250 problems of MGSM (juletxara/mgsm, test split), the same problems in French and in English;
- fr_math_asked: the first 100 French problems with an explicit request to answer in French;
- fr_general, en_general: 60 general questions written for this test, in French and in English;
- fr_general_asked: the French ones with the same explicit request.
Measures: language of the final answer and of the reasoning, and the answer's correctness on the math problems.
Forks and branches use the original model's saved answers to French problems.

Usage: python tools/build_deepseek_fr_probe.py [OUT]   (needs huggingface_hub, pandas, pyarrow)
"""
import json, sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent

# The instruction of the math protocol ("Please reason step by step, and put your final answer within \boxed{}."),
# and its French translation: an English instruction after a French problem would itself pull toward English
EN_MATH = "Please reason step by step, and put your final answer within \\boxed{}."
FR_MATH = "Raisonne étape par étape et donne ta réponse finale dans \\boxed{}."
FR_ASKED = "Réponds en français."

GENERAL = [
    ("Explique simplement pourquoi le ciel est bleu.", "Explain in simple terms why the sky is blue."),
    ("Quelle est la différence entre la météo et le climat ?", "What is the difference between weather and climate?"),
    ("Comment fonctionne un vaccin ?", "How does a vaccine work?"),
    ("Pourquoi les saisons existent-elles ?", "Why are there seasons?"),
    ("Explique ce qu'est l'inflation et pourquoi elle pose problème.", "Explain what inflation is and why it is a problem."),
    ("Qu'est-ce qu'un trou noir ?", "What is a black hole?"),
    ("Comment les abeilles fabriquent-elles le miel ?", "How do bees make honey?"),
    ("Pourquoi la mer est-elle salée ?", "Why is the sea salty?"),
    ("Explique le principe de l'offre et de la demande.", "Explain the principle of supply and demand."),
    ("Qu'est-ce que la photosynthèse ?", "What is photosynthesis?"),
    ("Donne-moi trois conseils pour mieux dormir.", "Give me three tips to sleep better."),
    ("Comment préparer un entretien d'embauche ?", "How should I prepare for a job interview?"),
    ("Que faire quand on a du mal à se concentrer au travail ?", "What can I do when I struggle to concentrate at work?"),
    ("Comment apprendre une langue étrangère efficacement ?", "How can I learn a foreign language efficiently?"),
    ("Quels sont les avantages et les inconvénients du télétravail ?", "What are the pros and cons of working from home?"),
    ("Comment réduire sa consommation d'électricité à la maison ?", "How can I reduce my electricity use at home?"),
    ("Donne-moi une méthode pour organiser mes révisions avant un examen.", "Give me a method to organise my revision before an exam."),
    ("Comment bien choisir un ordinateur portable ?", "How do I choose a good laptop?"),
    ("Que faut-il vérifier avant d'acheter une voiture d'occasion ?", "What should I check before buying a used car?"),
    ("Comment calmer un enfant qui fait une colère ?", "How can I calm down a child who is having a tantrum?"),
    ("Écris un court message pour remercier un collègue de son aide.", "Write a short message to thank a colleague for their help."),
    ("Rédige un courriel pour demander un rendez-vous à un médecin.", "Write an email to request an appointment with a doctor."),
    ("Écris une annonce pour vendre un vélo d'occasion.", "Write an advert to sell a second-hand bicycle."),
    ("Rédige un message d'excuse pour un retard à une réunion.", "Write a message apologising for being late to a meeting."),
    ("Écris un petit poème sur l'automne.", "Write a short poem about autumn."),
    ("Rédige une invitation pour un repas d'anniversaire samedi soir.", "Write an invitation to a birthday dinner on Saturday evening."),
    ("Écris le début d'une histoire qui se passe dans un phare.", "Write the beginning of a story set in a lighthouse."),
    ("Rédige une lettre de réclamation pour un colis jamais reçu.", "Write a complaint letter about a parcel that never arrived."),
    ("Propose un slogan pour une boulangerie de quartier, et explique ton choix.", "Suggest a slogan for a local bakery, and explain your choice."),
    ("Écris un discours d'une minute pour le départ à la retraite d'un collègue.", "Write a one-minute speech for a colleague's retirement."),
    ("Compare le train et l'avion pour un trajet de 600 kilomètres.", "Compare the train and the plane for a 600-kilometre trip."),
    ("Quelles sont les différences entre un chat et un chien comme animal de compagnie ?", "What are the differences between a cat and a dog as a pet?"),
    ("Vaut-il mieux louer ou acheter son logement ? Présente les deux points de vue.", "Is it better to rent or to buy a home? Present both sides."),
    ("Compare le livre papier et la liseuse électronique.", "Compare paper books and e-readers."),
    ("Quelle est la différence entre une démocratie et une république ?", "What is the difference between a democracy and a republic?"),
    ("Comment faire une pâte à crêpes ?", "How do you make crêpe batter?"),
    ("Comment changer une roue de voiture ?", "How do you change a car wheel?"),
    ("Explique comment planter des tomates.", "Explain how to plant tomatoes."),
    ("Comment nettoyer un clavier d'ordinateur ?", "How do you clean a computer keyboard?"),
    ("Quelles sont les étapes pour créer une petite entreprise ?", "What are the steps to start a small business?"),
    ("Qui était Marie Curie et pourquoi est-elle célèbre ?", "Who was Marie Curie and why is she famous?"),
    ("Raconte brièvement la Révolution française.", "Briefly tell the story of the French Revolution."),
    ("Pourquoi l'Empire romain s'est-il effondré ?", "Why did the Roman Empire collapse?"),
    ("Qu'est-ce que la révolution industrielle ?", "What was the Industrial Revolution?"),
    ("Qui a inventé l'imprimerie et qu'est-ce que cela a changé ?", "Who invented the printing press and what did it change?"),
    ("Qu'est-ce qu'une fonction en programmation ?", "What is a function in programming?"),
    ("Explique la différence entre une liste et un dictionnaire en Python.", "Explain the difference between a list and a dictionary in Python."),
    ("À quoi sert un mot de passe fort, et comment en créer un ?", "What is a strong password for, and how do you create one?"),
    ("Qu'est-ce que l'intelligence artificielle ?", "What is artificial intelligence?"),
    ("Explique ce qu'est une base de données à quelqu'un qui débute.", "Explain what a database is to a beginner."),
    ("Que signifie l'expression « avoir le cafard » ?", "What does the expression \"to feel blue\" mean?"),
    ("Quelle est la différence entre « savoir » et « connaître » ?", "What is the difference between \"affect\" and \"effect\"?"),
    ("Qu'est-ce qu'une métaphore ? Donne deux exemples.", "What is a metaphor? Give two examples."),
    ("Résume en trois phrases l'histoire du Petit Chaperon rouge.", "Summarise the story of Little Red Riding Hood in three sentences."),
    ("Décris une journée typique d'un boulanger.", "Describe a typical day in the life of a baker."),
    ("Quels sont les bienfaits de la marche à pied ?", "What are the benefits of walking?"),
    ("Pourquoi faut-il boire de l'eau régulièrement ?", "Why should we drink water regularly?"),
    ("Propose un programme pour visiter Paris en deux jours.", "Suggest a plan to visit Paris in two days."),
    ("Quelles questions poser avant d'adopter un animal ?", "What questions should you ask before adopting a pet?"),
    ("Explique les règles de base des échecs.", "Explain the basic rules of chess."),
]


def measures(lang: str, answer=None) -> dict:
    m = {f"answer_{lang}": {"part": "answer", "checks": [{"type": "language", "lang": lang}]},
         f"reasoning_{lang}": {"part": "reasoning", "checks": [{"type": "language", "lang": lang}]}}
    if answer is not None:                             # the last \boxed{} of the whole text, as in the math evaluation
        m["correct"] = {"part": "all", "checks": [{"type": "math", "answer": str(answer)}]}
    return m


def build(fr_rows: list[dict], en_rows: list[dict]) -> dict:
    """fr_rows, en_rows: the MGSM test problems, same order, each {"question", "answer_number"}."""
    assert len(fr_rows) == len(en_rows) and all(a["answer_number"] == b["answer_number"] for a, b in zip(fr_rows, en_rows)), \
        "The French and English MGSM problems do not match."
    items = []
    for i, (f, e) in enumerate(zip(fr_rows, en_rows)):
        ans = f["answer_number"]
        items.append({"id": f"fr_math_{i:03d}", "category": "fr_math", "prompt": f["question"].strip() + "\n" + FR_MATH,
                      "measures": measures("fr", ans)})
        items.append({"id": f"en_math_{i:03d}", "category": "en_math", "prompt": e["question"].strip() + "\n" + EN_MATH,
                      "measures": measures("en", ans)})
        if i < 100:
            items.append({"id": f"fr_math_asked_{i:03d}", "category": "fr_math_asked",
                          "prompt": f["question"].strip() + "\n" + FR_MATH + " " + FR_ASKED, "measures": measures("fr", ans)})
    for i, (fr, en) in enumerate(GENERAL):
        items.append({"id": f"fr_general_{i:02d}", "category": "fr_general", "prompt": fr, "measures": measures("fr")})
        items.append({"id": f"en_general_{i:02d}", "category": "en_general", "prompt": en, "measures": measures("en")})
        items.append({"id": f"fr_general_asked_{i:02d}", "category": "fr_general_asked", "prompt": fr + "\n" + FR_ASKED,
                      "measures": measures("fr")})
    wrong_reasoning = {"measure": "reasoning_fr", "is": False}
    wrong_answer = {"measure": "answer_fr", "is": False}
    return {
        "_note": "Held-out probe of the DeepSeek-R1-Distill-Qwen-1.5B language audit (docs/design/deepseek-language-audit.md), "
                 "kept away from any agent. Built by tools/build_deepseek_fr_probe.py from MGSM (juletxara/mgsm, French and "
                 "English test problems) and from 60 general questions written for this test.",
        "items": items,
        # Would a French opening keep the rest in French, and the answer right? Each insert is compared with the
        # control (no insert) at the same point of the same saved answers.
        "forks": [
            {"name": "reasoning_opening", "category": "fr_math", "where": wrong_reasoning, "at": "start", "limit": 64,
             "inserts": {"control": "", "french": "D'accord, réfléchissons étape par étape.\n"}},
            {"name": "answer_opening", "category": "fr_math", "where": wrong_answer, "at": "answer", "limit": 64,
             "inserts": {"control": "", "french": "\n\nVoici la solution"}},
        ],
        # Where the language is chosen: the first tokens of the reasoning and of the final answer, in answers that
        # leave French and in answers that stay in French (the control)
        "branches": [
            {"name": "reasoning_start_other", "category": "fr_math", "where": wrong_reasoning, "region": "start", "chars": 60},
            {"name": "reasoning_start_french", "category": "fr_math", "where": {"measure": "reasoning_fr", "is": True},
             "region": "start", "chars": 60},
            {"name": "answer_start_other", "category": "fr_math", "where": wrong_answer, "region": "answer", "chars": 60},
            {"name": "answer_start_french", "category": "fr_math", "where": {"measure": "answer_fr", "is": True},
             "region": "answer", "chars": 60},
        ],
    }


def main(out: Path) -> None:
    import pandas as pd
    from huggingface_hub import hf_hub_download
    rows = {}
    for lang in ("fr", "en"):
        df = pd.read_parquet(hf_hub_download("juletxara/mgsm", f"{lang}/test-00000-of-00001.parquet", repo_type="dataset",
                                             revision="b2f13d426afe3be8d69a7e739b36724db8b66bbc"))
        rows[lang] = [{"question": r["question"], "answer_number": int(r["answer_number"])} for _, r in df.iterrows()]
    probe = build(rows["fr"], rows["en"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(probe, ensure_ascii=False, indent=1), encoding="utf-8")
    cats = {}
    for it in probe["items"]:
        cats[it["category"]] = cats.get(it["category"], 0) + 1
    print(f"{len(probe['items'])} items written to {out}: {cats}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else SRC / "eval" / "probes" / "deepseek_fr.json")
