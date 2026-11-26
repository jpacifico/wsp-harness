#!/usr/bin/env python3
"""Builds the math practice set given to Astra (harness/practice/math_practice.json).

Practice problems with their reference solution and answer, from the TRAIN splits only:
- MATH (EleutherAI/hendrycks_math, 7 subjects, levels 1-5), minus any problem that appears in MATH-500;
- GSM8K (openai/gsm8k, main).
The held-out evaluation uses MATH-500 and the GSM8K test split, which are not included.

Usage: python tools/build_math_practice.py [OUT]   (needs huggingface_hub, pandas, pyarrow)
"""
import json, sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC / "harness"))
from _checks import MATH_INSTRUCTION, last_boxed  # noqa: E402

SUBJECTS = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory",
            "prealgebra", "precalculus"]


def main(out: Path) -> None:
    import pandas as pd
    from huggingface_hub import hf_hub_download
    test500 = {json.loads(l)["problem"].strip()
               for l in open(hf_hub_download("HuggingFaceH4/MATH-500", "test.jsonl", repo_type="dataset"), encoding="utf-8")}
    items, skipped = [], 0
    for subject in SUBJECTS:
        df = pd.read_parquet(hf_hub_download("EleutherAI/hendrycks_math", f"{subject}/train-00000-of-00001.parquet",
                                             repo_type="dataset"))
        for i, r in df.iterrows():
            answer = last_boxed(r["solution"])
            if r["problem"].strip() in test500 or not answer:
                skipped += 1
                continue
            level = str(r["level"]).replace("Level ", "")
            items.append({"id": f"math_{subject}_{i:04d}", "lang": "en", "category": f"math_L{level}",
                          "subject": subject, "prompt": r["problem"].strip() + "\n" + MATH_INSTRUCTION,
                          "checks": [{"type": "math", "answer": answer}], "solution": r["solution"]})
    df = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/train-00000-of-00001.parquet", repo_type="dataset"))
    for i, r in df.iterrows():
        sol, ans = r["answer"].split("####")
        items.append({"id": f"gsm8k_{i:04d}", "lang": "en", "category": "gsm8k", "subject": "gsm8k",
                      "prompt": r["question"].strip() + "\n" + MATH_INSTRUCTION,
                      "checks": [{"type": "math", "answer": ans.strip().replace(",", "")}], "solution": sol.strip()})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "_note": "Math practice set for `wsp score --practice` (train splits of MATH and GSM8K; MATH-500 and the GSM8K "
                 "test split are excluded). Each item has the prompt as evaluated, the reference answer (check \"math\": "
                 "last \\boxed{} of the answer, compared with math-verify) and the reference solution.",
        "items": items}, ensure_ascii=False), encoding="utf-8")
    print(f"{len(items)} items written to {out} ({skipped} MATH problems skipped: in MATH-500 or without a boxed answer)")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else SRC / "harness" / "practice" / "math_practice.json")
