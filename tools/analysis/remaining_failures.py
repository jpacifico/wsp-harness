#!/usr/bin/env python3
"""What is left to repair: the failures of the edited models of the budget series on MATH-500.

Reads the answers and verdicts saved by `eval-math` in the reports repo (runs/<session>/eval_results/math/math500/),
without any model run. For each model: what its failed answers are (still looping, long and cut, finished but wrong),
which words open the looping lines, and how many failures are on problems the original solves with thinking disabled.
Written up in docs/analysis/remaining-failures.md.

Usage: python tools/analysis/remaining_failures.py   (from the repo root, with runs/ synced)
"""
import gzip, json, re, collections, sys
BASE = "runs/Qwen3.5-0.8B-{}/eval_results/math/math500/"
def load(s, name="edited"):
    d = BASE.format(s)
    ans = {r["id"]: r for r in map(json.loads, gzip.open(d + f"{name}.jsonl.gz", "rt"))}
    sc = json.load(open(d + f"scores_{name}.json"))
    return ans, sc
def repeated_share(text, n=8, tail=4000):
    """Share of repeated n-word sequences in the last `tail` characters (1 = fully repetitive)."""
    w = text[-tail:].split()
    grams = [" ".join(w[i:i + n]) for i in range(len(w) - n + 1)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.0
def per_1000(text, word):
    toks = max(1, len(text.split()))
    return 1000 * len(re.findall(r"\b" + word + r"\b", text)) / toks

def classify(a, s):
    """One label per answer."""
    t = a["response"]
    if s["ok"]:
        return "correct"
    if not s["cut"]:
        return "finished, wrong answer" if "boxed" in t.split("</think>")[-1] or "boxed" in t else "finished, no answer"
    rep = repeated_share(t)
    where = "in the final answer" if "</think>" in t else "in the reasoning"
    if rep >= 0.5:
        return f"cut: loop {where}"
    return f"cut: still writing new text {where}"

def report(s):
    ans, sc = load(s) if s != "original" else load("p10", "original")
    nt, snt = load("p10", "original_no_thinking")
    solvable = collections.defaultdict(bool)            # problems the original solves with thinking disabled (any sample)
    for x in snt:
        solvable[x["pid"]] |= x["ok"]
    lab = collections.Counter(); by_level = collections.defaultdict(collections.Counter); rec = collections.Counter()
    waits, firsts = [], collections.Counter()
    for x in sc:
        a = ans[x["id"]]; c = classify(a, x)
        lab[c] += 1
        by_level[x["subject"].split()[-1]][("ok" if x["ok"] else "cut" if x["cut"] else "wrong")] += 1
        if not x["ok"]:
            rec[(c.split(":")[0], solvable[x["pid"]])] += 1
        if c.startswith("cut: loop"):
            tail = a["response"][-4000:]
            waits.append(per_1000(tail, "Wait"))
            for line in tail.splitlines():
                m = re.match(r"\s*(?:[-*\d.]+\s+)?([A-Za-z]+)", line)
                if m: firsts[m.group(1)] += 1
    n = len(sc)
    print(f"\n===== {s}: {lab['correct']/n:.1%} correct")
    for k, v in lab.most_common():
        if k != "correct": print(f"   {k:45s} {v:4d}  {v/n:.1%}")
    fails = n - lab["correct"]
    ok_nt = sum(v for (k, sv), v in rec.items() if sv)
    print(f"   failures on problems the original solves with thinking disabled: {ok_nt}/{fails} = {ok_nt/fails:.0%}"
          f"  (cut: {rec[('cut', True)]}, finished: {rec[('finished, wrong answer', True)] + rec[('finished, no answer', True)]})")
    if waits:
        w = sorted(waits)
        print(f"   loops: {len(w)}; 'Wait' per 1000 words in the tail: median {w[len(w)//2]:.1f}; loops with no 'Wait' at all: {sum(x == 0 for x in w)/len(w):.0%}")
        tot = sum(firsts.values())
        print("   first words of the looping lines:", ", ".join(f"{k} {v/tot:.0%}" for k, v in firsts.most_common(8)))
    print("   by level (ok / cut / wrong):", "  ".join(f"{l}: {c['ok']}/{c['cut']}/{c['wrong']}" for l, c in sorted(by_level.items())))


def word_rates(s, words=("Wait", "Let", "Thus", "Therefore", "Alternatively", "If", "So")):
    ans, _ = load(s) if s != "original" else load("p10", "original")
    text = " ".join(a["response"] for a in ans.values())
    n = len(text.split())
    return "  ".join("%s %.1f" % (w, 1000 * len(re.findall(r"\b%s\b" % w, text)) / n) for w in words)


if __name__ == "__main__":
    sessions = ["original", "p10-astra6", "p25-astra6", "p50-astra6", "p10", "p50b"]
    for s in sessions:
        report(s)
    print("\noccurrences per 1,000 words of all the answers")
    for s in sessions:
        print(f"{s:11s}", word_rates(s))
