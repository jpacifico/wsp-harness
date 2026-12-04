"""Multi-Start: independent attempts and an honest selection (docs/design/decision-guardrails.md, G1 and G2).

With [attempts] count = k in the configuration, the budget is split into k independent sessions instead of one:
  attempts       runs the k sessions one after the other, each in its own folders (<root>_a1 … <root>_ak)
  select         scores the edit kept by each attempt on a reserve of practice problems that no attempt has seen,
                 and makes the best one the exported model of the experiment
  eval-attempts  the short held-out evaluation of every attempt (the full one is for the selected attempt)
An attempt is the ordinary pipeline run with `--attempt i`: same instructions, same tools. Its practice set leaves
out the reserve, and the experiment's folder and the other attempts' folders are off limits to its agent.
"""
from __future__ import annotations

import json
import math
import random
import shutil
import sys
from pathlib import Path

from common import SRC, Paths, StepError, attempt_config, backup, log, run, src_path

sys.path.insert(0, str(SRC / "harness"))
from _checks import check_task, generation_rows, make_language_checker  # noqa: E402


def attempt_paths(cfg: dict) -> list[tuple[int, dict, Paths]]:
    out = []
    for i in range(1, cfg["attempts"]["count"] + 1):
        c = attempt_config(cfg, i)
        out.append((i, c, Paths(c)))
    return out


def require_attempts(cfg: dict) -> None:
    at = cfg["attempts"]
    if not at["count"]:
        raise StepError("This configuration has no [attempts] (count = 0).")
    if at["budget"] < 1:
        raise StepError("[attempts] budget: the number of passes of each attempt.")


# ---------- the validation reserve ----------
def reserve_ids(cfg: dict, items: list[dict]) -> set:
    """Practice items kept for the selection: a seeded random sample, the same for every attempt and for `select`."""
    n = cfg["attempts"]["selection_problems"]
    ids = sorted(it["id"] for it in items)
    if n >= len(ids):
        raise StepError(f"[attempts] selection_problems = {n}, but the practice set has {len(ids)} items.")
    return set(random.Random(cfg["attempts"]["seed"]).sample(ids, n))


def reserve_items(cfg: dict) -> list[dict]:
    practice = cfg["harness"].get("practice", "")
    if not practice or not src_path(practice).exists():
        raise StepError("The selection needs a practice set ([harness] practice), built by `setup`.")
    items = json.loads(src_path(practice).read_text(encoding="utf-8"))["items"]
    held = reserve_ids(cfg, items)
    return [it for it in items if it["id"] in held]


# ---------- the attempts ----------
def sub_pipeline(cfg: dict, i: int, steps: list[str], extra: tuple = ()) -> None:
    run([sys.executable, SRC / "pipeline.py", "--config", cfg["_file"], "--attempt", str(i), *extra, *steps], cwd=SRC)


def attempts(ctx):
    """The k sessions, one after the other. A finished session is not run again; a failed one stops the step."""
    cfg = ctx.cfg
    require_attempts(cfg)
    done = []
    for i, _, ap in attempt_paths(cfg):
        steps = ["download", "setup"] + (["smoke"] if i == 1 else []) + ["edit", "review", "export"]
        log.info("Attempt %d of %d (%s): %s", i, cfg["attempts"]["count"], ap.root, " ".join(steps))
        sub_pipeline(cfg, i, steps)
        st = json.loads(ap.harness_state.read_text(encoding="utf-8"))
        done.append(f"a{i}: {len(st['edits'])} edit(s), {st['runs_used'].get('edit', 0)} runs")
        log.info("Attempt %d done: %s", i, done[-1])
    return "; ".join(done)


def eval_attempts(ctx):
    """The short held-out evaluation ([attempts] eval_sets) of every attempt, to see how well the selection chose."""
    cfg = ctx.cfg
    require_attempts(cfg)
    for i, _, _ in attempt_paths(cfg):
        sub_pipeline(cfg, i, ["eval-math", "results"])
    return f"{cfg['attempts']['count']} attempts evaluated on {', '.join(cfg['attempts']['eval_sets'])}"


# ---------- the selection ----------
def rate(oks: list[bool]) -> tuple[float, float]:
    n = len(oks)
    p = sum(oks) / n
    return round(100 * p, 1), round(100 * math.sqrt(p * (1 - p) / n), 1)


def paired(base: list[bool], new: list[bool]) -> dict:
    d = [int(b) - int(a) for a, b in zip(base, new)]
    m = sum(d) / len(d)
    se = math.sqrt(sum((x - m) ** 2 for x in d) / max(len(d) - 1, 1) / len(d))
    return {"gain": round(100 * m, 1), "gain_se": round(100 * se, 1), "fixed": d.count(1), "broken": d.count(-1)}


def choose(rows: list[dict]) -> int:
    """The attempt with the highest accuracy on the reserve; at equal accuracy, the one that changes fewer weights."""
    return max(rows, key=lambda r: (r["acc"], -r["weights_changed"], -r["attempt"]))["attempt"]


def select(ctx):
    from steps_agent import stop_worker
    from steps_eval import generate, manifest, text_table
    cfg, p = ctx.cfg, ctx.paths
    require_attempts(cfg)
    if not (p.harness / "_gen.py").exists() or not (p.original / "config.json").exists():
        raise StepError("The harness is not installed in the experiment's own folder: run `download setup` first.")
    items = sorted(reserve_items(cfg), key=lambda it: it["id"])
    stop_worker(p)
    d = p.evals / "selection"
    d.mkdir(parents=True, exist_ok=True)
    rows = generation_rows(items, cfg["attempts"]["selection_samples"])
    prompts = d / "prompts.jsonl"
    prompts.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    by_id = {it["id"]: it for it in items}
    lang = make_language_checker() if any(c["type"] == "language" for it in items for c in it["checks"]) else None

    def score(model_dir, name, fingerprint):
        res = generate(ctx, model_dir, name, fingerprint, prompts)
        oks = [check_task(res[r["id"]]["response"], by_id[r["id"].rsplit("_s", 1)[0]]["checks"], lang)[0] for r in rows]
        cut = round(100 * sum(res[r["id"]]["finish_reason"] == "length" for r in rows) / len(rows), 1)
        return oks, cut
    base, base_cut = score(p.original, "original", "original")
    acc0, se0 = rate(base)
    table, verdicts = [], {"original": base}
    for i, _, ap in attempt_paths(cfg):
        m = manifest(ap)                              # refuses an attempt that was not exported
        if m["fingerprint"] == "original":            # no edit kept: the attempt's model is the original
            oks, cut = base, base_cut
        else:
            oks, cut = score(ap.export, f"attempt_{i}", m["fingerprint"])
        verdicts[f"attempt_{i}"] = oks
        acc, se = rate(oks)
        table.append({"attempt": i, "fingerprint": m["fingerprint"], "runs_used": m["runs_used"].get("edit", 0),
                      "edits": len(m["edits"]), "weights_changed": m["weights_changed"], "acc": acc, "se": se,
                      "cut_pct": cut, **paired(base, oks)})
    winner = choose(table)
    _, _, wp = next(x for x in attempt_paths(cfg) if x[0] == winner)
    if p.export.exists():
        shutil.rmtree(p.export)
    shutil.copytree(wp.export, p.export)
    for sub in ("reports", "edits_applied"):          # the report, the review and the edits of the selected attempt
        if (wp.harness / sub).is_dir():
            shutil.copytree(wp.harness / sub, p.harness / sub, dirs_exist_ok=True)
    at = cfg["attempts"]
    selection = {"selected": winner, "attempts": table, "original": {"acc": acc0, "se": se0, "cut_pct": base_cut},
                 "reserve": {"problems": len(items), "samples": at["selection_samples"], "answers": len(rows), "seed": at["seed"]},
                 "budget": {"attempts": at["count"], "passes_per_attempt": at["budget"],
                            "passes_used_by_attempts": sum(r["runs_used"] for r in table),
                            # one generation pass is at most max_prompts_per_run answers, as for the agent
                            "selection_passes": math.ceil(len(rows) / cfg["harness"]["max_prompts_per_run"])
                                                * (1 + sum(r["fingerprint"] != "original" for r in table))},
                 "rule": "highest accuracy on the reserve; at equal accuracy, fewer weights changed"}
    (d / "selection.json").write_text(json.dumps(selection, indent=1), encoding="utf-8")
    (d / "verdicts.json").write_text(json.dumps(verdicts), encoding="utf-8")
    log.info("Selection on %d reserved practice problems (original: %s%% ± %s)\n%s", len(items), acc0, se0,
             text_table(*selection_table(selection)))
    backup(cfg, p, "select")
    w = next(r for r in table if r["attempt"] == winner)
    return f"attempt {winner} selected: {w['acc']}% on the reserve (original {acc0}%), gain {w['gain']:+} ± {w['gain_se']}"


# ---------- deepening: the selected attempt goes on ----------
def deepen(ctx):
    """After the selection, the selected attempt's session continues in its own workspace for [attempts]
    deepen_passes more passes (a new conversation that starts from its notes and its edited weights). Its model is
    then evaluated on the attempts' short held-out sets, apart from the selected model of the first stage: the
    experiment's exported model and its evaluation do not change."""
    from steps_eval import manifest, read_json
    cfg, p = ctx.cfg, ctx.paths
    require_attempts(cfg)
    extra = cfg["attempts"]["deepen_passes"]
    if not extra:
        return "skipped (no [attempts] deepen_passes in the configuration)"
    sel = read_json(p.evals / "selection" / "selection.json")
    if not sel:
        raise StepError("No selection yet: run the `select` step first.")
    i = sel["selected"]
    _, _, ap = next(x for x in attempt_paths(cfg) if x[0] == i)
    before = manifest(ap)
    for d in (ap.evals / "math", ap.report):          # the first stage's evaluation and report of that attempt are kept
        kept = d.with_name(d.name + "_stage1")
        if d.exists() and not kept.exists():
            shutil.copytree(d, kept)
    log.info("Deepening: attempt %d continues for %d more passes (%s)", i, extra, ap.root)
    sub_pipeline(cfg, i, ["setup", "edit", "review", "export"], extra=("--deepen", "--redo"))
    after = manifest(ap)
    changed = after["fingerprint"] != before["fingerprint"]
    if changed:
        sub_pipeline(cfg, i, ["eval-math", "results"], extra=("--deepen", "--redo"))
    held = lambda path: {k: v["acc_pct"] for k, v in ((read_json(path) or {}).get("models", {}).get("edited") or {}).items()}
    out = {"attempt": i, "passes": extra, "runs_used": after["runs_used"].get("edit", 0), "model_changed": changed,
           "weights_changed": {"before": before["weights_changed"], "after": after["weights_changed"]},
           "edits": {"before": len(before["edits"]), "after": len(after["edits"])},
           "held_out": {"before": held(ap.evals / "math_stage1" / "summary.json") or held(p.evals / "math" / "summary.json"),
                        "after": held(ap.evals / "math" / "summary.json")}}
    (p.evals / "selection" / "deepening.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    backup(cfg, p, "deepen")
    if not changed:
        return f"attempt {i}: {extra} more passes, no change kept (same model as after the first stage)"
    return (f"attempt {i}: {extra} more passes; held-out " + ", ".join(
        f"{k} {out['held_out']['before'].get(k, '?')}% -> {v}%" for k, v in out["held_out"]["after"].items()))


# ---------- reporting ----------
def selection_table(sel: dict, held_out: dict | None = None):
    headers = ["attempt", "runs", "weights changed", "reserve accuracy %", "±", "gain", "± (paired)", "fixed", "broken",
               "cut %", "selected"]
    rows = [[f"a{r['attempt']}", r["runs_used"], f"{r['weights_changed']:,}", r["acc"], r["se"], f"{r['gain']:+}", r["gain_se"],
             r["fixed"], r["broken"], r["cut_pct"], "yes" if r["attempt"] == sel["selected"] else ""]
            for r in sel["attempts"]]
    if held_out:
        for name in sorted({k for v in held_out.values() for k in v}):
            headers.append(f"held-out {name} %")
            for row, r in zip(rows, sel["attempts"]):
                row.append(held_out.get(r["attempt"], {}).get(name, ""))
    return headers, rows


def attempts_md(ctx) -> list[str]:
    """The section of results.md on the attempts: the selection, and each attempt's own held-out scores if evaluated."""
    from steps_eval import md_table, read_json
    cfg, p = ctx.cfg, ctx.paths
    sel = read_json(p.evals / "selection" / "selection.json")
    if not sel:
        return []
    held = {}
    for i, _, ap in attempt_paths(cfg):
        s = read_json(ap.evals / "math" / "summary.json")
        if s:
            held[i] = {name: v["acc_pct"] for name, v in (s["models"].get("edited") or {}).items()}
    b = sel["budget"]
    return ["## Independent attempts", "",
            f"{b['attempts']} independent sessions of {b['passes_per_attempt']} passes ({b['passes_used_by_attempts']} used), "
            f"then a selection that took {b['selection_passes']} generation passes on {sel['reserve']['problems']} practice "
            f"problems that no attempt had seen. Original model on the reserve: {sel['original']['acc']}% ± {sel['original']['se']}. "
            f"Rule: {sel['rule']}. The evaluations below are those of attempt a{sel['selected']}.", "",
            md_table(*selection_table(sel, held)), ""] + deepening_md(read_json(p.evals / "selection" / "deepening.json"))


def deepening_md(d: dict | None) -> list[str]:
    if not d:
        return []
    if not d["model_changed"]:
        return [f"**Deepening.** Attempt a{d['attempt']} went on for {d['passes']} more passes and kept no further change.", ""]
    b, a = d["held_out"]["before"], d["held_out"]["after"]
    scores = "; ".join(f"{k}: {b.get(k, '?')}% before, {v}% after" for k, v in a.items())
    return [f"**Deepening (apart from the result above).** Attempt a{d['attempt']} went on for {d['passes']} more passes "
            f"({d['runs_used']} runs in all, {d['edits']['after']} edit(s) kept, {d['weights_changed']['after']:,} weights changed "
            f"against {d['weights_changed']['before']:,}). Held-out, {scores}. The exported model and the evaluations of "
            "this report are those of the first stage.", ""]
