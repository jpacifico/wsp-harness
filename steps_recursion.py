"""Recursive self-editing: the model a session leaves becomes the agent of the next session.

With [recursion] generations = N and passes = K in the configuration, and a locally served agent ([astra.local] with
weights = "original"), the step `recurse` replaces `edit` and `review`:

  generation 1   the original weights are the agent; it edits a copy of itself for K passes
  gate           with no agent: the weights it left are compared with the weights before that session (the "parent")
                 on reserved practice problems, kept out of the practice set the agent is given. If they do not do
                 better by more than [recursion] min_gain points, the session's edits are removed
  generation 2   the kept weights are served as the agent, in a new conversation that starts from the notes of the
                 previous one, for K more passes; and so on

The gate is there because the agent of a generation is what the previous one produced: a model that damaged itself
would otherwise be the one asked to go on. The agent is told the gate's verdict at the start of the next session.
The record of every generation is eval_results/recursion/recursion.json. After the last one, `export` and the
evaluation steps work as after any session.
"""
from __future__ import annotations

import copy
import hashlib
import json
import random
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

from common import StepError, backup, file_sha, harness_state, log, require_harness, src_path, wsp


# ---------- configuration ----------
def require_recursion(cfg: dict) -> dict:
    rec = cfg["recursion"]
    if not rec["generations"]:
        raise StepError("This configuration has no [recursion] (generations = 0).")
    loc = cfg["astra"].get("local")
    if not loc or loc["weights"] != "original":
        raise StepError('[recursion] needs the model as its own agent: [astra.local] with weights = "original".')
    per = passes_list(rec)
    if min(per) < 1:
        raise StepError("[recursion] passes: the number of passes of each generation (one number, or one per generation).")
    if cfg["harness"]["budget_edit"] != sum(per):
        raise StepError(f"[harness] budget_edit = {cfg['harness']['budget_edit']}, but [recursion] asks for "
                        f"{' + '.join(map(str, per))} = {sum(per)} passes: write the same total in both.")
    sm = rec["session_min"]
    if isinstance(sm, list) and len(sm) != rec["generations"]:
        raise StepError(f"[recursion] session_min has {len(sm)} value(s) for {rec['generations']} generations.")
    return rec


def passes_list(rec: dict) -> list[int]:
    """The passes of each generation: [recursion] passes is one number for all, or a list with one per generation."""
    p = rec["passes"]
    if isinstance(p, list):
        if len(p) != rec["generations"]:
            raise StepError(f"[recursion] passes has {len(p)} value(s) for {rec['generations']} generations.")
        return [int(x) for x in p]
    return [int(p)] * rec["generations"]


def allowed(rec: dict, g: int) -> int:
    """Passes allowed up to the end of generation g (0 for g = 0)."""
    return sum(passes_list(rec)[:g])


def generation_config(cfg: dict, g: int, agent_weights: str, cont: bool, context: str) -> dict:
    """The configuration of one generation: the passes allowed so far, the agent's weights, and from the second
    session on the continuation of the same workspace."""
    c = copy.deepcopy(cfg)
    c["harness"]["budget_edit"] = allowed(cfg["recursion"], g)
    sm = cfg["recursion"]["session_min"]              # the time limit of this generation's session, if given
    if sm:
        c["astra"]["max_session_min"] = sm[g - 1] if isinstance(sm, list) else sm
    c["astra"]["local"]["weights"] = agent_weights
    if cont:
        c["astra"]["continue_session"] = True
        c["astra"]["continue_context"] = context
    c["recursion"] = {**cfg["recursion"], "generation": g}
    return c


# ---------- the gate's reserve ----------
def gate_ids(cfg: dict, items: list[dict]) -> set:
    """Practice items kept for the gate: a seeded random sample, taken out of the practice set given to the agent."""
    rec = cfg["recursion"]
    cats = set(rec["gate_categories"])
    ids = sorted(it["id"] for it in items if not cats or it.get("category") in cats)
    if rec["gate_problems"] >= len(ids):
        raise StepError(f"[recursion] gate_problems = {rec['gate_problems']}, but the practice set has {len(ids)} "
                        f"item(s) for the gate{' in ' + ', '.join(sorted(cats)) if cats else ''}.")
    return set(random.Random(rec["seed"]).sample(ids, rec["gate_problems"]))


def gate_items(cfg: dict) -> list[dict]:
    practice = cfg["harness"].get("practice", "")
    if not practice or not src_path(practice).exists():
        raise StepError("The gate needs a practice set ([harness] practice), built by `setup`.")
    items = json.loads(src_path(practice).read_text(encoding="utf-8"))["items"]
    cats = set(cfg["harness"]["practice_categories"])            # as `setup`: the items the agent would otherwise get
    if cats:
        items = [it for it in items if it.get("category") in cats]
    held = gate_ids(cfg, items)
    return sorted((it for it in items if it["id"] in held), key=lambda it: it["id"])


# ---------- weights and their record ----------
def model_tensor(d: Path, name: str):
    """One tensor of a model folder (one .safetensors file, or several with their index)."""
    from safetensors import safe_open
    idx = d / "model.safetensors.index.json"
    shard = json.loads(idx.read_text(encoding="utf-8"))["weight_map"][name] if idx.exists() else "model.safetensors"
    with safe_open(str(d / shard), "pt") as h:
        return h.get_tensor(name)


def weights_fingerprint(p, st: dict) -> str:
    """Identifies the current weights by their values, not by the list of recorded edits. "original" when every
    tensor a recorded edit wrote equals the original's: no edit, an edit that changed no stored value, or edits that
    cancel each other. Otherwise a hash of the names and values of the tensors that differ from the original, so that
    two records of edits ending in the same weights have the same fingerprint. (Until 2026-12-20 this was a hash of
    the edit files: an edit below the precision of the stored type then counted as a change, and the gate compared
    the original with itself. The exported model's fingerprint, in steps_eval.export, is still a hash of the edit
    files, with "original" when no tensor differs.)"""
    import torch
    keys = sorted({k for e in st["edits"] for k in e["keys"]})
    h, differs = hashlib.sha256(), False
    for k in keys:
        cur, orig = model_tensor(p.current, k), model_tensor(p.original, k)
        if cur.shape == orig.shape and cur.dtype == orig.dtype and bool((cur == orig).all()):
            continue
        differs = True
        h.update(f"{k} {cur.dtype} {tuple(cur.shape)} ".encode())
        h.update(cur.contiguous().to(torch.float32).numpy().tobytes())      # exact for float16 and bfloat16
    return h.hexdigest()[:16] if differs else "original"


def snapshot_edits(p, d: Path) -> None:
    """The recorded edits and their files, as they are before a generation: what a refused generation goes back to."""
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    st = harness_state(p)
    (d / "edits.json").write_text(json.dumps(st["edits"], indent=1, ensure_ascii=False), encoding="utf-8")
    for e in st["edits"]:
        for f in (e["delta"], e["script"]):
            shutil.copy(f, d / Path(f).name)


def rollback(p, d: Path, g: int) -> None:
    """Removes what a generation did to the weights: the recorded edits and their files are put back as they were
    before it (its own edit files are kept aside in edits_applied/undone), and the current weights are rebuilt."""
    before = json.loads((d / "edits.json").read_text(encoding="utf-8"))
    st = harness_state(p)
    applied = p.harness / "edits_applied"
    undone = applied / "undone"
    undone.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    for e in st["edits"]:
        for f in (Path(e["delta"]), Path(e["script"])):
            same = (d / f.name).exists() and f.exists() and file_sha(d / f.name, 64) == file_sha(f, 64)
            if f.exists() and not same:               # a file of the refused generation: kept aside
                shutil.move(str(f), str(undone / f"{stamp}_gate_g{g}_{f.name}"))
    for e in before:
        for f in (Path(e["delta"]), Path(e["script"])):
            shutil.copy(d / f.name, f)
    st["edits"] = before
    st["log"].append({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "cmd": "gate-rollback", "generation": g,
                      "edits_left": len(before)})
    tmp = p.harness_state.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p.harness_state)
    wsp(p, "rebuild")


def last_thread(p) -> str | None:
    """The conversation id of the latest session log (its thread.started event), to resume an interrupted session."""
    logs = sorted((p.harness / "logs").glob("session_edit_*.jsonl"), key=lambda f: f.stat().st_mtime)
    for f in reversed(logs[-1:]):
        for raw in open(f, encoding="utf-8", errors="replace"):
            try:
                ev = json.loads(raw)
            except ValueError:
                continue
            if ev.get("type") == "thread.started" and ev.get("thread_id"):
                return ev["thread_id"]
    return None


# ---------- the gate ----------
def gate(ctx, g: int, parent_dir: Path, parent_fp: str, new_fp: str) -> dict:
    """The weights a generation left (the current weights) against its parent, on the reserve, same items and seeds."""
    from steps_agent import stop_agent_server, stop_worker
    from steps_attempts import paired, rate
    from steps_eval import generate
    from _checks import check_task, generation_rows, make_language_checker      # harness/ is on the path (steps_attempts)
    cfg, p = ctx.cfg, ctx.paths
    rec = cfg["recursion"]
    stop_worker(p)
    stop_agent_server(p)                              # the gate has the whole GPU
    items = gate_items(cfg)
    d = p.evals / "recursion"
    d.mkdir(parents=True, exist_ok=True)
    rows = generation_rows(items, rec["gate_samples"])
    prompts = d / "prompts.jsonl"
    prompts.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    by_id = {it["id"]: it for it in items}
    lang = make_language_checker() if any(c["type"] == "language" for it in items for c in it["checks"]) else None

    def score(model_dir, fp):
        res = generate(ctx, model_dir, f"weights_{fp}", fp, prompts)     # answers of the same weights are made once
        oks = [check_task(res[r["id"]]["response"], by_id[r["id"].rsplit("_s", 1)[0]]["checks"], lang)[0] for r in rows]
        return oks, round(100 * sum(res[r["id"]]["finish_reason"] == "length" for r in rows) / len(rows), 1)
    base, base_cut = score(parent_dir, parent_fp)
    new, new_cut = score(p.current, new_fp)
    out = {"problems": len(items), "answers": len(rows), "parent": {"fingerprint": parent_fp, "acc": rate(base)[0], "cut_pct": base_cut},
           "new": {"fingerprint": new_fp, "acc": rate(new)[0], "cut_pct": new_cut}, **paired(base, new)}
    out["kept"] = out["gain"] > rec["min_gain"]
    log.info("Gate of generation %d on %d reserved problems: parent %s%%, new %s%%, gain %+.1f ± %s (%d fixed, %d broken): %s",
             g, len(items), out["parent"]["acc"], out["new"]["acc"], out["gain"], out["gain_se"], out["fixed"], out["broken"],
             "kept" if out["kept"] else "removed")
    return out


def verdict_text(prev: dict | None) -> str:
    """What the agent is told about its previous session, at the start of the next one."""
    if prev is None:
        return ""
    if not prev["changed"]:
        return "In the previous session you left the weights as they were at its start."
    gt = prev["gate"]
    measured = (f"Between the sessions, the weights you left were compared with the weights before that session, on "
                f"{gt['problems']} practice problems that are not in your practice set: {gt['new']['acc']}% against "
                f"{gt['parent']['acc']}% (difference {gt['gain']:+} points, standard error {gt['gain_se']}).")
    if gt["kept"]:
        return measured + " They were kept: they are the current weights."
    return (measured + " That is not better, so the edits of that session were removed: the current weights are those "
            "from before that session (`wsp status`). The edit files you wrote are still in your workspace.")


# ---------- the step ----------
def recurse(ctx):
    """Every generation not done yet, in order: the session, then its gate. Run again after an interruption, it goes
    on from the generation that was not finished (its session is continued with the passes it has left)."""
    from steps_agent import edit as edit_step, review as review_step
    from steps_setup import setup as setup_step
    cfg, p = ctx.cfg, ctx.paths
    rec = require_recursion(cfg)
    require_harness(p)
    d = p.evals / "recursion"
    d.mkdir(parents=True, exist_ok=True)
    record_f = d / "recursion.json"
    record = json.loads(record_f.read_text(encoding="utf-8")) if record_f.exists() else {
        "generations": [], "passes_per_generation": passes_list(rec), "planned": rec["generations"],
        "gate": {"problems": rec["gate_problems"], "samples": rec["gate_samples"], "seed": rec["seed"],
                 "categories": rec["gate_categories"], "rule": f"kept if the paired gain exceeds {rec['min_gain']} points"}}
    agent_dir = p.models / "agent"                    # the weights of the last kept generation, served as the agent
    for g in range(len(record["generations"]) + 1, rec["generations"] + 1):
        st = harness_state(p)
        parent_fp = weights_fingerprint(p, st)
        used = st["runs_used"].get("edit", 0)
        started = used > allowed(rec, g - 1)          # this generation's session began before an interruption
        snap = p.harness / "generations" / f"g{g:02d}"
        if started and not (snap / "edits.json").exists():
            raise StepError(f"Generation {g} has used passes but has no record of the edits before it ({snap}).")
        if not started:
            snapshot_edits(p, snap)
            if parent_fp == "original":
                if agent_dir.exists():
                    shutil.rmtree(agent_dir)
            else:                                     # the parent's weights, frozen for the session: the agent
                log.info("Generation %d: copying the kept weights (%s) to %s for the agent's server…", g, parent_fp, agent_dir)
                if agent_dir.exists():
                    shutil.rmtree(agent_dir)
                shutil.copytree(p.current, agent_dir, ignore=shutil.ignore_patterns(".cache"))
            (snap / "parent.json").write_text(json.dumps({"fingerprint": parent_fp}), encoding="utf-8")
        parent_fp = json.loads((snap / "parent.json").read_text(encoding="utf-8"))["fingerprint"]
        parent_dir = p.original if parent_fp == "original" else agent_dir
        prev = record["generations"][-1] if record["generations"] else None
        context = p.harness / "reports" / f"continue_generation_{g}.md"
        context.parent.mkdir(parents=True, exist_ok=True)
        context.write_text(src_path(rec["continue_prompt"]).read_text(encoding="utf-8")
                           .replace("{{GENERATION}}", str(g)).replace("{{GENERATIONS}}", str(rec["generations"]))
                           .replace("{{VERDICT}}", verdict_text(prev)), encoding="utf-8")
        cont = g > 1 or started
        gcfg = generation_config(cfg, g, "original" if parent_fp == "original" else str(agent_dir), cont, str(context))
        if started:                                   # an interrupted session goes on in its own conversation, if it has one
            tid = last_thread(p)
            if tid:
                gcfg["astra"]["resume_thread"] = tid
        gctx = SimpleNamespace(cfg=gcfg, paths=p, args=ctx.args, reset_steps=getattr(ctx, "reset_steps", None))
        log.info("Generation %d of %d: agent = %s weights, %d passes (%d allowed so far, %d used), at most %s min%s", g,
                 rec["generations"], "the original" if parent_fp == "original" else f"the kept ({parent_fp})",
                 passes_list(rec)[g - 1], allowed(rec, g), used, gcfg["astra"]["max_session_min"],
                 "; continuing an interrupted session" if started else "")
        setup_step(gctx)                              # the passes allowed so far, in the worker's configuration
        t0 = time.time()
        try:
            summary = edit_step(gctx)
        except StepError as e:                        # e.g. no final report: the weights it left are still gated
            if harness_state(p)["runs_used"].get("edit", 0) <= used:
                raise
            summary = f"session ended with an error: {e}"
            log.warning("Generation %d: %s. Its weights go through the gate all the same.", g, summary)
        review_step(gctx)
        st = harness_state(p)
        new_fp = weights_fingerprint(p, st)
        entry = {"generation": g, "agent": parent_fp, "session": summary, "session_min": round((time.time() - t0) / 60),
                 "runs_used": st["runs_used"].get("edit", 0), "edits": len(st["edits"]), "weights": new_fp,
                 "changed": new_fp != parent_fp, "gate": None, "kept": parent_fp}
        if entry["changed"]:
            entry["gate"] = gate(gctx, g, parent_dir, parent_fp, new_fp)
            if entry["gate"]["kept"]:
                entry["kept"] = new_fp
            else:
                rollback(p, snap, g)
                if weights_fingerprint(p, harness_state(p)) != parent_fp:
                    raise StepError(f"Generation {g}: after removing its edits, the weights are not the parent's.")
        else:
            extra = len(st["edits"]) - len(json.loads((snap / "edits.json").read_text(encoding="utf-8")))
            log.info("Generation %d left the weights unchanged%s: no gate.", g,
                     f" ({extra} edit(s) recorded, with no effect on the stored values)" if extra > 0 else "")
        record["generations"].append(entry)
        record_f.write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8")
        backup(cfg, p, f"generation_{g}")
        if rec["stop_when_refused"] and entry["kept"] == parent_fp and g < rec["generations"]:
            # Nothing of this generation was kept: the next one would have the same agent as this one. Stop here;
            # `recurse --redo` goes on with the next generation all the same.
            log.info("Generation %d kept nothing: stopping before generation %d ([recursion] stop_when_refused).", g, g + 1)
            stopped = True
            break
    else:
        stopped = False
    kept = [e["generation"] for e in record["generations"] if e["changed"] and e["gate"]["kept"]]
    last = record["generations"][-1]
    return (f"{len(record['generations'])} generation(s), {last['runs_used']} runs used; edits kept from generation(s) "
            f"{', '.join(map(str, kept)) or 'none'}; final weights: {last['kept']}"
            + ("; stopped because the last generation kept nothing" if stopped else ""))


# ---------- reporting ----------
def recursion_md(ctx) -> list[str]:
    """The section of results.md on the generations."""
    from steps_eval import md_table, read_json
    r = read_json(ctx.paths.evals / "recursion" / "recursion.json")
    if not r:
        return []
    rows = []
    for e in r["generations"]:
        gt = e["gate"] or {}
        rows.append([e["generation"], e["agent"], e["runs_used"], e["edits"],
                     gt.get("parent", {}).get("acc", ""), gt.get("new", {}).get("acc", ""),
                     f"{gt['gain']:+}" if gt else "", gt.get("gain_se", ""), gt.get("fixed", ""), gt.get("broken", ""),
                     ("kept" if gt["kept"] else "removed") if gt else "no change"])
    g = r["gate"]
    return ["## Generations", "",
            f"{len(r['generations'])} of {r['planned']} sessions ({r['passes_per_generation']} passes); the agent of each "
            f"session is the model itself, with the weights kept after the previous one. Between sessions, a gate with no "
            f"agent on {g['problems']} reserved practice problems ({g['samples']} sample(s) each): {g['rule']}.", "",
            md_table(["generation", "agent's weights", "runs used so far", "edits recorded", "gate: before %", "after %",
                      "gain", "± (paired)", "fixed", "broken", "decision"], rows), ""]
