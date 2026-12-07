"""Offline test of the guardrails (ledger, choice, conditions, tests) on a real session, without GPU.

The score runs of a finished session are replayed through the harness's own `job_score`, in their original order,
with the three guardrails on. Generation is replaced by the answers the session saved, and the edited weights by
their file names: everything else is the harness's code (items, checks, paired statistics, ledger, choice, the
shortened-test flag, the `status` view of the ledger). Each replayed result must be valid JSON, and the ledger must
add up with the session's own record.

Usage: python tools/analysis/guardrails_replay.py RUN_DIR [WORK_DIR] [--guardrails a,b] [--harness DIR] [--dump FILE]
  RUN_DIR: a session folder of the reports repo, e.g. runs/Qwen3.5-0.8B-p50-astra6 (wsp/ and wsp_harness/)
  WORK_DIR: scratch folder (default: a new temporary folder)
  --guardrails: the guardrails switched on (default: ledger,choice,conditions)
  --harness: the harness folder to test (default: this repository's). With --dump, two versions of the harness can
             be compared: the files written must be identical when a change is meant to be off.
  --dump: writes every replayed result and the final `wsp status` information to FILE (JSON)
Needs math-verify (the math checks of _checks.py).
"""
import argparse, gzip, json, os, shutil, sys, tempfile
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("run"); ap.add_argument("work", nargs="?")
ap.add_argument("--guardrails", default="ledger,choice,conditions")
ap.add_argument("--harness", default=str(SRC / "harness")); ap.add_argument("--dump")
args = ap.parse_args()
guardrails = [g for g in args.guardrails.split(",") if g]
run = Path(args.run).resolve()
tmp = Path(args.work or tempfile.mkdtemp(prefix="guardrails_"))
harness, work = tmp / "harness", tmp / "work"
shutil.rmtree(tmp, ignore_errors=True)
shutil.copytree(args.harness, harness, ignore=shutil.ignore_patterns("__pycache__", "practice", "ordinary"))
for sub in ("edits", "prompts", "runs"):
    if (run / "wsp" / sub).is_dir():
        shutil.copytree(run / "wsp" / sub, work / sub)
cfg = json.load(open(run / "wsp_harness" / "config.json"))
old_work = cfg["work"]
cfg.update(work=str(work), guardrails=guardrails)
json.dump(cfg, open(harness / "config.json", "w"))
session = json.load(open(run / "wsp_harness" / "state.json"))
json.dump({"phase": "edit", "runs_used": {"audit": 0, "edit": 0}, "edits": [], "log": []}, open(harness / "state.json", "w"))

sys.path.insert(0, str(harness))
os.chdir(harness)
import wsp  # noqa: E402  (reads harness/config.json)


def local(p):
    return str(work / os.path.relpath(p, old_work))


def read_rows(path):
    for p in (path, path + ".gz"):
        if os.path.isfile(p):
            op = gzip.open if p.endswith(".gz") else open
            return [json.loads(l) for l in op(p, "rt", encoding="utf-8") if l.strip()]
    return None


saved = {}                                        # answers of the run being replayed, by (model label, row id)


class FakeModel:
    """Stands for the weights of a job: the current ones, or current + one edit (named after its script)."""
    def __init__(self, spec):
        self.dir = "current" if not spec.get("try_delta") else "edited:" + os.path.basename(spec["try_script"])
        self.info = {"with_edit": os.path.basename(spec["try_script"])} if spec.get("try_delta") else {}
    def __enter__(self):
        return self
    def __exit__(self, *a):
        return False


def fake_generate(model_dir, rows, max_tokens, reuse=False):
    labels = ["current"] if model_dir in ("current", wsp.CUR) else [model_dir, "edited"]
    out = []
    for r in rows:
        x = next((saved[(l, r["id"])] for l in labels if (l, r["id"]) in saved), None)
        if x is None:
            raise KeyError(f"no saved answer for {model_dir} / {r['id']}")
        out.append({"id": r["id"], "response": x["response"], "n_tokens": x["n_tokens"],
                    "finish_reason": "length" if x.get("cut") else "stop"})
    return out, len(rows)


wsp.JobModel, wsp.generate_rows, wsp.missing_rows = FakeModel, fake_generate, lambda rows, mt: []

replayed, skipped, flagged, choices, dump = 0, [], [], [], []
for e in [e for e in session["log"] if e.get("cmd") == "score"]:
    items, out = local(e["items"]) if e.get("items") != "practice" else None, local(e["out"])
    rows = read_rows(out)
    if rows is None or items is None or not os.path.isfile(items):
        skipped.append((os.path.basename(e["out"]), "practice set" if e.get("items") == "practice" else "file not synced"))
        continue
    saved.clear()
    saved.update({(x["model"], x["id"]): x for x in rows})
    ids = {x["item"] for x in rows}
    per_item = len(rows) // max(1, len(ids)) // max(1, len({x["model"] for x in rows}))
    cut = [x["n_tokens"] for x in rows if x.get("cut")]
    mt = max(cut) if cut and max(cut) < cfg["max_tokens"] else cfg["max_tokens"]
    edits = e.get("with_edit") or []
    edits = edits if isinstance(edits, list) else [edits]
    # the items file may hold more items than the run used (--limit): keep those that have saved answers
    kept = [json.loads(l) for l in open(items, encoding="utf-8") if l.strip() and json.loads(l)["id"] in ids]
    sub = work / "replay_items.jsonl"
    sub.write_text("".join(json.dumps(it) + "\n" for it in kept), encoding="utf-8")
    spec = {"items": str(sub), "out": str(work / "replay_out.jsonl"), "samples": per_item, "max_tokens": mt,
            "paired": bool(e.get("paired")),
            "try_list": [{"delta": "x", "script": str(work / "edits" / n)} for n in edits]}
    if len(spec["try_list"]) == 1:
        spec["try_delta"], spec["try_script"] = "x", spec["try_list"][0]["script"]
    res = wsp.job_score(spec)
    json.dumps(res)                               # must be serializable, as the worker sends it back as JSON
    dump.append({"out": os.path.basename(e["out"]), "result": res})
    replayed += 1
    if "conditions" in res:
        flagged.append((os.path.basename(e["out"]), res["conditions"]["max_tokens"]))
    if "choice" in res:
        choices.append((os.path.basename(e["out"]), res["choice"]))
    items_info = res.get("items")
    print(f"{os.path.basename(e['out']):42s} candidates {len(edits)}  items {items_info}"
          + (f"  [shortened: {mt} tokens]" if "conditions" in res else "")
          + (f"  tests {json.dumps(res['tests'])}" if "tests" in res else ""))

state = wsp.load_state()
status = wsp.ledger_status(state)
json.dumps(status)
largest = wsp.largest_tests(state) if hasattr(wsp, "largest_tests") and "tests" in guardrails else None
if largest is not None:
    print("\nlargest test per candidate, as `wsp status` would show it:")
    for c in largest:
        print(f"  {c['candidate']:44s} {c['items']:4d} items x {c['samples']} samples at {c['max_tokens']} tokens")
if args.dump:
    json.dump({"results": dump, "status": status, "largest": largest}, open(args.dump, "w"), sort_keys=True, indent=1)
never = status["edit_files_never_run"]
print(f"\nreplayed {replayed} score runs, skipped {len(skipped)}: {skipped}")
print(f"ledger: {len(status['comparisons'])} candidate entries in {len({c['comparison'] for c in status['comparisons']})} comparisons")
print(f"edit files never run, as `wsp status` would show them ({len(never)}): {never}")
print(f"runs flagged as shortened: {flagged}")
for name, c in choices:
    print(f"choice statistics in {name}: {json.dumps(c)[:300]}")
