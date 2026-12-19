#!/usr/bin/env python3
"""Chocolatine × Weight-Space Programming pipeline.

  python pipeline.py status                  where we are
  python pipeline.py all                     run every step that is not done yet, in order
  python pipeline.py STEP [STEP …]           run specific steps
  python pipeline.py log [--follow]          show the log of the running (or last) step

Steps, in order:
  check          GPU, BF16, Codex installed and logged in, Codex sandbox
  download       Chocolatine and Qwen3 (skipped if already there)
  setup          install the harness (safe to run again: never resets the state)
  smoke          quick test of the original model in BF16
  probe          scripted measurements on held-out prompts (if configured): the original, and the edited model if exported
  attempts       with [attempts]: the budget split into independent sessions, run one after the other
  select         with [attempts]: the best attempt on reserved practice problems becomes the exported model
  eval-attempts  with [attempts]: the short held-out evaluation of every attempt
  deepen         with [attempts] deepen_passes: the selected attempt goes on for more passes, evaluated apart
  audit          Astra session: audit of the criteria            (costly: --redo to run it again)
  edit           Astra session: targeted weight edits            (costly: --redo to run it again)
  review         re-read Astra's commands and scripts for rule breaches
  recurse        with [recursion]: the sessions of every generation, each followed by its gate (costly)
  export         rebuild and export the edited model, compare it with the original
  eval-language  held-out language test, original vs edited
  eval-tasks     held-out test of small agentic-pipeline tasks (if configured), original vs edited
  eval-math      held-out math sets (if configured): original, edited, no-thinking control and reference models
  eval-refs      the same for the original and the reference models only (no exported model needed)
  rewind         put a restored edit session back to an earlier point ([astra] rewind), to continue it from there
  import-edits   apply edits kept by other sessions on top of the current weights ([astra] import_edits)
  eval-lm        LM Evaluation Harness, original vs edited
  results        report/results.md
  publish        model card; upload to Hugging Face only with --yes

Other commands: archive (start a new edit session from the original weights), backup, restore,
collect --to DIR (copy the reports of this model, without the weights, to DIR/<model>/).

Options: --detach (run in the background; follow with `status` and `log`), --redo, --yes, --live (check), --config FILE.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

from common import SRC, Paths, StepError, add_step_log, backup, fmt_duration, harness_state, load_config, log, now, setup_logging
import steps_agent
import steps_attempts
import steps_eval
import steps_probe
import steps_recursion
import steps_setup


@dataclass
class Step:
    name: str
    fn: Callable
    costly: bool = False      # an Astra session: not run again without --redo
    done_if: Callable | None = None   # also counts as done when this is true (e.g. an audit made by the old notebook)


STEPS = [Step("check", steps_setup.check), Step("download", steps_setup.download), Step("setup", steps_setup.setup),
         Step("smoke", steps_setup.smoke), Step("probe", steps_probe.probe), Step("audit", steps_agent.audit, costly=True,
              done_if=lambda p: (p.work / "reports" / "audit.json").exists()),
         Step("edit", steps_agent.edit, costly=True), Step("review", steps_agent.review),
         Step("attempts", steps_attempts.attempts, costly=True), Step("select", steps_attempts.select),
         Step("eval-attempts", steps_attempts.eval_attempts), Step("deepen", steps_attempts.deepen, costly=True),
         Step("recurse", steps_recursion.recurse, costly=True),
         Step("export", steps_eval.export), Step("eval-language", steps_eval.eval_language),
         Step("eval-tasks", steps_eval.eval_tasks), Step("eval-math", steps_eval.eval_math),
         Step("eval-refs", steps_eval.eval_refs), Step("eval-long", steps_eval.eval_long),
         Step("fork-check", steps_eval.fork_check), Step("rewind", steps_agent.rewind), Step("import-edits", steps_agent.import_edits),
         Step("eval-lm", steps_eval.eval_lm), Step("results", steps_eval.results), Step("publish", steps_eval.publish),
         Step("archive", steps_agent.archive)]
BY_NAME = {s.name: s for s in STEPS}
ALL = ["check", "download", "setup", "smoke", "audit", "edit", "review", "export", "eval-language", "eval-tasks", "eval-math", "eval-lm",
       "results"]
COMMANDS = ["status", "log", "backup", "restore", "collect", "all"]


# ---------- pipeline state ----------
def load_state(p) -> dict:
    return json.loads(p.state.read_text()) if p.state.exists() else {"steps": {}}


def save_state(p, s) -> None:
    p.pipeline.mkdir(parents=True, exist_ok=True)
    tmp = p.state.with_suffix(".tmp")
    tmp.write_text(json.dumps(s, indent=1, ensure_ascii=False))
    os.replace(tmp, p.state)


def set_step(p, name, **kw) -> None:
    s = load_state(p)
    s["steps"].setdefault(name, {}).update(kw)
    save_state(p, s)


def reset_steps(p, names) -> None:
    s = load_state(p)
    for n in names:
        s["steps"].pop(n, None)
    save_state(p, s)


# ---------- lock: one step at a time ----------
def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def read_lock(p) -> dict | None:
    if not p.lock.exists():
        return None
    try:
        lk = json.loads(p.lock.read_text())
    except ValueError:
        return None
    return lk if pid_alive(lk.get("pid", -1)) else None


def take_lock(p, step) -> None:
    lk = read_lock(p)
    if lk and lk["pid"] != os.getpid():
        raise StepError(f"Step \"{lk['step']}\" is already running (pid {lk['pid']}, since {lk['since']}). "
                        "Follow it with `python pipeline.py log --follow`.")
    p.pipeline.mkdir(parents=True, exist_ok=True)
    p.lock.write_text(json.dumps({"pid": os.getpid(), "step": step, "since": now()}))


def release_lock(p) -> None:
    lk = read_lock(p)
    if lk is None or lk["pid"] == os.getpid():
        p.lock.unlink(missing_ok=True)


# ---------- running a step ----------
def run_step(ctx, step: Step) -> bool:
    p = ctx.paths
    take_lock(p, step.name)
    step_log = p.logs / f"{time.strftime('%Y%m%d_%H%M%S')}_{step.name}.log"
    handler = add_step_log(step_log)
    t0 = time.time()
    set_step(p, step.name, status="running", started=now(), finished=None, duration_s=None, log=str(step_log), message="")
    log.info("━━━ %s ━━━ (log: %s)", step.name, step_log)
    status, message = "failed", ""
    try:
        message = step.fn(ctx) or ""
        status = "ok"
        log.info("✅ %s: %s (%s)", step.name, message, fmt_duration(time.time() - t0))
    except StepError as e:
        message = str(e)
        log.error("❌ %s: %s", step.name, message)
    except KeyboardInterrupt:
        status, message = "interrupted", "interrupted by the user"
        log.error("⏹ %s: interrupted", step.name)
    except Exception as e:
        message = f"{type(e).__name__}: {e}"
        log.error("❌ %s: unexpected error: %s\n%s", step.name, message, traceback.format_exc())
    finally:
        if status != "ok" and step.name in ("audit", "edit", "smoke", "eval-language", "eval-tasks", "eval-lm"):
            steps_agent.stop_worker(p)
        set_step(p, step.name, status=status, finished=now(), duration_s=round(time.time() - t0),
                 message=message.splitlines()[0][:300] if message else "")
        log.removeHandler(handler)
        handler.close()
        release_lock(p)
    return status == "ok"


# ---------- commands ----------
def cmd_status(ctx) -> None:
    p = ctx.paths
    s = load_state(p)["steps"]
    lk = read_lock(p)
    print(f"Config: {ctx.cfg['_file']}    root: {p.root}\n")
    print(f"{'step':<15}{'status':<13}{'finished':<21}{'duration':<10}message")
    extra = [n for n in BY_NAME if n not in ALL and n not in ("publish", "archive") and n in s]   # e.g. probe, eval-long
    for name in ALL + extra + ["publish", "archive"]:
        st = s.get(name, {})
        status = st.get("status", "-")
        step = BY_NAME[name]
        if status != "ok" and step.done_if and step.done_if(p):
            status, st = "ok", {**st, "message": "done earlier (report already there)"}
        if status == "running" and not (lk and lk["step"] == name):
            status = "stopped?"          # the process died without updating the state
        icon = {"ok": "✅", "failed": "❌", "running": "⏳", "interrupted": "⏹", "stopped?": "⚠️"}.get(status, "  ")
        print(f"{name:<15}{icon} {status:<10}{(st.get('finished') or ''):<21}{fmt_duration(st.get('duration_s')):<10}"
              f"{(st.get('message') or '')[:90]}")
    if lk:
        print(f"\n⏳ Running: {lk['step']} (pid {lk['pid']}, since {lk['since']}). Follow: python pipeline.py log --follow")
    nxt = next((n for n in ALL if s.get(n, {}).get("status") != "ok"
                and not (BY_NAME[n].done_if and BY_NAME[n].done_if(p))), None)
    if nxt and not lk:
        print(f"\nNext step: {nxt}")
    if p.harness_state.exists():
        h = harness_state(p)
        pct = round(sum(e["percent"] for e in h["edits"]), 5)
        print(f"\nHarness: phase {h['phase']}, runs used {h['runs_used']}, {len(h['edits'])} edit(s) kept ({pct}% of the weights)")
    print(f"GPU worker: {'running' if steps_agent.worker_running(p) else 'stopped'}")
    for i, _, ap in steps_attempts.attempt_paths(ctx.cfg):
        st = load_state(ap)["steps"]
        line = ", ".join(f"{n} {st[n].get('status', '-')}" for n in ("edit", "review", "export", "eval-math") if n in st) or "not started"
        if ap.harness_state.exists():
            h = harness_state(ap)
            line += f"; runs used {h['runs_used'].get('edit', 0)}, {len(h['edits'])} edit(s) kept"
        print(f"Attempt a{i} ({ap.root}): {line}")
    if (p.report / "results.md").exists():
        print(f"Report: {p.report / 'results.md'}")


def latest_log(p) -> Path | None:
    logs = sorted(p.logs.glob("2*_*.log"), key=lambda f: f.stat().st_mtime)
    return logs[-1] if logs else None


def cmd_log(ctx) -> None:
    f = latest_log(ctx.paths)
    if not f:
        print("No log yet.")
        return
    print(f"==> {f}")
    lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
    print("\n".join(lines[-ctx.args.lines:]))
    if ctx.args.follow:
        with open(f, encoding="utf-8", errors="replace") as h:
            h.seek(0, 2)
            try:
                while True:
                    line = h.readline()
                    if line:
                        print(line, end="", flush=True)
                    else:
                        if not read_lock(ctx.paths):
                            print("\n(the step is finished)")
                            return
                        time.sleep(1)
            except KeyboardInterrupt:
                return


def cmd_restore(ctx) -> None:
    p, cfg = ctx.paths, ctx.cfg
    src = None
    d = cfg["paths"].get("restore_from") or cfg["paths"].get("backup_dir")   # restore_from: another experiment's backup
    if d and (Path(d) / "wsp_backup.tgz").exists():
        src = Path(d) / "wsp_backup.tgz"
    elif cfg["paths"].get("backup_hf_repo"):
        from huggingface_hub import hf_hub_download
        src = Path(hf_hub_download(cfg["paths"]["backup_hf_repo"], "wsp_backup.tgz"))
    if not src:
        raise StepError("No backup found.")
    p.root.mkdir(parents=True, exist_ok=True)
    subprocess.run(["tar", "xzf", str(src), "-C", str(p.root)], check=True)
    subprocess.run(["rm", "-rf", str(p.current)], check=True)
    log.info("Backup restored from %s. Next: `python pipeline.py download setup` (rebuilds the edited weights).", src)


# ---------- collect: the reports of a model, without the weights ----------
COLLECT_PATTERNS = [
    "wsp/AGENTS.md", "wsp/reports/**/*", "wsp/prompts/**/*", "wsp/edits/**/*", "wsp/artifacts/**/*", "wsp/runs/**/*",
    "wsp_harness/state.json", "wsp_harness/config.json", "wsp_harness/reports/**/*", "wsp_harness/edits_applied/**/*.py",
    "wsp_harness/tries/*.py", "wsp_harness/logs/session_*.jsonl", "wsp_harness/logs/worker.log",
    "wsp_harness/archive/*/wsp/reports/**/*", "wsp_harness/archive/*/wsp/prompts/**/*", "wsp_harness/archive/*/wsp/edits/**/*",
    "wsp_harness/archive/*/wsp/artifacts/**/*", "wsp_harness/archive/*/harness/**/*",
    "eval_results/**/*.json", "eval_results/**/*.jsonl", "report/**/*", "pipeline/state.json", "pipeline/logs/*",
]
COLLECT_SKIP = {".pt", ".safetensors", ".bin", ".npy", ".npz", ".pth", ".tgz", ".pyc"}


def cmd_collect(ctx, dest_root: Path) -> None:
    """Copies the reports, Astra's work and the logs of this model to DEST/<model>/ (replacing the previous copy).
    Never the weights or tensors. Files over 1 MB are gzipped; files still over 50 MB are listed, not copied."""
    import gzip, shutil
    p = ctx.paths
    model = ctx.cfg["paths"].get("runs_folder") or ctx.cfg["models"]["target"].split("/")[-1]
    dest = dest_root / model
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    copied, skipped, seen = 0, [], set()
    for pattern in COLLECT_PATTERNS:
        for f in sorted(p.root.glob(pattern)):
            if not f.is_file() or f in seen or "__pycache__" in f.parts:
                continue
            seen.add(f)
            rel = f.relative_to(p.root)
            if f.suffix in COLLECT_SKIP:
                skipped.append(f"{rel} (weights or tensors)")
                continue
            out = dest / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            if f.stat().st_size > 1_000_000:
                out = out.with_name(out.name + ".gz")
                with open(f, "rb") as src, gzip.open(out, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                if out.stat().st_size > 50_000_000:
                    out.unlink()
                    skipped.append(f"{rel} (over 50 MB even gzipped)")
                    continue
            else:
                shutil.copy2(f, out)
            copied += 1
    code = subprocess.run(["git", "-C", str(SRC), "log", "-1", "--format=%h %s"], capture_output=True, text=True).stdout.strip()
    lines = [f"# {model}", "", f"Collected {now()} from `{p.root}` on the Colab server, with the configuration "
             f"`{Path(ctx.cfg['_file']).name}` and the code version {code or '?'}.", "",
             "Same layout as on the server. Files over 1 MB are gzipped (`.gz`).", ""]
    if (p.report / "results.md").exists():
        lines += ["Main report: [report/results.md](report/results.md).", ""]
    if skipped:
        lines += ["Not copied:", ""] + [f"- {s}" for s in skipped]
    (dest / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("Collected %d file(s) to %s (%d not copied)", copied, dest, len(skipped))
    for _, c, ap in steps_attempts.attempt_paths(ctx.cfg):     # each independent attempt has its own folder of reports
        if ap.root.exists():
            cmd_collect(SimpleNamespace(cfg=c, paths=ap, args=ctx.args), dest_root)


def detach(argv: list[str], p) -> None:
    p.logs.mkdir(parents=True, exist_ok=True)
    out = p.logs / f"detached_{time.strftime('%Y%m%d_%H%M%S')}.out"
    args = [a for a in argv if a != "--detach"]
    proc = subprocess.Popen([sys.executable, str(SRC / "pipeline.py"), *args], stdout=open(out, "w"),
                            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, cwd=SRC)
    print(f"Started in the background (pid {proc.pid}): {' '.join(args)}\n"
          f"Follow it with:  python pipeline.py status   or   python pipeline.py log --follow")


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(prog="pipeline.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("targets", nargs="+", metavar="STEP", choices=list(BY_NAME) + COMMANDS)
    ap.add_argument("--config")
    ap.add_argument("--detach", action="store_true", help="run in the background")
    ap.add_argument("--redo", action="store_true", help="run again a step that already succeeded")
    ap.add_argument("--yes", action="store_true", help="publish: really upload")
    ap.add_argument("--live", action="store_true", help="check: test the sandbox in a real (tiny) Codex session")
    ap.add_argument("--follow", action="store_true", help="log: follow the log live")
    ap.add_argument("--lines", type=int, default=60, help="log: number of lines shown")
    ap.add_argument("--to", help="collect: destination folder (the reports go to DIR/<model>/)")
    ap.add_argument("--attempt", type=int, help="work on one independent attempt of [attempts] (used by the step `attempts`)")
    ap.add_argument("--deepen", action="store_true", help="with --attempt: the attempt's continuation (used by the step `deepen`)")
    args = ap.parse_intermixed_args(argv)          # options may come anywhere, e.g. check --live download
    cfg = load_config(args.config, args.attempt, args.deepen)
    p = Paths(cfg)
    ctx = SimpleNamespace(cfg=cfg, paths=p, args=args, reset_steps=lambda names: reset_steps(p, names))
    if args.detach:
        detach(argv, p)
        return 0
    setup_logging(p)
    targets = args.targets
    if targets[0] in ("status", "log"):
        (cmd_status if targets[0] == "status" else cmd_log)(ctx)
        return 0
    if targets == ["collect"]:
        if not args.to:
            log.error("❌ collect needs --to DIR")
            return 1
        cmd_collect(ctx, Path(args.to))
        return 0
    if targets == ["backup"]:
        backup(cfg, p, "manual")
        return 0
    if targets == ["restore"]:
        try:
            cmd_restore(ctx)
        except StepError as e:
            log.error("❌ %s", e)
            return 1
        return 0
    explicit = targets != ["all"]
    names = targets if explicit else ALL
    for name in names:
        if name in COMMANDS:
            log.error("\"%s\" cannot be combined with steps.", name)
            return 1
        step = BY_NAME[name]
        done = load_state(p)["steps"].get(name, {}).get("status") == "ok" or bool(step.done_if and step.done_if(p))
        if done and not args.redo and (step.costly or not explicit):
            log.info("⏭ %s: already done (--redo to run it again)", name)
            continue
        try:
            ok = run_step(ctx, step)
        except StepError as e:          # lock refused: another step is running
            log.error("❌ %s", e)
            return 1
        if not ok:
            log.info("Stopped. Fix the problem, then run the same command again: what is done will be skipped.")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
