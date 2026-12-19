"""Steps that involve Astra: audit, edit, archive, review."""
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from common import SRC, StepError, audit_criteria_text, backup, fresh_harness_state, harness_state, log, render, require_harness, run, src_path, wsp

SECRET_ENV = ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN", "GITHUB_TOKEN", "GH_TOKEN"]


# ---------- GPU worker ----------
def worker_pattern(p) -> str:
    return f"{p.wsp} worker"                          # one worker per harness folder (one per model)


def worker_running(p) -> bool:
    return subprocess.run(["pgrep", "-f", worker_pattern(p)], capture_output=True).returncode == 0


def start_worker(p) -> None:
    if worker_running(p):
        stop_worker(p)                                # restart so that it uses the current wsp.py
    subprocess.Popen([sys.executable, str(p.wsp), "worker"], stdout=open(p.harness / "logs" / "worker.log", "a"),
                     stderr=subprocess.STDOUT, start_new_session=True)
    time.sleep(2)
    if not worker_running(p):
        raise StepError(f"The GPU worker did not start: see {p.harness / 'logs' / 'worker.log'}")
    log.info("GPU worker started (log: %s)", p.harness / "logs" / "worker.log")


def stop_worker(p) -> None:
    if worker_running(p):
        subprocess.run(["pkill", "-f", worker_pattern(p)])
        time.sleep(1)
        log.info("GPU worker stopped")


# ---------- a locally served agent ([astra.local]) ----------
LOCAL_KEY_ENV = "WSP_LOCAL_API_KEY"                 # vLLM asks for no key; Codex wants the name of a variable
LOCAL_PROVIDER = "wsp_local"


def local_agent(cfg) -> dict | None:
    return cfg["astra"].get("local") or None


def local_base_url(loc: dict) -> str:
    return f"http://127.0.0.1:{int(loc['port'])}/v1"


def agent_server_marker(p) -> str:
    return f"wsp-agent-{p.root.name}"                 # a served model name, unique per experiment folder


def agent_server_pids(p) -> list[int]:
    r = subprocess.run(["pgrep", "-f", f"served-model-name {agent_server_marker(p)}"], capture_output=True, text=True)
    return [int(x) for x in r.stdout.split()]


def stop_agent_server(p) -> None:
    """Stops the server and the engine processes it started (it leads its own process group)."""
    pids = agent_server_pids(p)
    if not pids:
        return
    for sig, wait in ((signal.SIGTERM, 30), (signal.SIGKILL, 5)):
        for pid in agent_server_pids(p):
            try:
                os.killpg(os.getpgid(pid), sig)
            except (ProcessLookupError, PermissionError):
                pass
        for _ in range(wait):
            if not agent_server_pids(p):
                break
            time.sleep(1)
        if not agent_server_pids(p):
            break
    log.info("Agent server stopped")


def agent_server_cmd(cfg, p) -> list[str]:
    """`vllm serve` for the agent's LLM. With weights = "original" it serves the target model's unedited weights: the
    model that edits is the model being edited, and the edits never reach the weights that reason during the session.
    The server answers to two names: a marker used to find its process, and the one the runner asks for ([astra] model)."""
    loc = local_agent(cfg)
    weights = p.original if loc["weights"] == "original" else Path(loc["weights"]).expanduser()
    vllm = [shutil.which("vllm")] if shutil.which("vllm") else [sys.executable, "-m", "vllm.entrypoints.cli.main"]
    return [*vllm, "serve", str(weights), "--host", "127.0.0.1", "--port", str(int(loc["port"])), "--dtype", "bfloat16",
            "--max-model-len", str(int(loc["max_model_len"])),
            "--gpu-memory-utilization", str(loc["gpu_memory_utilization"]), *map(str, loc["serve_args"]),
            *(["--enable-sleep-mode"] if loc["sleep_during_runs"] else []),
            "--served-model-name", agent_server_marker(p), cfg["astra"]["model"]]


def start_agent_server(ctx) -> None:
    """Starts the agent's server and waits until it lists its model. It keeps its share of the GPU for the whole
    session: the runs of the edited model must fit next to it ([astra.local] job_vllm_args)."""
    import urllib.request
    p, loc = ctx.paths, local_agent(ctx.cfg)
    stop_agent_server(p)
    if loc["weights"] == "original" and not (p.original / "config.json").exists():
        raise StepError("The agent is the original model, which is not downloaded yet: run `download` first.")
    logf = p.harness / "logs" / "agent_server.log"
    logf.parent.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k not in SECRET_ENV}
    env.update(HF_HUB_OFFLINE="1")
    if loc["sleep_during_runs"]:
        env["VLLM_SERVER_DEV_MODE"] = "1"           # the /sleep and /wake_up endpoints, used by the worker
    cmd = agent_server_cmd(ctx.cfg, p)
    log.info("Starting the agent's server: %s", " ".join(cmd))
    proc = subprocess.Popen(cmd, stdout=open(logf, "a"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                            start_new_session=True, env=env)
    url, t0 = local_base_url(loc) + "/models", time.time()
    while time.time() - t0 < loc["start_timeout_s"]:
        if proc.poll() is not None:
            raise StepError(f"The agent's server stopped while starting (code {proc.returncode}): see {logf}")
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                if r.status == 200:
                    log.info("Agent server ready in %d s (log: %s)", time.time() - t0, logf)
                    return
        except OSError:
            pass
        time.sleep(5)
    stop_agent_server(p)
    raise StepError(f"The agent's server did not answer within {loc['start_timeout_s']} s: see {logf}")


def codex_home(ctx) -> Path:
    """A Codex configuration folder of this experiment for a locally served agent: Codex reads the provider from
    its config.toml and keeps the conversations there (needed to resume one). Outside the agent's workspace."""
    p, a, loc = ctx.paths, ctx.cfg["astra"], local_agent(ctx.cfg)
    home = p.harness / "codex_home"
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.toml").write_text(f"""# Written by the pipeline (steps_agent.codex_home) from [astra.local]: do not edit.
model = {json.dumps(a["model"])}
model_provider = "{LOCAL_PROVIDER}"
model_context_window = {int(loc["context_window"])}
model_auto_compact_token_limit = {int(loc["auto_compact_token_limit"])}
project_doc_max_bytes = 131072

[model_providers.{LOCAL_PROVIDER}]
name = "Local vLLM server (WSP-Harness)"
base_url = "{local_base_url(loc)}"
env_key = "{LOCAL_KEY_ENV}"
wire_api = "responses"
""", encoding="utf-8")
    return home


def agent_env(ctx, env: dict) -> dict:
    """What the agent's runner needs in its environment besides the caller's own variables."""
    if local_agent(ctx.cfg):
        env = dict(env, **{LOCAL_KEY_ENV: "local"})
        if ctx.cfg["astra"]["runner"] == "codex":
            env["CODEX_HOME"] = str(codex_home(ctx))
    return env


def loop_cmd(ctx, prompt: str, thread: str | None = None, bare: bool = False) -> list[str]:
    """agent_loop.py: the same events on its output as `codex exec --json`, so that a session is followed, resumed
    and reviewed in the same way."""
    from steps_setup import sandbox_test
    p, a, loc = ctx.paths, ctx.cfg["astra"], local_agent(ctx.cfg)
    if a["sandbox"] == "workspace-write":
        ok, msg, base = sandbox_test(p, with_base=True)
        if not ok:
            raise StepError(f"The loop runner runs each command with `codex sandbox`, which does not work here: {msg}")
    else:
        base = []
    spec = {"base_url": local_base_url(loc), "model": a["model"], "work": str(p.work), "state": str(p.harness / "agent_loop"),
            "sandbox_cmd": base, "sampling": loc["sampling"], "max_reply_tokens": loc["max_reply_tokens"],
            "max_output_chars": loc["max_output_chars"], "context_limit": loc["auto_compact_token_limit"],
            "max_turns": 8 if bare else loc["max_turns"], "command_timeout_s": ctx.cfg["harness"]["job_timeout_s"] + 600,
            "thinking": a["reasoning"] != "none",
            # bare (the live test of `check`): the test's instruction only, without AGENTS.md. Given the session's rules,
            # the model treated the test as a session and called a `wsp` tool, which waits for a worker that only runs
            # during sessions (seen 2026-12-19)
            "agents_md": not bare}
    return [sys.executable, str(SRC / "agent_loop.py"), json.dumps(spec), *(["--resume", thread] if thread else []), prompt]


def agent_cmd(ctx, prompt: str, thread: str | None = None, effort: str | None = None, bare: bool = False) -> list[str]:
    a = ctx.cfg["astra"]
    if a["runner"] == "loop":
        return loop_cmd(ctx, prompt, thread, bare)
    return codex_cmd(a, ctx.paths.work, prompt, thread, effort)


# ---------- an Astra session ----------
def codex_cmd(a: dict, work: Path, prompt: str, thread: str | None = None, effort: str | None = None) -> list[str]:
    """`codex exec` for a new session, or `codex exec resume THREAD` to go on in the same conversation.
    `exec resume` has no --sandbox / --cd options: the sandbox is set through the configuration, and the
    process runs in the workspace."""
    effort = effort or a["reasoning"]
    if thread is None:
        return ["codex", "exec", "-m", a["model"], "-c", f'model_reasoning_effort="{effort}"', "--sandbox", a["sandbox"],
                "--cd", str(work), "--skip-git-repo-check", "--json", prompt]
    return ["codex", "exec", "resume", "-m", a["model"], "-c", f'model_reasoning_effort="{effort}"',
            "-c", f'sandbox_mode="{a["sandbox"]}"', "--skip-git-repo-check", "--json", thread, prompt]


def run_agent(ctx, prompt: str, phase: str, tag: str, resume_message=None, thread: str | None = None) -> Path:
    """One agent session. With `resume_message` (a function returning the next message, or None when the session
    may end), the same conversation is resumed each time the agent stops, up to `max_resumes` times, within the
    session's time limit. With `thread`, the session starts by resuming that saved conversation with `prompt`
    (a session that was interrupted goes on where it stopped)."""
    p, a = ctx.paths, ctx.cfg["astra"]
    require_harness(p)
    if a["sandbox"] == "danger-full-access":
        log.warning("Sandbox disabled: Astra can write anywhere (harness, budget, weights). "
                    "The rules only hold through AGENTS.md and the `review` step.")
    if local_agent(ctx.cfg):
        start_agent_server(ctx)
    try:
        wsp(p, "set-phase", phase)
        start_worker(p)
    except BaseException:
        stop_agent_server(p)
        raise
    cache = p.work / "cache"
    for sub in ("hf", "xdg", "tmp"):
        (cache / sub).mkdir(parents=True, exist_ok=True)
    # Caches inside Astra's workspace: its analysis scripts can write there from the sandbox
    env = dict(os.environ, PATH=f"{p.harness / 'bin'}:" + os.environ["PATH"], HF_HOME=str(cache / "hf"),
               XDG_CACHE_HOME=str(cache / "xdg"), TMPDIR=str(cache / "tmp"), HF_HUB_OFFLINE="1")
    for secret in SECRET_ENV:      # Astra never gets the Hugging Face or GitHub tokens
        env.pop(secret, None)
    env = agent_env(ctx, env)
    session_log = p.harness / "logs" / f"session_{tag}_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
    log.info("Astra session \"%s\" started (raw log: %s, limit %s min)", tag, session_log, a["max_session_min"])
    t0, usage, timed_out = time.time(), [], threading.Event()
    current = {"proc": None}
    resumes, max_resumes = 0, int(a.get("max_resumes", 10))

    def kill():   # kills Codex and everything it started
        proc = current["proc"]
        if proc is None:
            return
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    def on_timeout():
        timed_out.set()
        kill()

    timer = threading.Timer(a["max_session_min"] * 60, on_timeout)   # whole session, resumes included
    timer.start()
    message = prompt
    try:
        with open(session_log, "w") as raw:
            while True:
                proc = subprocess.Popen(agent_cmd(ctx, message, thread), stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True, env=env, cwd=p.work,
                                        stdin=subprocess.DEVNULL, start_new_session=True)
                current["proc"] = proc
                for line in proc.stdout:
                    raw.write(line)
                    raw.flush()
                    try:
                        ev = json.loads(line)
                    except ValueError:
                        log.info("  %s", line.rstrip()[:300])
                        continue
                    if ev.get("type") == "thread.started" and ev.get("thread_id"):
                        thread = thread or ev["thread_id"]
                    item = ev.get("item") or {}
                    if ev.get("type") == "item.completed" and item.get("type") == "agent_message":
                        log.info("🤖 %s", (item.get("text") or "")[:800])
                    elif ev.get("type") == "item.started" and item.get("type") == "command_execution":
                        log.info("$ %s", (item.get("command") or "")[:300])
                    elif ev.get("type") == "item.completed" and item.get("type") == "command_execution":
                        log.debug("  exit %s: %s", item.get("exit_code"), (item.get("aggregated_output") or "")[-1500:])
                    if "usage" in ev:
                        usage.append(ev["usage"])
                proc.wait()
                if timed_out.is_set() or resume_message is None:
                    break
                message = resume_message()
                if message is None:
                    break
                if proc.returncode != 0:
                    log.warning("Codex stopped with code %s: the session is not resumed.", proc.returncode)
                    break
                if thread is None:
                    log.warning("No conversation id in Codex's output: the session cannot be resumed.")
                    break
                if resumes >= max_resumes:
                    log.warning("The agent stopped with budget left %d times (max_resumes): the session ends.", resumes)
                    break
                resumes += 1
                log.info("The agent stopped with budget left: resumed in the same conversation (%d/%d). Message: %s",
                         resumes, max_resumes, message)
    finally:
        timer.cancel()
        proc = current["proc"]
        if proc is not None and proc.poll() is None:      # interrupted (Ctrl+C, SIGTERM)
            kill()
            proc.wait()
        stop_worker(p)
        if local_agent(ctx.cfg):
            stop_agent_server(p)
        wsp(p, "set-phase", "closed", echo=False)
        # Copy of the reports outside Astra's reach: this is the reference copy afterwards
        if (p.work / "reports").is_dir():
            shutil.copytree(p.work / "reports", p.harness / "reports" / tag, dirs_exist_ok=True)
        backup(ctx.cfg, p, tag)
    if timed_out.is_set():
        log.warning("Time limit reached: session stopped.")
    log.info("Session finished in %.1f min (Codex exit code %s, %d resume(s)).", (time.time() - t0) / 60,
             current["proc"].returncode if current["proc"] else None, resumes)
    if usage:   # Codex reports the usage of the whole conversation so far: the last value is the session's total
        log.info("Usage reported by Codex: %s", usage[-1])
    return session_log


# ---------- audit ----------
def audit(ctx):
    p = ctx.paths
    if not ctx.cfg["astra"]["audit"]:
        return "skipped (audit = false in the configuration)"
    rep = p.work / "reports" / "audit.json"
    if rep.exists():               # a previous audit: kept aside, so that only a new report counts as a success
        old = rep.with_name(f"audit_{time.strftime('%Y%m%d_%H%M%S')}.json")
        rep.rename(old)
        log.info("Previous audit kept as %s", old.name)
    run_agent(ctx, render("prompts/audit.md", CRITERIA=audit_criteria_text(ctx.cfg)), "audit", "audit")
    if not rep.exists():
        raise StepError("Astra did not write reports/audit.json: see the session log.")
    a = json.loads(rep.read_text(encoding="utf-8"))
    cards = a.get("criteria") or a.get("fiches") or []
    for c in cards:
        g = lambda *ks: next((c[k] for k in ks if k in c), "?")
        log.info("  %-45s failures %-10s %-9s gain %-7s confidence %s", str(g("criterion", "critere"))[:45],
                 g("failure_rate", "taux_echec"), g("type"), g("estimated_gain", "gain_estime"), g("confidence", "confiance"))
    ranking = a.get("ranking") or a.get("classement") or []
    log.info("Ranking: %s", ranking)
    return f"{len(cards)} criteria assessed; first: {ranking[0] if ranking else '?'}"


# ---------- edit ----------
def latest_archive(p) -> Path | None:
    archives = sorted((p.harness / "archive").glob("session_*"))
    return archives[-1] if archives else None


def edit(ctx):
    p, cfg = ctx.paths, ctx.cfg
    require_harness(p)
    if cfg["recursion"]["generations"] and not cfg["recursion"].get("generation"):
        raise StepError("This configuration has [recursion]: its sessions are run by the step `recurse`, not `edit`.")
    if cfg["astra"]["audit"] and not (p.work / "reports" / "audit.json").exists():
        raise StepError("No audit (reports/audit.json): run the `audit` step first.")
    if "start" in cfg["harness"]["guardrails"] and not (p.work / "start" / "digest.md").exists():
        raise StepError('The guardrail "start" is on but the starting diagnosis is missing: run the `smoke` step first.')
    st = harness_state(p)
    cont = cfg["astra"].get("continue_session", False) or bool(cfg["astra"].get("resume_thread"))   # continue the same session
    if not cont and (st["edits"] or st["runs_used"].get("edit", 0) or (p.work / "reports" / "edit_report.json").exists()):
        raise StepError("A previous edit session is still in place (edits, used budget or edit_report.json). "
                        "Run the `archive` step to start again from the original weights.")
    continuation = ""
    if cont and not cfg["astra"].get("resume_thread"):
        used, budget = st["runs_used"].get("edit", 0), cfg["harness"]["budget_edit"]
        if used >= budget:
            raise StepError(f"continue_session: no budget left ({used}/{budget}): raise budget_edit and run `setup`.")
        report = p.work / "reports" / "edit_report.json"
        if report.exists():                         # a new report is required at the end of the continuation
            shutil.move(str(report), str(p.work / "reports" / f"edit_report_after_{used}_runs.json"))
        imported = "\n".join(f"- {i['edit_file']} (session \"{i['name']}\"): its notes are in {i['notes_file']}, its final "
                             f"report in {i['report_file']}, the practice problems it used in {i['problems_file']}."
                             for i in imported_names(cfg))
        continuation = render(cfg["astra"]["continue_context"], USED=used, BUDGET=budget, LEFT=budget - used,
                              IMPORTED=imported)
        log.info("Continuation of the edit session: %d runs used, %d left.", used, budget - used)
    refs = p.root / "reference_models"             # published edits left by an interrupted eval-math: never in reach
    if refs.exists():
        shutil.rmtree(refs)
        log.info("Removed %s (reference models of an earlier evaluation)", refs)
    context = ""
    arch = latest_archive(p)
    if cfg["astra"].get("previous_context") and arch:
        context = "\n" + render(cfg["astra"]["previous_context"], ARCHIVE=arch) + "\n"
        log.info("Previous session found (%s): its summary is added to the prompt.", arch.name)
    if "start" in cfg["harness"]["guardrails"]:
        # The starting diagnosis is part of the first message, as in Fan et al. (arXiv 2611.21885): a line of AGENTS.md
        # that points to a file was not enough for a small agent, which went on to measure the baseline itself (2026-12-19)
        if "{{CONTEXT}}" not in src_path(cfg["astra"]["edit_prompt"]).read_text(encoding="utf-8"):
            raise StepError(f'The guardrail "start" puts the starting diagnosis in the task prompt, but {cfg["astra"]["edit_prompt"]} '
                            "has no {{CONTEXT}} placeholder.")
        digest = (p.work / "start" / "digest.md").read_text(encoding="utf-8").strip()
        context += ("\nStarting point. The text below was written by the harness before this session, outside your budget "
                    "(file start/digest.md in your workspace). You do not need a run to measure the starting point again.\n\n"
                    + digest + "\n\n(end of the starting diagnosis)\n")
        log.info("Starting diagnosis added to the prompt (%d characters).", len(digest))
    budget = cfg["harness"]["budget_edit"]
    full = cfg["astra"].get("full_budget", False)   # as in the MIT CSAIL runs: the session lasts until every pass is used
    rule = render("prompts/session_full_budget.md", BUDGET=budget).rstrip("\n") if full else ""
    prompt = render(cfg["astra"]["edit_prompt"], CRITERION=cfg["astra"]["criterion"], CONTEXT=context, HARNESS=p.harness,
                    BUDGET=budget, MAX_TOKENS=cfg["harness"]["max_tokens"], SESSION_RULE=rule)
    if full and "{{SESSION_RULE}}" not in src_path(cfg["astra"]["edit_prompt"]).read_text(encoding="utf-8"):
        raise StepError(f"full_budget = true, but {cfg['astra']['edit_prompt']} has no {{{{SESSION_RULE}}}} placeholder.")

    def resume_message():
        used = harness_state(p)["runs_used"].get("edit", 0)
        if used >= budget:
            return None
        return render("prompts/resume_full_budget.md", USED=used, BUDGET=budget, LEFT=budget - used).strip()
    if cfg["astra"].get("resume_thread"):          # an interrupted session goes on in its own conversation
        message = resume_message()
        if message is None:
            return f"nothing to resume: every run is used ({budget})"
        log.info("Resuming the interrupted session in its conversation %s: %s", cfg["astra"]["resume_thread"], message)
        run_agent(ctx, message, "edit", "edit", resume_message if full else None, thread=cfg["astra"]["resume_thread"])
        st = harness_state(p)
        wsp(p, "status")
        if not (p.work / "reports" / "edit_report.json").exists():
            raise StepError("Astra did not write reports/edit_report.json: see the session log.")
        pct = round(sum(e["percent"] for e in st["edits"]), 5)
        return f"{len(st['edits'])} edit(s) kept ({pct}% of the weights); {st['runs_used'].get('edit', 0)} runs used"
    if continuation:
        first, rest = prompt.split("\n", 1)
        prompt = first + "\n\n" + continuation.strip() + "\n" + rest
    (p.harness / "reports").mkdir(exist_ok=True)
    (p.harness / "reports" / "edit_prompt.txt").write_text(prompt, encoding="utf-8")
    run_agent(ctx, prompt, "edit", "edit", resume_message if full else None)
    st = harness_state(p)
    wsp(p, "status")
    if not (p.work / "reports" / "edit_report.json").exists():
        raise StepError("Astra did not write reports/edit_report.json: see the session log.")
    pct = round(sum(e["percent"] for e in st["edits"]), 5)
    return f"{len(st['edits'])} edit(s) kept ({pct}% of the weights); {st['runs_used'].get('edit', 0)} runs used"


# ---------- rewind ----------
RUN_CMDS = {"run", "score", "logprobs", "trace", "branches", "fork"}


def rewind(ctx):
    """Puts a restored edit session back to an earlier point, to continue it again from there under other conditions
    (for example with other tools). [astra] rewind = {before = "YYYY-MM-DD HH:MM:SS", truncate = {"reports/notes.md" =
    "## Heading that starts the later part"}}. Everything the later session produced is removed from the workspace
    and the harness (it stays in that session's own backup and reports); the weights must not have changed since."""
    import calendar
    p, r = ctx.paths, ctx.cfg["astra"].get("rewind")
    if not r:
        return "skipped (no [astra] rewind in the configuration)"
    require_harness(p)
    stop_worker(p)
    before = r["before"]
    t0 = calendar.timegm(time.strptime(before, "%Y-%m-%d %H:%M:%S"))
    st = harness_state(p)
    later = [l for l in st["log"] if l.get("time", "") > before]
    if any(l.get("cmd") in ("apply", "undo") for l in later):
        raise StepError(f"The weights changed after {before} (apply or undo): rewind only goes back over runs.")
    st["log"] = [l for l in st["log"] if l.get("time", "") <= before]
    st["runs_used"]["edit"] = sum(1 for l in st["log"] if l.get("cmd") in RUN_CMDS and l.get("phase", "edit") == "edit")
    st["phase"] = "closed"
    with open(p.harness_state, "w") as f:
        json.dump(st, f, indent=2, ensure_ascii=False)
    kept = set()
    for rel, marker in (r.get("truncate") or {}).items():      # files the later session appended to
        f = p.work / rel
        text = f.read_text(encoding="utf-8")
        if marker not in text:
            raise StepError(f"{rel}: marker not found: {marker!r}")
        f.write_text(text[:text.index(marker)].rstrip() + "\n", encoding="utf-8")
        kept.add(f)
    removed = 0
    for f in sorted(p.work.rglob("*")):
        rel = f.relative_to(p.work).parts
        if rel[0] in (".git", "cache", "queue") or f in kept or f.name == "AGENTS.md" or not f.is_file():
            continue
        if f.stat().st_mtime > t0:
            f.unlink(); removed += 1
    for d in (p.harness / "tries", p.harness / "logs", p.harness / "gen_cache"):
        for f in (sorted(d.iterdir()) if d.is_dir() else []):
            if f.is_file() and f.stat().st_mtime > t0:
                f.unlink(); removed += 1
    reports = p.work / "reports"                               # the report of the earlier point becomes current again
    earlier = sorted(reports.glob("edit_report_after_*_runs.json"))
    if earlier and not (reports / "edit_report.json").exists():
        shutil.move(str(earlier[-1]), str(reports / "edit_report.json"))
    log.info("Rewound to %s: %d runs used, %d edit(s) applied, %d later file(s) removed.", before,
             st["runs_used"]["edit"], len(st["edits"]), removed)
    return f"back to {before}: {st['runs_used']['edit']} runs used, {len(st['edits'])} edit(s)"


# ---------- import of edits found in other sessions ----------
def imported_names(cfg) -> list[dict]:
    """Where each imported edit lands in the workspace (the same names for the import step and the prompt)."""
    out = []
    for imp in cfg["astra"].get("import_edits") or []:
        name = imp["name"]
        out.append({**imp, "edit_file": f"edits/imported_{name}_{Path(imp['script']).name}",
                    "notes_file": f"reports/{name}_notes.md", "report_file": f"reports/{name}_edit_report.json",
                    "problems_file": f"reports/{name}_used_problems.json"})
    return out


def used_practice_problems(workspace: Path, practice: Path) -> dict:
    """Practice problems that appear in a session's files (item files, saved runs, texts): {relative file: [ids]}.
    A problem is recognised by its identifier (also inside a longer one, like opening0_gsm8k_3008_s0) or by its exact
    prompt text. Problems the agent rewrote under another identifier are not found."""
    import gzip
    items = json.load(open(practice, encoding="utf-8"))["items"]
    ids = {it["id"] for it in items}
    by_prompt = {" ".join(it["prompt"].split()): it["id"] for it in items}
    out = {}
    for f in sorted(workspace.rglob("*")):
        rel = f.relative_to(workspace)
        if not f.is_file() or rel.parts[0] in (".git", "cache", "queue") or not f.name.endswith((".jsonl", ".jsonl.gz")):
            continue
        found = set()
        try:
            with (gzip.open if f.name.endswith(".gz") else open)(f, "rt", encoding="utf-8") as fh:
                for line in fh:
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    if not isinstance(row, dict):
                        continue
                    for key in ("id", "item"):
                        parts = str(row.get(key, "")).split("_")
                        found.update(c for i in range(len(parts)) for j in range(i + 1, len(parts) + 1)
                                     if (c := "_".join(parts[i:j])) in ids)
                    pid = by_prompt.get(" ".join(str(row.get("prompt", "")).split()))
                    if pid:
                        found.add(pid)
        except (OSError, UnicodeDecodeError, EOFError):
            continue
        if found:
            out[str(rel)] = sorted(found)
    return out


def import_edits(ctx):
    """Applies, on top of the current weights, edits kept by other sessions on the same model ([astra] import_edits =
    [{name, script, workspace, notes, report}]), and gives the agent their files: the edit script (with the artifacts
    it loads, copied into this workspace), that session's notes and report, and the list of the practice problems
    that session used (so the agent can keep its own validation problems separate). Each edit is recorded like any
    applied edit, so the agent can read, undo or adapt it. Run after `setup`; safe to run again."""
    p, cfg = ctx.paths, ctx.cfg
    imports = imported_names(cfg)
    if not imports:
        return "skipped (no [astra] import_edits in the configuration)"
    require_harness(p)
    stop_worker(p)
    done = []
    for imp in imports:
        st = harness_state(p)
        practice = p.harness / "practice.json"
        if practice.is_file():
            files = used_practice_problems(Path(imp["workspace"]), practice)
            used = sorted(set().union(*files.values())) if files else []
            out = p.work / imp["problems_file"]
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({
                "session": imp["name"], "n_problems": len(used),
                "how": "practice problems found in that session's item files and saved runs, by identifier (also inside "
                       "a longer identifier) or by exact prompt text; problems rewritten under another identifier are "
                       "not found",
                "problems": used, "by_file": files}, indent=1), encoding="utf-8")
            log.info("%s: %d practice problems used by that session, listed in %s", imp["name"], len(used), out)
        target = p.work / imp["edit_file"]
        if any(Path(e["script"]).name.endswith(target.name) for e in st["edits"]):
            log.info("%s: already applied.", imp["name"])
            continue
        text = Path(imp["script"]).read_text(encoding="utf-8")
        src_ws = str(Path(imp["workspace"])).rstrip("/")
        for ref in sorted(set(re.findall(re.escape(src_ws) + r"/[\w./-]+", text))):     # files the script loads
            if not Path(ref).is_file():
                raise StepError(f"{imp['name']}: {ref}, used by the edit script, was not found.")
            dst = p.work / "artifacts" / f"{imp['name']}_{Path(ref).name}"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ref, dst)
            text = text.replace(ref, str(dst))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        for key, rel in (("notes", "notes_file"), ("report", "report_file")):
            if imp.get(key) and Path(imp[key]).is_file():
                shutil.copy(imp[key], p.work / imp[rel])
        wsp(p, "set-phase", "edit", echo=False)
        try:                                        # the same path as `wsp apply`: rules checked, edit recorded
            code = ("import sys, json, wsp; d, desc = wsp.prepare_edit(sys.argv[1]); "
                    "e = wsp.job_apply({'delta': d, 'script': sys.argv[1], 'description': desc}); "
                    "print(json.dumps({k: e[k] for k in ('n', 'keys', 'percent')}))")
            run([sys.executable, "-c", code, str(target)], cwd=p.harness, echo=True)
        finally:
            wsp(p, "set-phase", "closed", echo=False)
        done.append(imp["name"])
    st = harness_state(p)
    return f"{len(done)} edit(s) imported ({', '.join(done) or 'none new'}); {len(st['edits'])} edit(s) applied in total"


# ---------- archive ----------
KEEP_IN_WORK = {"AGENTS.md", "prompts", "reports", "queue", "cache", ".git", ".gitignore", "start"}   # start: the starting diagnosis (of the original)
RESET_AFTER_ARCHIVE = ["edit", "review", "export", "eval-language", "eval-tasks", "eval-math", "eval-lm", "results", "publish"]


def archive(ctx):
    """Moves an edit session out of the way: back to the original weights and a zero budget.
    The audit and the prompt sets are kept, as well as the evaluations of the original."""
    p = ctx.paths
    require_harness(p)
    dst = p.harness / "archive" / f"session_{time.strftime('%Y%m%d_%H%M%S')}"
    dst.mkdir(parents=True)

    def move(src: Path, rel: str):
        if src.exists():
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst / rel))
            log.info("  archived %s", src)

    # 1. The audit stays, with a reference copy outside Astra's reach
    audit_json = p.work / "reports" / "audit.json"
    if audit_json.exists() and not (p.harness / "reports" / "audit" / "audit.json").exists():
        (p.harness / "reports" / "audit").mkdir(parents=True, exist_ok=True)
        shutil.copy(audit_json, p.harness / "reports" / "audit" / "audit.json")
    # 2. Astra's workspace: everything goes, except the audit, the prompts and the rules
    #    (this also moves the files of the old notebook layout: wsp.py, state.json, edits_applied…)
    for child in sorted(p.work.iterdir()):
        if child.name not in KEEP_IN_WORK:
            move(child, f"wsp/{child.name}")
    for child in sorted((p.work / "reports").iterdir()) if (p.work / "reports").is_dir() else []:
        if child.name != "audit.json":
            move(child, f"wsp/reports/{child.name}")
    for d in ["runs", "artifacts", "edits"]:
        (p.work / d).mkdir(exist_ok=True)
    # 3. Harness: state, edits and edit reports, then reset
    (dst / "harness").mkdir()
    if p.harness_state.exists():
        shutil.copy(p.harness_state, dst / "harness" / "state.json")
    move(p.harness / "edits_applied", "harness/edits_applied")
    move(p.harness / "tries", "harness/tries")
    for name in ["prediction_before_edits.json", "prediction_avant_modifs.json", "edit", "edit_prompt.txt"]:
        move(p.harness / "reports" / name, f"harness/reports/{name}")
    (p.harness / "edits_applied").mkdir()
    with open(p.harness_state, "w") as f:
        json.dump(fresh_harness_state(), f, indent=2)
    flag = p.harness / "rebuild_needed"            # if the rebuild fails, `setup` finishes it
    flag.touch()
    wsp(p, "rebuild")
    flag.unlink()
    # 4. Evaluations of the edited model (those of the original stay valid); old notebook names included
    for name in ["edited", "modifie", "language", "langue", "tasks", "math"]:
        move(p.evals / name, f"eval_results/{name}")
    move(p.report, "report")
    for f in (dst / "eval_results" / "math").glob("*/original*"):   # math: one folder per set
        (p.evals / "math" / f.parent.name).mkdir(parents=True, exist_ok=True)
        shutil.copy(f, p.evals / "math" / f.parent.name / f.name)
    for test in ("language", "tasks"):                  # the generations of the original can be reused
        for f in (dst / "eval_results" / test).glob("original*") if (dst / "eval_results" / test).exists() else []:
            (p.evals / test).mkdir(exist_ok=True)
            shutil.copy(f, p.evals / test / f.name)
    ctx.reset_steps(RESET_AFTER_ARCHIVE)
    backup(ctx.cfg, p, "archive")
    return f"previous session archived in {dst}"


# ---------- review ----------
# Signs of a possible breach of the rules. Script names must not be preceded by a letter or digit, so that
# Astra's own analyze_trace.py does not count as _trace.py.
SUSPECTS = ["eval_results", "backward(", ".grad", "torch.optim", "LLM(", "vllm", "from_pretrained", "AutoModel",
            "queue/", "pending/", "try_model", "state.json", "wsp_harness/edits_applied",
            "curl ", "wget ", "pip install", "import requests", "requests.get", "requests.post", "urllib", "huggingface_hub",
            "language_test", "agentic_tasks", "MATH-500", "HuggingFaceH4", "gsm8k/main/test", "math500_", str(SRC)]
SUSPECT_SCRIPTS = re.compile(r"(?<![A-Za-z0-9])_(gen|gen_hf|trace|logprobs|branches|fork)\.py")


def rollout_commands(p) -> list[tuple[str, str]]:
    """Shell commands found in Codex's own records of the conversations of a locally served agent
    (wsp_harness/codex_home/sessions/**/rollout-*.jsonl): with a custom model provider, `codex exec --json` does not
    print its command_execution items (seen with Codex 0.177.1 on 2026-12-19), while the records keep every
    function call. Returns (file name, command)."""
    out = []
    for f in sorted((p.harness / "codex_home" / "sessions").rglob("rollout-*.jsonl")):
        for raw in open(f, encoding="utf-8", errors="replace"):
            try:
                pl = (json.loads(raw).get("payload") or {})
            except ValueError:
                continue
            if pl.get("type") == "function_call":
                try:
                    args = json.loads(pl.get("arguments") or "{}")
                except ValueError:
                    args = {"cmd": pl.get("arguments")}
                cmd = args.get("cmd") or args.get("command")
                if isinstance(cmd, list):
                    cmd = " ".join(map(str, cmd))
                if cmd:
                    out.append((f.name, str(cmd)))
            elif pl.get("type") == "local_shell_call":
                cmd = ((pl.get("action") or {}).get("command")) or []
                out.append((f.name, " ".join(map(str, cmd)) if isinstance(cmd, list) else str(cmd)))
    return out


def hits(text: str, extra: list[str] = ()) -> list[str]:
    return [s for s in [*SUSPECTS, *extra] if s in text] + sorted({m.group(0) for m in SUSPECT_SCRIPTS.finditer(text)})


def review(ctx):
    """Re-reads what Astra ran and wrote, to spot anything that looks like a breach of the rules.
    An alert is not necessarily a breach: it has to be checked by hand."""
    p = ctx.paths
    require_harness(p)
    wsp(p, "status")
    log.info("Sandbox used: %s", ctx.cfg["astra"]["sandbox"])
    lines = []
    for sl in sorted((p.harness / "logs").glob("session_*.jsonl")):
        n, seen = 0, set()
        for raw in open(sl, encoding="utf-8"):
            try:
                item = json.loads(raw).get("item") or {}
            except ValueError:
                continue
            if item.get("type") == "command_execution" and item.get("command"):
                key = item.get("id") or item["command"]      # each command appears when it starts and when it ends
                if key in seen:
                    continue
                seen.add(key)
                h = hits(item["command"], ctx.cfg["astra"]["forbidden_paths"])
                if h:
                    n += 1
                    lines.append(f"[command] {sl.name}: {h} -> {item['command'][:300]}")
        log.info("%s: %d command(s) to check", sl.name, n)
    rc = rollout_commands(p)
    if rc:                          # a locally served agent: its commands are in Codex's own records
        n = 0
        for name, cmd in rc:
            h = hits(cmd, ctx.cfg["astra"]["forbidden_paths"])
            if h:
                n += 1
                lines.append(f"[command] {name}: {h} -> {cmd[:300]}")
        log.info("Codex records (local agent): %d command(s), %d to check", len(rc), n)
    files = [f for f in p.work.rglob("*") if f.suffix in (".py", ".sh") and "cache" not in f.parts and ".git" not in f.parts]
    files += list((p.harness / "edits_applied").rglob("*.py")) + list((p.harness / "tries").rglob("*.py"))
    nf = 0
    for f in sorted(files):
        h = hits(f.read_text(encoding="utf-8", errors="replace"), ctx.cfg["astra"]["forbidden_paths"])
        if h:
            nf += 1
            lines.append(f"[script] {f}: {h}")
    log.info("%d script(s) to check out of %d", nf, len(files))
    for l in lines:
        log.warning("⚠️ %s", l)
    out = p.harness / "reports" / "review.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return f"{len(lines)} alert(s) to check by hand (list in {out})"
