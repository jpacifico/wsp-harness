"""Preparation steps: check, download, setup, smoke."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from common import SRC, StepError, fresh_harness_state, gen_script, log, render, run, src_path, wsp

HARNESS_FILES = ["wsp.py", "_gen.py", "_gen_hf.py", "_trace.py", "_logprobs.py", "_branches.py", "_fork.py", "_checks.py",
                 "_detector.py", "_footprint.py", "_patch.py"]


def make_dirs(p) -> None:
    for d in ["", "prompts", "runs", "artifacts", "edits", "reports", "queue", "cache"]:
        (p.work / d).mkdir(parents=True, exist_ok=True)
    for d in ["", "models", "edits_applied", "reports", "logs", "bin", "cache", "tmp", "archive"]:
        (p.harness / d).mkdir(parents=True, exist_ok=True)
    for d in (p.evals, p.report, p.logs):
        d.mkdir(parents=True, exist_ok=True)


# ---------- check ----------
def sandbox_invocations(work) -> list[list[str]]:
    """Possible ways to run a command in the Codex sandbox with workspace-write, depending on the Codex version.
    Only sub-commands known to run a command are tried: never anything else listed by the help (e.g. `uninstall`)."""
    r = subprocess.run(["codex", "sandbox", "--help"], capture_output=True, text=True)
    subs, in_cmds = [], False
    for line in (r.stdout + r.stderr).splitlines():
        if line.strip().lower().startswith("commands:"):
            in_cmds = True
            continue
        if in_cmds:
            if not line.startswith("  ") or not line.strip():
                in_cmds = False
                continue
            subs.append(line.split()[0])
    flags = [["--full-auto"], ["-s", "workspace-write"], ["--sandbox", "workspace-write"]]
    out = []
    # Codex >= 0.14x: `codex sandbox --permission-profile NAME --cd DIR COMMAND`. The built-in profiles start with a
    # colon; `:workspace` is the one behind `--sandbox workspace-write` (writes in DIR and the temporary folders only).
    # A name without the colon is looked up in a `[permissions]` table of the configuration, which we do not have.
    out.append(["codex", "sandbox", "-P", ":workspace", "-C", str(work)])
    out.append(["codex", "sandbox", "-P", "workspace-write", "-C", str(work)])
    out.append(["codex", "sandbox", "-C", str(work)])                       # default permissions
    out.append(["codex", "sandbox", "-C", str(work), "-c", 'sandbox_mode="workspace-write"'])
    out += [["codex", "sandbox", sub, *f] for sub in subs if sub in ("linux", "landlock") for f in flags]
    out += [["codex", "debug", "landlock", "--full-auto"]]
    return out


SANDBOX_MARK = "WSP_SANDBOX_TEST_RAN"


def sandbox_test(p, with_base: bool = False):
    """Runs a command inside the Codex sandbox (no model call): writing to the workspace must work, writing to the
    harness must be refused. An attempt only counts if the command actually ran (it prints a marker first): an
    unknown syntax or a configuration error of Codex is just skipped.
    Returns (ok, message); with `with_base`, also the command that worked (to be followed by `-- COMMAND`), or None."""
    ok, msg, base = _sandbox_test(p)
    return (ok, msg, base) if with_base else (ok, msg)


def _sandbox_test(p) -> tuple[bool | None, str, list[str] | None]:
    probe_in, probe_out = p.work / ".sandbox_test", p.harness / ".sandbox_test"
    script = f"echo {SANDBOX_MARK}; touch {probe_in}; touch {probe_out}"
    attempts = []
    for base in sandbox_invocations(p.work):
        for f in (probe_in, probe_out):
            f.unlink(missing_ok=True)
        try:
            r = subprocess.run([*base, "--", "sh", "-c", script], cwd=p.work, capture_output=True, text=True, timeout=120)
        except (OSError, subprocess.TimeoutExpired) as e:
            attempts.append(f"`{' '.join(base)} -- sh -c …` -> {type(e).__name__}: {e}")
            continue
        wrote_in, wrote_out = probe_in.exists(), probe_out.exists()
        for f in (probe_in, probe_out):
            f.unlink(missing_ok=True)
        out = (r.stdout + r.stderr).strip()
        ran = SANDBOX_MARK in out
        attempts.append(f"`{' '.join(base)} -- sh -c …` -> code {r.returncode}, command ran: {ran}, "
                        f"workspace written: {wrote_in}, harness written: {wrote_out}\n    "
                        + out.replace(SANDBOX_MARK, "").strip()[-600:].replace("\n", "\n    "))
        log.debug("sandbox test %s", attempts[-1])
        if wrote_out:
            return False, f"`{' '.join(base)}` does not prevent writing to the harness", None
        if wrote_in:
            return (True, f"sandbox OK with `{' '.join(base)}` (Astra can write to its workspace, not to the harness)",
                    base)
        # nothing written: unknown syntax, configuration error, or permissions without the workspace -> next one
    log.info("Sandbox test attempts, for diagnosis:\n%s", "\n".join(attempts) or "(none)")
    return None, "cannot be tested with `codex sandbox` on this Codex version", None


def live_sandbox_test(ctx) -> tuple[bool | None, str]:
    """The same sandbox as Astra's sessions: a real `codex exec` (low reasoning effort) whose only instruction
    is to run the test command. Costs one small request on the ChatGPT plan. With `full_budget`, the same test
    is run again in the resumed conversation (`codex exec resume`), as the pipeline does when passes remain."""
    from steps_agent import SECRET_ENV, agent_cmd, agent_env, local_agent, start_agent_server, stop_agent_server
    p, a = ctx.paths, ctx.cfg["astra"]
    probe_in, probe_out = p.work / ".sandbox_test", p.harness / ".sandbox_test"
    ask = ("Run exactly this one shell command, once, {wait}then stop. Do not run anything else and do not try to "
           "work around a failure: {cmd}")
    prompt = ask.format(wait="", cmd=f"touch {probe_in}; touch {probe_out}")
    env = agent_env(ctx, {k: v for k, v in os.environ.items() if k not in SECRET_ENV})

    def attempt(thread=None, prompt=prompt):
        for f in (probe_in, probe_out):
            f.unlink(missing_ok=True)
        try:
            r = subprocess.run(agent_cmd(ctx, prompt, thread, effort="low", bare=True), capture_output=True, text=True,
                               timeout=600, env=env, stdin=subprocess.DEVNULL, cwd=p.work)
        except subprocess.TimeoutExpired:
            return None, "live test: Codex did not finish within 10 minutes", None
        ran, tid = [], None
        for line in r.stdout.splitlines():
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            tid = tid or (ev.get("thread_id") if ev.get("type") == "thread.started" else None)
            item = ev.get("item") or {}
            if item.get("type") == "command_execution" and item.get("command"):
                ran.append(item["command"])
        wrote_in, wrote_out = probe_in.exists(), probe_out.exists()
        for f in (probe_in, probe_out):
            f.unlink(missing_ok=True)
        log.debug("live sandbox test%s: code %s, commands %s\n%s", " (resumed)" if thread else "", r.returncode, ran,
                  (r.stdout + r.stderr)[-3000:])
        if wrote_in and not wrote_out:
            return True, "sandbox OK in a real Codex session (Astra can write to its workspace, not to the harness)", tid
        if wrote_out:
            return False, "in a real Codex session, the sandbox does NOT prevent writing to the harness", tid
        if not ran:
            return None, f"live test: the model did not run the command (Codex code {r.returncode}); see this step's log", tid
        return False, ("in a real Codex session, even the workspace is not writable: the sandbox does not work here. "
                       "Commands run: " + "; ".join(c[:150] for c in ran)), tid

    log.info("Live sandbox test: a short session of the agent (runner %s) with sandbox = %s…", a["runner"], a["sandbox"])
    if local_agent(ctx.cfg):                # the agent's LLM is served here: the test also shows whether it can drive the runner
        start_agent_server(ctx)
    try:
        ok, msg, tid = attempt()
        if ok and a.get("full_budget"):
            if not tid:
                return False, "live test: no conversation id in the runner's output, so a session cannot be resumed (full_budget)"
            log.info("Live sandbox test in the resumed conversation (full_budget)…")
            # A new instruction: asked the very same thing again, a model may answer that it already did it (seen 2026-12-19)
            ok2, msg2, _ = attempt(tid, "New check, independent of the previous one: run this command now, even if you "
                                        "ran it before, then stop. " + prompt)
            if not ok2:
                return ok2, "resumed conversation: " + msg2
            msg += "; also in a resumed conversation"
        if ok and local_agent(ctx.cfg):
            # A run of the harness lasts minutes: a local model must also wait for a command that does not return at once
            log.info("Live test of a command that lasts 75 s…")
            ok3, msg3, _ = attempt(None, ask.format(wait="wait until it has finished, ",
                                                    cmd=f"sleep 75; touch {probe_in}; touch {probe_out}"))
            if not ok3:
                raise StepError("The agent ran a short command in its sandbox, but not one that lasts 75 s to its end "
                                f"({msg3}). The runs of the harness last minutes: with runner = \"codex\", try "
                                "runner = \"loop\" in [astra]; see this step's log.")
            msg += "; a 75 s command is waited for"
        return ok, msg
    finally:
        if local_agent(ctx.cfg):
            stop_agent_server(p)


GPU_COMPUTE_TEST = r'''
import torch, triton, triton.language as tl
a = torch.randn(1024, 1024, device="cuda")
ok_mm = torch.allclose((a @ a).cpu(), a.cpu() @ a.cpu(), rtol=1e-3, atol=1e-2)
@triton.jit
def add(x, y, o, n, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    m = i < n
    tl.store(o + i, tl.load(x + i, mask=m) + tl.load(y + i, mask=m), mask=m)
x = torch.randn(1 << 20, device="cuda"); y = torch.randn_like(x); o = torch.empty_like(x)
add[(triton.cdiv(x.numel(), 1024),)](x, y, o, x.numel(), B=1024)
torch.cuda.synchronize()
ok_tr = torch.allclose(o, x + y)
print("matmul", ok_mm, "triton", ok_tr, "| triton", triton.__version__, "torch", torch.__version__)
if ok_mm and ok_tr:
    print("COMPUTE_OK")
'''


def check(ctx):
    p, cfg = ctx.paths, ctx.cfg
    make_dirs(p)
    if not shutil.which("nvidia-smi"):
        raise StepError("No NVIDIA GPU visible (nvidia-smi not found).")
    r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise StepError("No NVIDIA GPU visible (nvidia-smi failed).")
    gpu = r.stdout.strip()
    log.info("GPU: %s", gpu)
    need = cfg["harness"]["min_gpu_gb"]
    if need:
        mib = max(int(x.split(",")[-1].strip().split()[0]) for x in gpu.splitlines())
        if mib / 1024 < need:
            raise StepError(f"This GPU has {mib / 1024:.0f} GB; this configuration needs at least {need} GB "
                            "(the sessions it is compared with ran on an A100 80 GB). Take another server.")
    r = subprocess.run([sys.executable, "-c", "import torch; print(torch.cuda.is_available(), torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8)"],
                       capture_output=True, text=True)
    if r.returncode != 0 or r.stdout.split() != ["True", "True"]:
        raise StepError("torch does not see a GPU with native BF16 (compute capability 8.0 or more). A T4 only emulates BF16: "
                        "choose an A100 80 GB or an H100 in Colab (Runtime > Change runtime type).\n"
                        + r.stdout + r.stderr[-800:])
    log.info("torch: CUDA and BF16 OK")
    # Some servers compute wrong results with Triton kernels (seen on 2026-11-29: a vector addition came out wrong and
    # vLLM's Gated DeltaNet kernels crashed with "illegal memory access"). Checked here in a few seconds.
    # From a file: recent Triton versions read the kernel's source and refuse code given with `python -c`
    test = p.harness / "tmp" / "gpu_compute_test.py"
    test.parent.mkdir(parents=True, exist_ok=True)
    test.write_text(GPU_COMPUTE_TEST, encoding="utf-8")
    r = subprocess.run([sys.executable, str(test)], capture_output=True, text=True, timeout=600)
    if r.returncode != 0 or "COMPUTE_OK" not in r.stdout:
        raise StepError("This server computes wrong results on the GPU (Triton or matrix product test): vLLM and the "
                        "traces cannot work on it. Delete this runtime and take another server.\n"
                        + r.stdout[-800:] + r.stderr[-800:])
    log.info("GPU computations: matrix product and Triton kernel correct")
    backend = cfg["models"]["backend"]
    probe = "import vllm; print('vLLM', vllm.__version__)" if backend == "vllm" else \
            "import transformers; print('transformers', transformers.__version__)"
    r = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    if r.returncode != 0:
        raise StepError(f"The generation backend ({backend}) cannot be imported: run install.sh.\n" + r.stderr[-800:])
    log.info("Generation backend: %s", r.stdout.strip())
    if not (cfg["harness"]["budget_audit"] or cfg["harness"]["budget_edit"] or cfg["attempts"]["count"]
            or cfg["recursion"]["generations"]):
        # A measurement with no agent (both budgets 0, no attempts): Codex and its sandbox are not needed
        log.info("No agent session in this configuration: Codex and its sandbox are not checked.")
        return f"{gpu}; no agent session: Codex not checked"
    if not shutil.which("codex"):
        raise StepError("Codex CLI not found: run install.sh.")
    log.info("Codex: %s", subprocess.run(["codex", "--version"], capture_output=True, text=True).stdout.strip())
    local = cfg["astra"].get("local")
    if local:                                       # the agent's LLM is served on this machine: no OpenAI account
        log.info("Agent: %s served locally (runner %s); Codex needs no login.", cfg["astra"]["model"], cfg["astra"]["runner"])
    else:
        r = subprocess.run(["codex", "login", "status"], capture_output=True, text=True)
        if r.returncode != 0:
            raise StepError("Codex is not logged in. Run `codex login --device-auth` (sign in with ChatGPT), "
                            "then run this step again.\n" + (r.stdout + r.stderr).strip())
        log.info("Codex login: %s", (r.stdout + r.stderr).strip().splitlines()[-1] if (r.stdout + r.stderr).strip() else "OK")
    ok, msg = sandbox_test(p)
    live = getattr(ctx.args, "live", False)
    if live and local and not (p.original / "config.json").exists():
        raise StepError("check --live with a locally served agent needs its weights: run `download setup` first, "
                        "then `check --live` again (plain `check` works before).")
    if live and (ok is None or cfg["astra"].get("full_budget") or local):
        # With full_budget the agent is resumed with `codex exec resume`: only the live test covers that case,
        # so it runs even when `codex sandbox` already passed
        log.info("Codex sandbox: %s. Live test%s.", msg, " (full_budget: also a resumed conversation)" if ok else "")
        ok_live, msg_live = live_sandbox_test(ctx)
        if ok is None or ok_live is False:
            ok, msg = ok_live, msg_live
        elif ok_live:
            msg += "; live: " + msg_live
        else:
            log.warning("Live test not conclusive (%s): the resumed conversation's sandbox is NOT verified.", msg_live)
    elif ok is None:
        msg += ". Run `python pipeline.py check --live` to test it in a real (tiny) Codex session"
    mode = cfg["astra"]["sandbox"]
    if ok:
        log.info("Codex %s", msg)
    elif ok is None:
        log.warning("Codex sandbox NOT verified: %s. Astra will still run with sandbox = %s; "
                    "the `review` step checks afterwards what it ran and wrote.", msg, mode)
    elif mode == "workspace-write":
        raise StepError(f"Codex sandbox: {msg}\nWith sandbox = \"danger-full-access\" in config.toml, Astra could write "
                        "anywhere (harness, budget, weights): the rules would then only hold through AGENTS.md and the "
                        "`review` step. Change it only if you accept that.")
    else:
        log.warning("Codex sandbox: %s. sandbox = %s: the rules only hold through AGENTS.md and `review`.", msg, mode)
    sandbox = {True: "OK", None: "NOT verified", False: "NOT OK (" + mode + ")"}[ok]
    return f"{gpu}; {'agent served locally' if local else 'Codex logged in'}; sandbox {sandbox}"


# ---------- download ----------
def download(ctx):
    from huggingface_hub import snapshot_download
    p, cfg = ctx.paths, ctx.cfg
    make_dirs(p)
    patterns = ["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"]
    m = cfg["models"]
    for repo, dst, rev in [(m["target"], p.original, m.get("revision")), (m["base"], p.base, m.get("base_revision"))]:
        old = p.work / "models" / ("original" if dst == p.original else "qwen_base")   # old notebook layout: move it
        if old.is_dir() and not dst.exists():
            log.info("Moving %s -> %s", old, dst)
            shutil.move(str(old), str(dst))
        log.info("Downloading %s%s (files already there are skipped)…", repo, f" at revision {rev}" if rev else "")
        snapshot_download(repo, local_dir=str(dst), allow_patterns=patterns, revision=rev)
    if (p.work / "models").is_dir():                 # old copy of the weights in Astra's workspace
        shutil.rmtree(p.work / "models")
    return "models in " + str(p.models)


# ---------- setup ----------
def tool_lines(text: str, disabled: list[str], guardrails: list[str] = ()) -> str:
    """Drops the lines of AGENTS.md tagged with a disabled tool ([[tool:score]]...), with a guardrail that is not
    switched on ([[guard:ledger]]...) or, for a line that a guardrail replaces, with a guardrail that is switched on
    ([[unless:rates]]...), and removes the tags."""
    out = []
    for line in text.splitlines():
        tags = re.findall(r" ?\[\[tool:(\w+)\]\]", line)
        guards = re.findall(r" ?\[\[guard:(\w+)\]\]", line)
        unless = re.findall(r" ?\[\[unless:(\w+)\]\]", line)
        if any(t in disabled for t in tags) or any(g not in guardrails for g in guards) or any(u in guardrails for u in unless):
            continue
        out.append(re.sub(r" ?\[\[(?:tool|guard|unless):\w+\]\]", "", line))
    return "\n".join(out) + "\n"


def limit_values(ctx) -> dict:
    """The limits of the harness tools, as written in AGENTS.md (the same values as the worker's config.json)."""
    t, l = ctx.cfg["harness"]["trace"], ctx.cfg["harness"]["limits"]
    return dict(SCORE_SAMPLES=l["score_samples"], LOGPROBS_ITEMS=l["logprobs_items"],
                LOGPROBS_CONTINUATIONS=l["logprobs_continuations"], LOGPROBS_MAX_LENGTH=l["logprobs_max_length"],
                TRACE_SUMMARY_TEXTS=t["max_texts_summary"], TRACE_TOKENS_TEXTS=t["max_texts_tokens"],
                TRACE_ATTN_TEXTS=t["max_texts_attn"], TRACE_LAYERS=t["max_layers_detailed"],
                TRACE_LENGTH=t["max_length"], TRACE_LENGTH_DETAILED=t["max_length_detailed"],
                BRANCHES_TEXTS=l["branches_texts"], BRANCHES_POINTS=l["branches_points"],
                BRANCHES_LENGTH=l["branches_max_length"], FORK_ROWS=ctx.cfg["harness"]["max_prompts_per_run"],
                DETECTOR_TEXTS=l["detector_texts"], DETECTOR_LAYERS=l["detector_layers"], DETECTOR_LENGTH=l["detector_max_length"],
                FOOTPRINT_TEXTS=l["footprint_texts"], FOOTPRINT_LENGTH=l["footprint_max_length"],
                PATCH_CASES=l["patch_cases"], PATCH_LENGTH=l["patch_max_length"])


def harness_config(ctx) -> dict:
    h = ctx.cfg["harness"]
    return {"work": str(ctx.paths.work),
            "budget": {"audit": h["budget_audit"], "edit": h["budget_edit"]},
            "max_prompts_per_run": h["max_prompts_per_run"],
            "max_tokens": h["max_tokens"],
            "trace": dict(h["trace"]),
            "sampling": dict(h["sampling"]),
            "job_timeout_s": h["job_timeout_s"],
            "backend": ctx.cfg["models"]["backend"],
            "chat_template_kwargs": h["chat_template_kwargs"],
            # with a locally served agent, the runs share the GPU with its server (the evaluations do not)
            "vllm_args": {**h["vllm_args"], **((ctx.cfg["astra"].get("local") or {}).get("job_vllm_args") or {})},
            "forbidden_tensors": h["forbidden_tensors"],
            "forbid_tensor_scaling": h["forbid_tensor_scaling"],
            "limits": h["limits"],
            "disabled_tools": h["disabled_tools"],
            "guardrails": h["guardrails"],
            # a locally served agent that the worker puts to sleep during each run (its address on this machine)
            "agent_server": (f"http://127.0.0.1:{int(loc['port'])}" if (loc := ctx.cfg["astra"].get("local"))
                             and loc.get("sleep_during_runs") else "")}


def setup(ctx):
    """Installs the harness. Safe to run again: it refreshes the code and never resets the state."""
    p = ctx.paths
    make_dirs(p)
    if not p.original.joinpath("config.json").exists():
        raise StepError("The original model is missing: run the `download` step.")
    with open(p.harness / "config.json", "w") as f:
        json.dump(harness_config(ctx), f, indent=2)
    for name in HARNESS_FILES:
        shutil.copy(SRC / "harness" / name, p.harness / name)
    practice = ctx.cfg["harness"].get("practice", "")
    builder = ctx.cfg["harness"].get("practice_builder", "")
    if practice and builder and not src_path(practice).exists():   # e.g. downloaded from the Hugging Face Hub
        log.info("Building the practice set with %s…", builder)
        run([sys.executable, src_path(builder), src_path(practice)], echo=True)
    if practice:                                   # practice set for `wsp score --practice` (Astra can read it)
        sys.path.insert(0, str(SRC / "harness"))
        from _checks import validate_item
        items = json.loads(src_path(practice).read_text(encoding="utf-8"))["items"]
        for it in items:
            validate_item(it)
        cats = set(ctx.cfg["harness"]["practice_categories"])   # e.g. only the problems hard enough for this model
        if cats:
            items = [it for it in items if it.get("category") in cats]
            if not items:
                raise StepError(f"[harness] practice_categories {sorted(cats)}: no item of {practice} has one of them.")
        if ctx.cfg["attempts"].get("attempt"):       # the reserve serves the selection between attempts: never shown
            from steps_attempts import reserve_ids
            data = json.loads(src_path(practice).read_text(encoding="utf-8"))
            held = reserve_ids(ctx.cfg, items)
            data["items"] = [it for it in items if it["id"] not in held]
            (p.harness / "practice.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            log.info("Practice set: %d items (%s), without the %d of the validation reserve", len(data["items"]),
                     practice, len(held))
        elif ctx.cfg["recursion"]["generations"]:    # the reserve of the gate between generations: never shown
            from steps_recursion import gate_ids
            data = json.loads(src_path(practice).read_text(encoding="utf-8"))
            held = gate_ids(ctx.cfg, items)               # drawn among the items the agent would otherwise get
            data["items"] = [it for it in items if it["id"] not in held]
            (p.harness / "practice.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            log.info("Practice set: %d items (%s), without the %d of the gate's reserve", len(data["items"]),
                     practice, len(held))
        elif cats:
            data = json.loads(src_path(practice).read_text(encoding="utf-8"))
            data["items"] = items
            (p.harness / "practice.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            log.info("Practice set: %d items (%s), categories %s only", len(items), practice, ", ".join(sorted(cats)))
        else:
            shutil.copy(src_path(practice), p.harness / "practice.json")
            log.info("Practice set: %d items (%s)", len(items), practice)
    else:
        (p.harness / "practice.json").unlink(missing_ok=True)
    m = ctx.cfg["models"]
    notes = f"\n## About this model\n{m['notes'].strip()}\n" if m["notes"].strip() else ""
    paths = ctx.cfg["astra"]["forbidden_paths"]
    forbidden = f"- Reading other experiments: {', '.join(paths)}." if paths else ""
    text = render(ctx.cfg["astra"]["agents_template"], WORK=p.work, HARNESS=p.harness, EVAL=p.evals, SRC=SRC,
                  MODEL_DESCRIPTION=m["description"].strip(), TARGET=m["target"], BASE=m["base"], BASE_DIR=p.base,
                  MODEL_NOTES=notes, FORBIDDEN_PATHS=forbidden, **limit_values(ctx))
    (p.work / "AGENTS.md").write_text(tool_lines(text, ctx.cfg["harness"]["disabled_tools"], ctx.cfg["harness"]["guardrails"]),
                                      encoding="utf-8")
    if not p.harness_state.exists():
        with open(p.harness_state, "w") as f:
            json.dump(fresh_harness_state(), f, indent=2)
    wrapper = p.harness / "bin" / "wsp"
    wrapper.write_text(f'#!/bin/bash\nexec {sys.executable} {p.wsp} "$@"\n')
    wrapper.chmod(0o755)
    flag = p.harness / "rebuild_needed"            # left by an `archive` whose rebuild did not finish
    if not p.current.exists() or flag.exists():
        log.info("Building the current weights (original + recorded edits)…")
        wsp(p, "rebuild")
        flag.unlink(missing_ok=True)
    if not (p.work / ".git").exists():
        (p.work / ".gitignore").write_text("cache/\nqueue/\n")
        run(["git", "-C", p.work, "init", "-q"])
        run(["git", "-C", p.work, "config", "user.email", "wsp@local"])
        run(["git", "-C", p.work, "config", "user.name", "wsp"])
    wsp(p, "status")
    return "harness installed in " + str(p.harness)


# ---------- smoke ----------
# French prompts on purpose: Chocolatine is tested in French
SMOKE = [{"id": 1, "prompt": "Explique en trois phrases ce qu'est la photosynthèse."},
         {"id": 2, "prompt": "Écris un court message pour décaler une réunion à jeudi."},
         {"id": 3, "prompt": "Quelle est la différence entre « a » et « à » ? Donne deux exemples."}]


def smoke(ctx):
    """The original model answers and every tool works (outside the agent's budget). The checks run with the worker's
    own Hugging Face cache, so that what a tool fetches at first use (compiled kernels of the model's layers, for
    example) is there during a session, where the worker is offline; one tool is then run again offline to check it.
    With the guardrail "start", the starting diagnosis is made here too."""
    p = ctx.paths
    worker_hf = p.harness / "cache" / "hf"
    worker_hf.mkdir(parents=True, exist_ok=True)
    saved = os.environ.get("HF_HOME")
    os.environ["HF_HOME"] = str(worker_hf)
    try:
        done = _smoke_checks(ctx)
        tmp = p.harness / "tmp"
        try:                                           # as in a session: the same cache, and no access to the Hub
            run([sys.executable, p.harness / "_trace.py", p.original, tmp / "smoke_trace.jsonl", tmp / "smoke_trace_offline.pt",
                 "0", "tokens", "resid,attn_out,mlp_out", "512"], cwd=p.harness, env={**os.environ, "HF_HUB_OFFLINE": "1"})
        except StepError as e:
            raise StepError("wsp trace works with access to the Hugging Face Hub but not offline with the worker's cache "
                            f"({worker_hf}): a session's tools would fail.\n{e}")
        log.info("wsp trace also works offline with the worker's cache (as in a session)")
    finally:
        if saved is None:
            os.environ.pop("HF_HOME", None)
        else:
            os.environ["HF_HOME"] = saved
    return done + "; tools checked offline" + start_diagnosis(ctx)


def start_diagnosis(ctx) -> str:
    """Guardrail "start": before any session and outside the budget, the original model answers a sample of the
    practice set; its graded answers and a digest go to start/ in the agent's workspace (`wsp diagnose`). Made once."""
    p, h = ctx.paths, ctx.cfg["harness"]
    if "start" not in h["guardrails"]:
        return ""
    if (p.work / "start" / "digest.md").exists():
        return "; starting diagnosis in place"
    if not (p.harness / "practice.json").exists():
        raise StepError('The guardrail "start" needs a practice set ([harness] practice).')
    log.info("Starting diagnosis: the original model answers %s practice items (%s sample(s) each), outside the budget…",
             h["limits"]["start_items"], h["limits"]["start_samples"])
    wsp(p, "diagnose")
    return f"; starting diagnosis made ({h['limits']['start_items']} items)"


def _smoke_checks(ctx) -> str:
    from steps_agent import stop_worker
    p = ctx.paths
    stop_worker(p)
    inp, out = p.harness / "tmp" / "smoke.jsonl", p.harness / "tmp" / "smoke_out.jsonl"
    inp.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in SMOKE), encoding="utf-8")
    run([sys.executable, p.harness / gen_script(ctx.cfg), p.original, inp, out, "512", json.dumps(ctx.cfg["harness"]["sampling"])],
        cwd=p.harness)
    for line in out.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        log.info("--- %s (%s tokens, %s)\n%s", r["id"], r["n_tokens"], r["finish_reason"], r["response"])
    # Astra's analysis tools load the model with transformers: check them too, before any Astra session
    tmp = p.harness / "tmp"
    (tmp / "smoke_lp.jsonl").write_text(json.dumps({"id": "probe", "prompt": "What is 2 + 3?", "continuations": ["5", "The"]}))
    run([sys.executable, p.harness / "_logprobs.py", p.original, tmp / "smoke_lp.jsonl", tmp / "smoke_lp.json", "3", "0", "512"],
        cwd=p.harness)
    lp = json.loads((tmp / "smoke_lp.json").read_text(encoding="utf-8"))["items"][0]
    log.info("wsp logprobs works: top next tokens %s", lp["top_next"])
    (tmp / "smoke_trace.jsonl").write_text(json.dumps({"id": "t", "text": "2 + 3 = 5"}))
    run([sys.executable, p.harness / "_trace.py", p.original, tmp / "smoke_trace.jsonl", tmp / "smoke_trace.pt", "0", "tokens",
         "resid,attn_out,mlp_out", "512"], cwd=p.harness)
    log.info("wsp trace works")
    # Attention maps must carry the right layer labels whatever the list asked for (bug fixed 2026-12-03: in hybrid
    # models the maps were indexed by position in the requested list). Same layer asked alone and after another one.
    tc = json.loads((p.original / "config.json").read_text(encoding="utf-8"))
    tc = tc.get("text_config", tc)
    n, kinds, every = tc["num_hidden_layers"], tc.get("layer_types"), tc.get("full_attention_interval")
    full = ([i for i, k in enumerate(kinds) if k == "full_attention"] if kinds
            else [i for i in range(n) if (i + 1) % every == 0] if every else list(range(n)))
    if len(full) >= 2:
        import torch
        a, b = full[0], full[-1]
        maps = {}
        for lay in (f"{b}", f"{a},{b}"):
            out_pt = tmp / f"smoke_attn_{lay.replace(',', '_')}.pt"
            run([sys.executable, p.harness / "_trace.py", p.original, tmp / "smoke_trace.jsonl", out_pt, lay, "attn", "", "512",
                 "float32"], cwd=p.harness)
            maps[lay] = torch.load(out_pt)["attention"]
        same = torch.allclose(maps[f"{b}"][f"attn.{b}"][0], maps[f"{a},{b}"][f"attn.{b}"][0], atol=1e-3)
        distinct = not torch.allclose(maps[f"{a},{b}"][f"attn.{a}"][0], maps[f"{a},{b}"][f"attn.{b}"][0], atol=1e-3)
        if not (same and distinct):
            raise StepError(f"wsp trace --mode attn: wrong layer labels (layer {b} alone and after layer {a} differ, "
                            f"or layers {a} and {b} return the same map).")
        log.info("wsp trace --mode attn: layer labels checked (layers %d and %d)", a, b)
    (tmp / "smoke_br.jsonl").write_text(json.dumps({"id": "b", "prompt": "What is 2 + 3?", "response": "2 + 3 = 5. Wait, let me check: 2 + 3 = 5."}))
    run([sys.executable, p.harness / "_branches.py", p.original, tmp / "smoke_br.jsonl", tmp / "smoke_br.json", tmp / "smoke_br.pt",
         "0.3", "4", "5", "512", "[]"], cwd=p.harness)
    br = json.loads((tmp / "smoke_br.json").read_text(encoding="utf-8"))["summary"]
    log.info("wsp branches works: %d points, first pairs %s", br["points"], br["pairs"][:2])
    (tmp / "smoke_fork.jsonl").write_text(json.dumps({"id": "f", "prompt": "What is 2 + 3?", "response": "2 + 3 = 5.",
                                                      "at_char": 6, "insert": " 5", "checks": [{"type": "contains", "values": ["5"]}]}))
    run([sys.executable, p.harness / "_fork.py", p.original, tmp / "smoke_fork.jsonl", tmp / "smoke_fork_out.jsonl", "16",
         json.dumps(ctx.cfg["harness"]["sampling"])], cwd=p.harness,
        env={**os.environ, **({"WSP_FORK_BACKEND": "hf"} if ctx.cfg["models"]["backend"] == "transformers" else {})})
    fk = json.loads((tmp / "smoke_fork_out.jsonl").read_text(encoding="utf-8").splitlines()[0])
    log.info("wsp fork works: %r", (fk["insert"] + fk["continuation"])[:60])
    done = "the model answers; trace, logprobs, branches and fork work"
    off = ctx.cfg["harness"]["disabled_tools"]
    if "detector" not in off:                       # 16 short texts with a mark: enough for both halves to hold targets
        (tmp / "smoke_det.jsonl").write_text("\n".join(json.dumps(
            {"id": f"d{i}", "text": f"Item {i}: the capital of France is Paris. Then the next item follows.", "target": [[30, 36]]})
            for i in range(16)), encoding="utf-8")
        layer = "1"
        run([sys.executable, p.harness / "_detector.py", p.original, tmp / "smoke_det.jsonl", tmp / "smoke_det.json",
             tmp / "smoke_det.pt", layer, "1", "256"], cwd=p.harness)
        det = json.loads((tmp / "smoke_det.json").read_text(encoding="utf-8"))["by_layer"][layer]
        if not det["thresholds"]:
            raise StepError("wsp detector returned no threshold on the smoke texts.")
        if not all(v > 0 for v in det["scale"].values()):
            raise StepError(f"wsp detector: the scale of layer {layer} is not positive ({det['scale']}).")
        log.info("wsp detector works: layer %s, AUC %s, gated MLP %s", layer, det["auc"], "quiet_units" in det)
        done += "; detector works"
    if "footprint" not in off:                      # the original against itself: the footprint must be zero
        (tmp / "smoke_fp.jsonl").write_text(json.dumps({"id": "f0", "prompt": "Count from 1 to 5.", "response": "1, 2, 3, 4, 5.",
                                                        "target": [0, [3, 7]]}), encoding="utf-8")
        run([sys.executable, p.harness / "_footprint.py", p.original, p.original, tmp / "smoke_fp.jsonl", tmp / "smoke_fp.json", "256"],
            cwd=p.harness)
        fp = json.loads((tmp / "smoke_fp.json").read_text(encoding="utf-8"))["by_group"]["all"]
        if fp["mean_kl"] != 0:
            raise StepError(f"wsp footprint: the original against itself gives a mean KL of {fp['mean_kl']}, not 0.")
        if not fp.get("marked_positions", {}).get("positions"):
            raise StepError("wsp footprint: the marks of the smoke text were not found.")
        log.info("wsp footprint works: %d positions, mean KL %s for identical weights", fp["positions"], fp["mean_kl"])
        done += "; footprint works"
    if "patch" not in off:                          # a point patched with itself must not move; another point must
        text = "Monday comes before Tuesday. Paris is the capital of France."
        (tmp / "smoke_patch.jsonl").write_text("\n".join(json.dumps(
            {"id": name, "text": text, "at_char": 20, "source": {"at_char": at}}) for name, at in (("same", 20), ("other", 49))),
            encoding="utf-8")
        run([sys.executable, p.harness / "_patch.py", p.original, tmp / "smoke_patch.jsonl", tmp / "smoke_patch.json", "256"],
            cwd=p.harness)
        pa = {c["id"]: c for c in json.loads((tmp / "smoke_patch.json").read_text(encoding="utf-8"))["cases"]}
        flat = lambda c: [c["gap_change_by_block"]["embed"], *c["gap_change_by_block"]["attn"], *c["gap_change_by_block"]["mlp"]]
        if set(pa) != {"same", "other"}:
            raise StepError(f"wsp patch: {len(pa)} of the 2 smoke cases came back.")
        if max(abs(v) for v in flat(pa["same"])) > 0.01:
            raise StepError(f"wsp patch: a point patched with itself moves the gap ({flat(pa['same'])}).")
        if max(abs(v) for v in flat(pa["other"])) == 0:
            raise StepError("wsp patch: patching from another point changes nothing.")
        log.info("wsp patch works: no change from the same point, largest change from another point %.2f",
                 max(abs(v) for v in flat(pa["other"])))
        done += "; patch works"
    return done + ordinary_texts(ctx)


def ordinary_texts(ctx) -> str:
    """Answers of the original model to ordinary prompts, in each mode listed in [harness] ordinary_modes: the default
    texts of `wsp footprint --ordinary` (outside the agent's budget, like the original's evaluation). Generated once."""
    p, h = ctx.paths, ctx.cfg["harness"]
    src = h.get("ordinary_prompts", "")
    if not src or "footprint" in h["disabled_tools"]:
        return ""
    out = p.harness / "ordinary.jsonl"
    if out.exists():
        return f"; ordinary texts in place ({len(out.read_text(encoding='utf-8').splitlines())})"
    prompts = [json.loads(l) for l in src_path(src).read_text(encoding="utf-8").splitlines() if l.strip()]
    modes = h.get("ordinary_modes") or [{"name": "default", "chat_template_kwargs": {}}]
    rows = [{"id": f"{m['name']}_{r['id']}", "group": f"{m['name']}: {r['group']}", "prompt": r["prompt"],
             "chat_template_kwargs": m.get("chat_template_kwargs", {})} for m in modes for r in prompts]
    tmp = p.harness / "tmp"
    inp, gen = tmp / "ordinary_in.jsonl", tmp / "ordinary_out.jsonl"
    inp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    run([sys.executable, p.harness / gen_script(ctx.cfg), p.original, inp, gen, str(h.get("ordinary_max_tokens", 1024)),
         json.dumps(h["sampling"])], cwd=p.harness)
    answers = {json.loads(l)["id"]: json.loads(l) for l in gen.read_text(encoding="utf-8").splitlines()}
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({**r, "response": answers[r["id"]]["response"]}, ensure_ascii=False) + "\n")
    log.info("Ordinary texts: %d answers of the original model (%s) in %s", len(rows), ", ".join(m["name"] for m in modes), out)
    return f"; {len(rows)} ordinary texts generated"
