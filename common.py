"""Shared helpers of the pipeline: configuration, paths, logging, subprocesses, backups."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

if sys.version_info < (3, 11):
    sys.exit("Python 3.11 or newer is required (tomllib module).")
import tomllib

SRC = Path(__file__).resolve().parent          # folder of the code (this repo)
log = logging.getLogger("wsp")


class StepError(Exception):
    """A step failed, with a message meant for the user."""


# ---------- configuration and paths ----------
def load_config(path: str | Path | None = None, attempt: int | None = None, deepen: bool = False) -> dict:
    """The configuration of a file. With `attempt`, the configuration of that independent attempt ([attempts]);
    with `deepen` as well, of its continuation after the selection."""
    cfg = _load_config(path)
    return attempt_config(cfg, attempt, deepen) if attempt else cfg


def attempt_config(cfg: dict, i: int, deepen: bool = False) -> dict:
    """One of the independent attempts of [attempts]: the same experiment in its own folders, with the per-attempt
    budget, a shorter evaluation, and the parent experiment and the other attempts off limits.
    deepen: the same attempt continued in place with [attempts] deepen_passes more passes (step `deepen`)."""
    import copy
    at = cfg["attempts"]
    if not 1 <= i <= at["count"]:
        raise StepError(f"--attempt {i}: this configuration has {at['count']} attempt(s) ([attempts] count).")
    c = copy.deepcopy(cfg)
    root = cfg["paths"]["root"].rstrip("/")
    c["paths"]["root"] = f"{root}_a{i}"
    for k in ("backup_dir", "runs_folder"):
        if cfg["paths"].get(k):
            c["paths"][k] = cfg["paths"][k].rstrip("/") + (f"_a{i}" if k == "backup_dir" else f"-a{i}")
    c["models"]["export_name"] = f"{cfg['models']['export_name']}-a{i}"
    c["harness"]["budget_edit"] = at["budget"] + (at["deepen_passes"] if deepen else 0)
    if deepen:                                        # the session goes on in the same workspace, with its notes
        c["astra"]["continue_session"] = True
        c["astra"]["continue_context"] = at["deepen_prompt"]
    others = [root + "/"] + [f"{root}_a{j}/" for j in range(1, at["count"] + 1) if j != i]
    c["astra"]["forbidden_paths"] = list(cfg["astra"]["forbidden_paths"]) + others
    e = c["eval"]                                     # the full evaluation is for the selected attempt only
    e["math_sets"] = [s for s in e["math_sets"] if s in at["eval_sets"]]
    e["control_no_thinking"], e["no_thinking_models"] = False, []
    e["mc_tasks"], e["gen_tasks"], e["tasks_test"], e["language_test"] = [], [], "", ""
    c["probe"]["file"] = ""
    c["attempts"] = {**at, "count": 0, "attempt": i, "of": at["count"]}
    return c


def _load_config(path: str | Path | None = None) -> dict:
    path = Path(path or os.environ.get("WSP_CONFIG") or SRC / "config.toml")
    if not path.is_absolute() and not path.exists():
        path = SRC / path
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    cfg["_file"] = str(path)
    m = cfg["models"]
    if "target" not in m and "chocolatine" in m:     # older config files
        m["target"] = m["chocolatine"]
    m.setdefault("backend", "vllm")
    m.setdefault("description", m["target"])
    m.setdefault("notes", "")
    cfg["astra"].setdefault("audit_criteria", DEFAULT_AUDIT_CRITERIA)
    a, h, e = cfg["astra"], cfg["harness"], cfg["eval"]
    a.setdefault("audit", True)                      # false: no audit session (e.g. a fixed protocol to replicate)
    a.setdefault("edit_prompt", "prompts/edit.md")
    a.setdefault("forbidden_paths", [])               # other experiments on the same server, off limits for Astra
    a.setdefault("agents_template", "harness/AGENTS.md")   # the rules and tool descriptions given to the agent
    # What drives the agent's LLM: "codex" (the Codex CLI), or "loop" (agent_loop.py: one shell command per reply, run
    # in the Codex sandbox; for a local model that cannot follow Codex's own protocol)
    a.setdefault("runner", "codex")
    if a["runner"] not in ("codex", "loop"):
        raise SystemExit(f'[astra] runner: "{a["runner"]}" is not "codex" or "loop"')
    if a.get("local"):                                # [astra.local]: the agent's LLM is served on this machine by vLLM
        for k, v in LOCAL_AGENT_DEFAULTS.items():
            a["local"].setdefault(k, v)
    elif a["runner"] == "loop":
        raise SystemExit('[astra] runner = "loop" needs a locally served model ([astra.local])')
    at = cfg.setdefault("attempts", {})               # the budget split into independent sessions (steps attempts, select)
    for k, v in [("count", 0), ("budget", 0), ("selection_problems", 512), ("selection_samples", 1), ("seed", 20261204),
                 ("eval_sets", ["math500"]), ("deepen_passes", 0), ("deepen_prompt", "prompts/continue_session.md")]:
        at.setdefault(k, v)
    rc = cfg.setdefault("recursion", {})              # the model as its own agent over several sessions (step `recurse`)
    for k, v in [("generations", 0), ("passes", 0), ("gate_problems", 512), ("gate_samples", 1), ("gate_categories", []),
                 ("seed", 20261219), ("min_gain", 0.0), ("continue_prompt", "prompts/continue_generation.md"),
                 ("session_min", 0),          # a session's time limit (one number, or one per generation); 0: [astra] max_session_min
                 ("stop_when_refused", False)]:   # stop after a generation that kept nothing
        rc.setdefault(k, v)
    pr = cfg.setdefault("probe", {})                  # scripted measurements on held-out prompts (step `probe`)
    for k, v in [("file", ""), ("builder", ""), ("samples", 1), ("thinking", False), ("profiles", {})]:
        pr.setdefault(k, v)
    for k, v in [("practice", ""), ("practice_builder", ""), ("practice_categories", []), ("chat_template_kwargs", {}), ("vllm_args", {}),
                 ("forbidden_tensors", []), ("forbid_tensor_scaling", False), ("disabled_tools", []), ("guardrails", []),
                 ("extra_tools", []),
                 ("min_gpu_gb", 0)]:                 # min_gpu_gb: `check` refuses a smaller GPU
        h.setdefault(k, v)
    # Tools that are off unless the configuration lists them in [harness] extra_tools
    unknown = set(h["extra_tools"]) - OPTIONAL_TOOLS
    if unknown:
        raise SystemExit(f"[harness] extra_tools: unknown tool(s) {sorted(unknown)} (known: {sorted(OPTIONAL_TOOLS)})")
    unknown = set(h["guardrails"]) - GUARDRAILS
    if unknown:
        raise SystemExit(f"[harness] guardrails: unknown name(s) {sorted(unknown)} (known: {sorted(GUARDRAILS)})")
    h["disabled_tools"] = list(h["disabled_tools"]) + sorted(OPTIONAL_TOOLS - set(h["extra_tools"]) - set(h["disabled_tools"]))
    h["limits"] = {**HARNESS_LIMITS, **h.get("limits", {})}
    for k, v in [("tasks_test", ""), ("language_test", ""), ("mc_tasks", []), ("gen_tasks", []), ("math_sets", [])]:
        e.setdefault(k, v)
    # Read by the model scripts (generation, traces) started by the pipeline
    os.environ["WSP_CHAT_KWARGS"] = json.dumps(h["chat_template_kwargs"])
    os.environ["WSP_VLLM_ARGS"] = json.dumps(h["vllm_args"])
    return cfg


# [astra.local]: the agent's LLM served on this machine by `vllm serve`, next to the runs of the edited model.
LOCAL_AGENT_DEFAULTS = {
    "weights": "original",               # "original": the target model's unedited weights (self-editing); or a folder
    "port": 8000,
    "gpu_memory_utilization": 0.35,      # the server's share of the GPU; the runs get job_vllm_args' share
    "max_model_len": 131072,
    "serve_args": [],                    # other `vllm serve` options (parsers of the model's reasoning and tool calls…)
    "job_vllm_args": {},                 # vLLM options of the agent's runs during the session, over [harness] vllm_args
    # The worker puts the server to sleep during each run (vLLM's sleep mode: its weights go to CPU memory and its cache
    # is freed, about 26 GB for Qwen3.5-9B) and wakes it before answering: the agent waits for the run anyway, and
    # the runs get the whole GPU. Without it, the analysis tools could not read an answer of 16,384 tokens (2026-12-19)
    "sleep_during_runs": True,
    "context_window": 120000,            # what the runner is told (Codex: model_context_window)
    "auto_compact_token_limit": 90000,   # the conversation is summarised (Codex) or restarted from the notes (loop) above this
    "start_timeout_s": 1200,
    # runner = "loop" only
    "sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0},
    "max_reply_tokens": 12000,
    "max_output_chars": 10000,
    "max_turns": 0,                      # 0: no limit of its own (the session's time limit and the budget still hold)
}

DEFAULT_AUDIT_CRITERIA = [
    "Language consistency (answers in French, does not switch language mid-answer)",
    "Loops and unfinished answers",
    "Following format instructions",
    "Answer length (suited to the request)",
    "Register and anglicisms",
    "Grammar and spelling",
]


def audit_criteria_text(cfg: dict) -> str:
    return "\n".join(f"{i}. {c}" for i, c in enumerate(cfg["astra"]["audit_criteria"], 1))


def gen_script(cfg: dict) -> str:
    """Generation script of the harness for this model: vLLM, or transformers (e.g. BitNet)."""
    return "_gen_hf.py" if cfg["models"]["backend"] == "transformers" else "_gen.py"


class Paths:
    def __init__(self, cfg: dict):
        self.root = Path(cfg["paths"]["root"]).expanduser()
        self.work = self.root / "wsp"                    # Astra's workspace (the only folder it can write to)
        self.harness = self.root / "wsp_harness"         # tools, state, budget, weights
        self.evals = self.root / "eval_results"
        self.export = self.root / "export" / cfg["models"]["export_name"]
        self.pipeline = self.root / "pipeline"           # pipeline state and logs
        self.logs = self.pipeline / "logs"
        self.state = self.pipeline / "state.json"
        self.lock = self.pipeline / "lock.json"
        self.report = self.root / "report"
        self.models = self.harness / "models"
        self.original = self.models / "original"
        # reference model for the diffs: models/base (models/qwen_base in the first Chocolatine runs)
        self.base = self.models / ("qwen_base" if (self.models / "qwen_base").is_dir() else "base")
        self.current = self.models / "current"
        self.wsp = self.harness / "wsp.py"
        self.harness_state = self.harness / "state.json"


def src_path(rel: str) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else SRC / p


# Default limits of `wsp logprobs`, `wsp score` and `wsp branches`, overridden by [harness] limits in the configuration
HARNESS_LIMITS = {"logprobs_items": 256, "logprobs_continuations": 16, "logprobs_max_length": 2048, "score_samples": 4,
                  "branches_texts": 64, "branches_points": 64, "branches_max_length": 8192,
                  "detector_texts": 256, "detector_layers": 4, "detector_max_length": 8192,
                  "footprint_texts": 256, "footprint_max_length": 16384, "patch_cases": 32, "patch_max_length": 8192,
                  # the starting diagnosis (guardrail "start"): items and samples answered by the original, its seed,
                  # and the answers of each outcome shown in the digest
                  "start_items": 256, "start_samples": 1, "start_seed": 20261219, "start_excerpts": 3}
# Optional information in the agent's results, off unless listed in [harness] guardrails. ledger, choice, conditions:
# docs/design/decision-guardrails.md (G3 to G5). rates, tests: docs/design/speed-and-exploration.md (P1, P3).
# lengths: the paired difference in answer length and in answers cut at the token limit, in `wsp score --paired`.
# start: before the session and outside the budget, the original model's graded answers on a sample of the practice
# set, with a digest (start/ in the agent's workspace; made by the step smoke).
# hints: reminders on how a run was used, from its size alone (a run that held very few texts; one candidate where
# several fit). notes: a comparison of a candidate edit is refused until reports/notes.md has changed since the
# previous comparison or applied edit.
GUARDRAILS = {"ledger", "choice", "conditions", "rates", "tests", "lengths", "start", "hints", "notes"}
# Tools that are off unless listed in [harness] extra_tools. detector, footprint: docs/design/selectivity-tools.md.
# patch: docs/design/speed-and-exploration.md (P2).
OPTIONAL_TOOLS = {"detector", "footprint", "patch", "pick"}   # pick: rows of a saved result chosen by their outcome (free)


def render(template: str, **values) -> str:
    """Fill the {{KEYS}} of a file from prompts/ or harness/."""
    text = src_path(template).read_text(encoding="utf-8")
    for k, v in values.items():
        text = text.replace("{{" + k + "}}", str(v))
    return text


# ---------- logging ----------
CONSOLE_FMT = logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S")
FILE_FMT = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%Y-%m-%d %H:%M:%S")


def setup_logging(paths: Paths) -> None:
    paths.logs.mkdir(parents=True, exist_ok=True)
    log.handlers.clear()
    log.setLevel(logging.DEBUG)
    log.propagate = False
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.INFO)
    console.setFormatter(CONSOLE_FMT)
    log.addHandler(console)
    main = logging.FileHandler(paths.logs / "pipeline.log", encoding="utf-8")
    main.setLevel(logging.INFO)
    main.setFormatter(FILE_FMT)
    log.addHandler(main)


def add_step_log(path: Path) -> logging.Handler:
    """Detailed log of a step: everything, including the full output of subprocesses."""
    h = logging.FileHandler(path, encoding="utf-8")
    h.setLevel(logging.DEBUG)
    h.setFormatter(FILE_FMT)
    log.addHandler(h)
    return h


# ---------- subprocesses ----------
def run(cmd, *, cwd=None, env=None, echo: bool = False, check: bool = True) -> int:
    """Run a command. Its output goes to the step log (and to the screen with echo).
    On failure, the last 40 lines are included in the error message."""
    shown = " ".join(map(str, cmd))
    log.debug("$ %s", shown)
    last = deque(maxlen=40)
    with subprocess.Popen([str(c) for c in cmd], cwd=cwd, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, errors="replace") as p:
        for line in p.stdout:
            line = line.rstrip()
            last.append(line)
            (log.info if echo else log.debug)("  " + line)
        rc = p.wait()
    if check and rc != 0:
        raise StepError(f"Command failed (code {rc}): {shown[:200]}\n--- end of output ---\n" + "\n".join(last))
    return rc


def wsp(paths: Paths, *args, check: bool = True, echo: bool = True) -> int:
    """Run the harness tool wsp (outside the sandbox)."""
    return run([sys.executable, paths.wsp, *args], check=check, echo=echo)


# ---------- harness state ----------
def require_harness(paths: Paths) -> None:
    """Steps that use the harness refuse to start, before touching anything, when it is not installed."""
    missing = [f for f in (paths.wsp, paths.harness / "config.json", paths.original / "config.json") if not f.exists()]
    if missing:
        raise StepError("The harness is not installed (missing: " + ", ".join(map(str, missing)) + "). "
                        "Run `python pipeline.py download setup` first.")


def harness_state(paths: Paths) -> dict:
    with open(paths.harness_state, encoding="utf-8") as f:
        return json.load(f)


def fresh_harness_state() -> dict:
    return {"phase": "closed", "runs_used": {"audit": 0, "edit": 0}, "edits": [], "log": []}


def file_sha(path: Path, n: int = 16) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def fmt_duration(seconds: float | None) -> str:
    if seconds is None:
        return ""
    s = int(seconds)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


# ---------- backups ----------
BACKUP_MEMBERS = ["wsp", "wsp_harness", "eval_results", "pipeline", "report"]
BACKUP_EXCLUDES = ["wsp/cache", "wsp/queue", "wsp_harness/models", "wsp_harness/cache", "wsp_harness/tmp",
                   "wsp_harness/archive/*/wsp/models", "wsp_harness/archive/*/wsp/cache", "pipeline/lock.json"]


BACKUP_MAX_FILE = 200 * 2**20      # larger files (raw traces of Astra, e.g. attention patterns) are not backed up


def large_files(paths: Paths, members: list[str]) -> list[str]:
    """Files above BACKUP_MAX_FILE under the backup members, relative to the root (git internals excluded)."""
    out = []
    for m in members:
        for f in (paths.root / m).rglob("*"):
            try:
                if "/.git/" not in str(f) and f.is_file() and not f.is_symlink() and f.stat().st_size > BACKUP_MAX_FILE:
                    out.append(str(f.relative_to(paths.root)))
            except OSError:
                pass
    return out


def backup(cfg: dict, paths: Paths, tag: str) -> None:
    """Archive Astra's workspace, the harness state, the evaluations, the pipeline state and logs
    (without the full weights, and without files above BACKUP_MAX_FILE: raw traces can weigh several GB and
    can be recomputed), then copy the archive to the backup folder and/or Hugging Face."""
    members = [m for m in BACKUP_MEMBERS if (paths.root / m).exists()]
    big = large_files(paths, members)
    if big:
        log.info("Backup: %d file(s) over %d MB left out: %s", len(big), BACKUP_MAX_FILE >> 20,
                 ", ".join(big[:5]) + (" …" if len(big) > 5 else ""))
    if (paths.work / ".git").exists():
        work_rel = str(paths.work.relative_to(paths.root)) + "/"
        excl = paths.work / ".git" / "info" / "exclude"     # also kept out of the workspace history
        excl.parent.mkdir(parents=True, exist_ok=True)
        known = set(excl.read_text().splitlines()) if excl.exists() else set()
        new = ["/" + b[len(work_rel):] for b in big if b.startswith(work_rel) and "/" + b[len(work_rel):] not in known]
        if new:
            with open(excl, "a") as f:
                f.write("\n".join(new) + "\n")
        subprocess.run(f'git -C "{paths.work}" add -A && git -C "{paths.work}" commit -qm "backup {tag}"',
                       shell=True, capture_output=True)
    if not members:
        return
    git_dir = paths.work / ".git"       # a history that already holds such files (committed by an earlier backup)
    if git_dir.exists():
        size = sum(f.stat().st_size for f in git_dir.rglob("*") if f.is_file())
        if size > 5 * BACKUP_MAX_FILE:
            big.append(str(git_dir.relative_to(paths.root)))
            log.info("Backup: the workspace git history (%d MB) is left out.", size >> 20)
    tgz = paths.root / "wsp_backup.tgz"
    cmd = (["tar", "czf", str(tgz)] + [f"--exclude={e}" for e in BACKUP_EXCLUDES + big]
           + ["-C", str(paths.root)] + members)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        log.warning("Backup: could not create the archive: %s", r.stderr[-500:])
        return
    done = []
    dest = cfg["paths"].get("backup_dir")
    if dest and Path(dest).parent.exists():
        Path(dest).mkdir(parents=True, exist_ok=True)
        shutil.copy(tgz, Path(dest) / "wsp_backup.tgz")
        done.append(dest)
    repo = cfg["paths"].get("backup_hf_repo")
    if repo:
        try:
            from huggingface_hub import HfApi
            api = HfApi()
            api.create_repo(repo, private=True, exist_ok=True)
            api.upload_file(path_or_fileobj=str(tgz), path_in_repo="wsp_backup.tgz", repo_id=repo)
            done.append(f"hf:{repo}")
        except Exception as e:
            log.warning("Hugging Face backup failed: %s", e)
    size = tgz.stat().st_size / 1e6
    if done:
        log.info("Backup \"%s\" (%.0f MB) -> %s", tag, size, ", ".join(done))
    else:
        log.info("Backup \"%s\" (%.0f MB) kept locally only: %s (no destination available)", tag, size, tgz)
