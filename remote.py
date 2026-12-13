#!/usr/bin/env python3
"""Remote control of the pipeline through the private reports repo. Runs on the Colab server.

Started in the background by section 7 of the Colab launcher. Every minute it:
- updates the code (git pull) when no command is running, and restarts itself if remote.py or pipeline.py changed;
- runs the commands queued in the reports repo (control/queue/*.json), one at a time, with pipeline.py;
- sends back the reports of the model concerned, the pipeline status and its own log.

A command file: {"config": "configs/qwen35_math_p50_astra6_p123.toml", "args": ["check", "--live", "download", "setup"]}
Only pipeline.py steps and a few commands and options are accepted: no shell, no `--yes`.

The deploy keys are read from stdin at start, kept in memory, written to disk only while git runs,
and never put in the environment of the processes it starts (so never in Astra's).

Two processes: a small supervisor (what section 7 starts) runs the controller itself (`--worker`) and starts it again
whenever it stops, so that no failure of the controller (a refused pull, an error at start) leaves the server deaf
until someone reruns the notebook. A code update makes the controller exit with RESTART_CODE: the supervisor then
starts the new code at once. The supervisor's own code is the one read when section 7 ran.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from collections import deque
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
import pipeline  # noqa: E402  (list of the steps)

ALLOWED = set(pipeline.BY_NAME) | {"all", "status", "backup", "restore"} | {"--live", "--redo"}
RESTART_CODE = 3                                    # the controller asks for a restart with the new code
SECRET_ENV = ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN", "GITHUB_TOKEN", "GH_TOKEN", "WSP_CONFIG"]


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


class Remote:
    def __init__(self, a, keys):
        self.runs = Path(a.runs_dir)
        self.repo, self.branch, self.poll = a.runs_repo, a.branch, a.poll
        self.code_key, self.runs_key = keys.get("code", ""), keys["runs"]
        self.control = self.runs / "control"
        self.supervised, self.previous_exit = a.worker, a.previous_exit

    # ---------- git with a key that exists on disk only while the command runs ----------
    def git(self, secret: str, args: list[str], cwd: Path | None = None) -> str:
        env = {k: v for k, v in os.environ.items() if k not in SECRET_ENV}
        pre, key_file, hide = ["git", "-c", "user.name=wsp remote", "-c", "user.email=wsp@colab.local"], None, ""
        if secret.startswith(("github_pat_", "ghp_")):
            hide = base64.b64encode(f"x-access-token:{secret}".encode()).decode()
            pre += ["-c", f"http.extraHeader=Authorization: Basic {hide}"]
        elif secret:
            fd, key_file = tempfile.mkstemp()
            os.write(fd, base64.b64decode(secret))
            os.close(fd)
            os.chmod(key_file, 0o600)
            env["GIT_SSH_COMMAND"] = f"ssh -i {key_file} -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new"
        try:
            r = subprocess.run(pre + args, capture_output=True, text=True, env=env, cwd=cwd or "/")
        finally:
            if key_file:
                os.remove(key_file)
        if r.returncode != 0:
            raise RuntimeError(f"git {' '.join(args[:3])} failed: " + (r.stderr or r.stdout).replace(hide or "\0", "***")[-800:])
        return r.stdout

    def log(self, msg: str) -> None:
        line = f"{now()} {msg}"
        print(line, flush=True)
        self.control.mkdir(parents=True, exist_ok=True)
        with open(self.control / "controller.log", "a") as f:
            f.write(line + "\n")

    # ---------- reports repo ----------
    def sync_in(self) -> None:
        if (self.runs / ".git").exists():
            # --autostash: the clone may hold lines of controller.log not committed yet (e.g. written just before a
            # restart); without it the pull is refused and the controller stops
            self.git(self.runs_key, ["-C", str(self.runs), "pull", "-q", "--rebase", "--autostash", "origin", self.branch])
        else:
            self.git(self.runs_key, ["clone", "-q", "--branch", self.branch, self.repo, str(self.runs)])

    def sync_out(self, message: str) -> None:
        subprocess.run(["git", "-C", str(self.runs), "add", "-A"], check=True)
        if subprocess.run(["git", "-C", str(self.runs), "diff", "--cached", "--quiet"]).returncode == 0:
            return
        self.git(self.runs_key, ["-C", str(self.runs), "commit", "-q", "-m", message])
        for attempt in range(3):                       # the Mac may have pushed a command meanwhile
            try:
                self.git(self.runs_key, ["-C", str(self.runs), "pull", "-q", "--rebase", "--autostash", "origin", self.branch])
                self.git(self.runs_key, ["-C", str(self.runs), "push", "-q", "origin", f"HEAD:{self.branch}"])
                return
            except RuntimeError as e:
                if attempt == 2:
                    raise
                self.log(f"push retried: {e}")
                time.sleep(5)

    def pipeline(self, config: str, args: list[str]) -> subprocess.Popen:
        env = {k: v for k, v in os.environ.items() if k not in SECRET_ENV}
        return subprocess.Popen([sys.executable, str(SRC / "pipeline.py"), "--config", config, *args], cwd=SRC, env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")

    def report(self, config: str) -> None:
        """Reports of the model of this configuration, and the pipeline status, into the reports repo."""
        subprocess.run([sys.executable, str(SRC / "pipeline.py"), "--config", config, "collect", "--to", str(self.runs)],
                       cwd=SRC, capture_output=True, env={k: v for k, v in os.environ.items() if k not in SECRET_ENV})
        r = subprocess.run([sys.executable, str(SRC / "pipeline.py"), "--config", config, "status"], cwd=SRC,
                           capture_output=True, text=True)
        name = Path(config).stem
        (self.control / f"status_{name}.txt").write_text(f"{now()}\n\n{r.stdout}{r.stderr[-2000:]}")

    def heartbeat(self, state: str, command: str = "") -> None:
        code = subprocess.run(["git", "-C", str(SRC), "log", "-1", "--format=%h %s"], capture_output=True, text=True).stdout.strip()
        (self.control / "heartbeat.json").write_text(json.dumps(
            {"time": now(), "state": state, "command": command, "code_version": code}, indent=1))

    # ---------- commands ----------
    def validate(self, spec: dict) -> str | None:
        cfg, args = spec.get("config", "config.toml"), spec.get("args")
        p = (SRC / cfg).resolve()
        if not str(p).startswith(str(SRC) + os.sep) or p.suffix != ".toml" or not p.exists():
            return f"unknown configuration: {cfg}"
        if not isinstance(args, list) or not args or any(not isinstance(x, str) or x not in ALLOWED for x in args):
            return f"arguments not allowed: {args} (allowed: {sorted(ALLOWED)})"
        return None

    def run_command(self, qfile: Path) -> None:
        cid = qfile.stem
        try:
            spec = json.loads(qfile.read_text())
        except ValueError:
            spec = {}
        error = self.validate(spec) if spec else "invalid JSON"
        result = {"id": cid, **spec, "started": now()}
        if error:
            result.update(finished=now(), returncode=None, error=error)
            self.log(f"{cid}: refused: {error}")
        else:
            cfg = spec.get("config", "config.toml")
            self.log(f"{cid}: python pipeline.py --config {cfg} {' '.join(spec['args'])}")
            self.heartbeat("running", cid)
            self.sync_out(f"Start {cid}")
            proc = self.pipeline(cfg, spec["args"])
            tail = deque(maxlen=300)
            reader = threading.Thread(target=lambda: [tail.append(l.rstrip()) for l in proc.stdout], daemon=True)
            reader.start()
            last = time.time()
            while proc.poll() is None:
                time.sleep(15)
                if time.time() - last > 600:         # progress every 10 minutes during long steps
                    last = time.time()
                    try:
                        self.report(cfg)
                        self.heartbeat("running", cid)
                        (self.control / "running_output.txt").write_text("\n".join(tail))
                        self.sync_out(f"Progress {cid}")
                    except Exception as e:
                        self.log(f"progress report failed: {e}")
            reader.join(timeout=10)
            result.update(finished=now(), returncode=proc.returncode, output_tail="\n".join(tail))
            self.log(f"{cid}: finished with code {proc.returncode}")
            self.report(cfg)
        done = self.control / "done"
        done.mkdir(parents=True, exist_ok=True)
        (done / f"{cid}.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
        qfile.unlink()
        (self.control / "running_output.txt").unlink(missing_ok=True)
        self.heartbeat("idle")
        self.sync_out(f"Done {cid} (code {result.get('returncode')})")

    # ---------- main loop ----------
    def update_code(self) -> None:
        if not self.code_key:
            return
        # pipeline.py holds the list of steps this process accepts: a new step needs a restart too
        sha = lambda: [hashlib.sha256((SRC / f).read_bytes()).hexdigest() for f in ("remote.py", "pipeline.py")]
        before = sha()
        self.git(self.code_key, ["-C", str(SRC), "pull", "-q", "--ff-only"])
        if sha() != before:
            self.log("remote.py or pipeline.py changed: restarting")
            if self.supervised:
                sys.exit(RESTART_CODE)                 # the supervisor starts the new code
            r, w = os.pipe()                           # hand the keys over to the new process through stdin
            os.write(w, (json.dumps({"code": self.code_key, "runs": self.runs_key}) + "\n").encode())
            os.close(w)
            os.dup2(r, 0)
            os.execv(sys.executable, [sys.executable, *sys.argv])

    def loop(self) -> None:
        try:
            self.sync_in()
        except RuntimeError as e:                      # reported, and tried again in the loop below
            print(f"{now()} first sync failed: {e}", flush=True)
        prev = self.previous_exit
        self.log("controller started" + ("" if prev is None else
                 " (new code)" if prev == RESTART_CODE else f" again by the supervisor (previous exit: {prev})"))
        try:
            self.heartbeat("idle")
            self.sync_out("Controller started")
        except Exception:                              # tried again in the loop below
            self.log("error: " + traceback.format_exc()[-1500:])
        last_beat = time.time()
        while True:
            try:
                self.update_code()
                self.sync_in()
                queue = sorted((self.control / "queue").glob("*.json"))
                if queue:
                    self.run_command(queue[0])
                    continue
                if time.time() - last_beat > 1800:
                    last_beat = time.time()
                    self.heartbeat("idle")
                    self.sync_out("Heartbeat")
            except Exception:
                self.log("error: " + traceback.format_exc()[-1500:])
            time.sleep(self.poll)


def supervise(keys_line: str) -> None:
    """Run the controller (--worker) and start it again whenever it stops. A restart asked for by the controller
    (new code) is immediate; after a failure the wait grows from 30 s to 10 min, and is reset by a run of 30 min."""
    worker_args = [a for a in sys.argv[1:] if a != "--worker"]
    wait, previous = 30, None
    while True:
        started = time.time()
        extra = [] if previous is None else ["--previous-exit", str(previous)]
        proc = subprocess.Popen([sys.executable, str(SRC / "remote.py"), "--worker", *extra, *worker_args],
                                stdin=subprocess.PIPE, text=True)
        proc.stdin.write(keys_line)
        proc.stdin.close()
        previous = proc.wait()
        if previous == RESTART_CODE:
            print(f"{now()} supervisor: restarting the controller with the new code", flush=True)
            continue
        if time.time() - started > 1800:
            wait = 30
        print(f"{now()} supervisor: controller stopped (exit {previous}); starting it again in {wait} s", flush=True)
        time.sleep(wait)
        wait = min(wait * 2, 600)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-repo", default="git@github.com:jpacifico/wsp-harness-runs.git")
    ap.add_argument("--runs-dir", default="/content/wsp_runs_remote")
    ap.add_argument("--branch", default="main")
    ap.add_argument("--poll", type=int, default=60)
    ap.add_argument("--log", default="/content/remote.log")
    ap.add_argument("--worker", action="store_true", help="run the controller itself (started by the supervisor)")
    ap.add_argument("--previous-exit", type=int, default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    line = sys.stdin.readline()
    if not a.worker:
        supervise(line)
        return
    Remote(a, json.loads(line)).loop()


if __name__ == "__main__":
    main()
