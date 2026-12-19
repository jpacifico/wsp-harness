#!/usr/bin/env python3
"""A minimal agent runner for a locally served model ([astra] runner = "loop"): one shell command per reply.

The Codex CLI asks its model to follow a tool-calling protocol written for frontier LLMs. A small local model may not
manage it. This runner asks for less: the model replies with one fenced bash block, the command runs in the same
sandbox as a Codex session (`codex sandbox`: writes limited to the workspace, no network), and its output is sent
back. Everything else is the same as with Codex: the workspace, AGENTS.md, the task prompt, the `wsp` tools, the
budget kept by the GPU worker. It prints the events `codex exec --json` prints (thread.started, command_execution and
agent_message items, usage), so the pipeline follows, resumes and reviews a session in the same way.

Started by the pipeline (steps_agent.loop_cmd), never by hand in an experiment:
  python agent_loop.py SPEC_JSON [--resume THREAD] PROMPT
SPEC_JSON: base_url, model, work, state, sandbox_cmd (list; empty: no sandbox), sampling, max_reply_tokens,
max_output_chars, context_limit (tokens: beyond it the conversation restarts from the task, the notes and the last
exchange), max_turns (0: none), command_timeout_s, thinking.
"""
import json, os, re, subprocess, sys, time, urllib.error, urllib.request
from pathlib import Path

FENCE = "`" * 3
SYSTEM = """You work in a Linux shell, in the folder {work}. You act by running shell commands, one per reply.

To run a command, end your reply with exactly one fenced block:
{fence}bash
COMMAND
{fence}
The block may span several lines, for example to write a file with a here-document or to run a Python script. You then receive the command's output and exit code, and you reply again. A command may last a long time: you receive its output when it ends. Output longer than {max_output} characters is shortened in the middle: send long results to a file and read the parts you need.

A reply, your reasoning included, is limited to {max_reply} tokens: a longer one is cut and its command is lost. To put text that is already in a file into another file, use a command that selects or copies it; do not write it out again yourself.

When your work is finished, reply with your final message, no fenced block, and the word DONE alone on the last line."""
FIRST = "The file AGENTS.md of your folder. Follow it.\n\n{agents}\n\n---\n\n{prompt}"
NO_BLOCK = ("Your reply has no fenced bash block, so nothing was run. To run a command, end your reply with one fenced bash "
            "block. If your work is finished, reply with your final message and the word DONE alone on the last line.")
CUT = ("Your reply reached the length limit before a command or the end of your message. Reply again, more briefly: "
       "one fenced bash block, or your final message with DONE on the last line.")
RESTART = ("The conversation was cut here to save space: your earlier replies and the outputs you received are no longer "
           "shown. The files you wrote are still in your folder.{notes}{status}\n\nYour last reply and what it returned "
           "follow. Go on with the task.")
BLOCK = re.compile(FENCE + r"(?:bash|sh|shell|console)?[ \t]*\n(.*?)" + FENCE, re.S)


def emit(**ev):
    print(json.dumps(ev, ensure_ascii=False), flush=True)


def shorten(text: str, n: int) -> str:
    if len(text) <= n:
        return text
    return text[:n // 2] + f"\n[… {len(text) - n} characters left out …]\n" + text[-(n - n // 2):]


def visible(text: str) -> str:
    """The reply without its reasoning, when the server did not separate it."""
    return text.rsplit("</think>", 1)[-1].strip() if "</think>" in text else text.strip()


class Session:
    def __init__(self, spec: dict):
        self.s = spec
        self.work = Path(spec["work"])
        self.state = Path(spec["state"])
        self.usage = {"input_tokens": 0, "output_tokens": 0, "requests": 0}
        self.n_cmd = 0

    # ----- the model
    def ask(self, messages: list) -> tuple[str, str, int]:
        """One reply: (text without reasoning, finish reason, tokens of the conversation so far)."""
        body = {"model": self.s["model"], "messages": messages, "max_tokens": int(self.s["max_reply_tokens"]),
                "chat_template_kwargs": {"enable_thinking": bool(self.s.get("thinking", True))}, **self.s.get("sampling", {})}
        req = urllib.request.Request(self.s["base_url"].rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json",
                                      "Authorization": "Bearer " + os.environ.get("WSP_LOCAL_API_KEY", "local")})
        for attempt in range(6):
            try:
                with urllib.request.urlopen(req, timeout=3600) as r:
                    d = json.loads(r.read())
                break
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", "replace")[:600]
                if e.code == 400:                     # e.g. the conversation no longer fits in the model's context
                    raise OverflowError(detail)
                err = f"HTTP {e.code}: {detail}"
            except OSError as e:
                err = f"{type(e).__name__}: {e}"
            print(f"agent_loop: request failed ({err}); attempt {attempt + 1} of 6", flush=True)
            time.sleep(10 * (attempt + 1))
        else:
            raise SystemExit("agent_loop: the model's server does not answer.")
        u = d.get("usage") or {}
        self.usage["input_tokens"] += u.get("prompt_tokens", 0)
        self.usage["output_tokens"] += u.get("completion_tokens", 0)
        self.usage["requests"] += 1
        c = d["choices"][0]
        return visible(c["message"].get("content") or ""), c.get("finish_reason") or "", u.get("total_tokens", 0)

    # ----- commands
    def run(self, command: str, record: bool = True) -> tuple[int | None, str]:
        self.n_cmd += record
        cid = f"cmd_{self.n_cmd}"
        if record:
            emit(type="item.started", item={"id": cid, "type": "command_execution", "command": command})
        base = self.s.get("sandbox_cmd") or []
        argv = [*base, "--", "bash", "-lc", command] if base else ["bash", "-lc", command]
        # In this process's own group: when the pipeline stops the session, it stops the running command too
        proc = subprocess.Popen(argv, cwd=self.work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                errors="replace", stdin=subprocess.DEVNULL)
        try:
            out, _ = proc.communicate(timeout=float(self.s["command_timeout_s"]))
            code = proc.returncode
        except subprocess.TimeoutExpired:
            proc.kill()
            out, _ = proc.communicate()
            code, out = None, out + f"\n[stopped: the command ran longer than {self.s['command_timeout_s']} s]"
        if record:
            emit(type="item.completed", item={"id": cid, "type": "command_execution", "command": command,
                                              "exit_code": code, "aggregated_output": out[-20000:]})
        return code, out

    # ----- the conversation
    def first_messages(self, prompt: str) -> list:
        agents = self.work / "AGENTS.md"
        if not self.s.get("agents_md", True):          # the live test of `check`: its instruction only
            return [{"role": "system", "content": SYSTEM.format(work=self.work, fence=FENCE, max_output=self.s["max_output_chars"],
                                                                max_reply=self.s["max_reply_tokens"])},
                    {"role": "user", "content": prompt}]
        text = agents.read_text(encoding="utf-8") if agents.exists() else "(no AGENTS.md)"
        return [{"role": "system", "content": SYSTEM.format(work=self.work, fence=FENCE, max_output=self.s["max_output_chars"],
                                                            max_reply=self.s["max_reply_tokens"])},
                {"role": "user", "content": FIRST.format(agents=text, prompt=prompt)}]

    def restart(self, messages: list, head: int) -> list:
        """The opening messages, a note on what was cut with the agent's notes and the harness status, then the last
        exchange. `head`: how many opening messages are kept (system, task, and the message of each resume)."""
        notes_f = self.work / "reports" / "notes.md"
        notes = ("\n\nYour notes (reports/notes.md), their last part:\n" + notes_f.read_text(encoding="utf-8", errors="replace")[-20000:]
                 if notes_f.exists() else "")
        code, out = self.run("wsp status", record=False)
        status = "\n\nState of the harness (`wsp status`):\n" + shorten(out, 4000) if code == 0 else ""
        tail = messages[-2:] if len(messages) >= head + 2 else []
        print(f"agent_loop: conversation restarted ({len(messages)} messages kept as {head + 1 + len(tail)})", flush=True)
        return messages[:head] + [{"role": "user", "content": RESTART.format(notes=notes, status=status)}] + tail

    def save(self, thread: str, messages: list, head: int) -> None:
        self.state.mkdir(parents=True, exist_ok=True)
        tmp = self.state / f"{thread}.tmp"
        tmp.write_text(json.dumps({"messages": messages, "head": head, "usage": self.usage}, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.state / f"{thread}.json")

    def loop(self, thread: str, messages: list, head: int) -> None:
        turns, nudges, restarted = 0, 0, False
        max_turns = int(self.s.get("max_turns") or 0)
        while True:
            if max_turns and turns >= max_turns:
                emit(type="item.completed", item={"id": f"msg_{turns}", "type": "agent_message",
                                                  "text": f"(stopped by the runner: {max_turns} replies in this session)"})
                break
            try:
                text, finish, total = self.ask(messages)
            except OverflowError as e:
                if restarted:
                    raise SystemExit(f"agent_loop: the server refuses the request even after a restart: {e}")
                messages, restarted = self.restart(messages, head), True
                continue
            turns += 1
            restarted = False
            blocks = list(BLOCK.finditer(text))
            # A reply cut at the length limit with no command: only its start is kept in the conversation
            kept = text if blocks or finish != "length" or len(text) <= 3000 else text[:1500] + "\n[… the rest of this reply, cut at the length limit, is left out …]"
            messages.append({"role": "assistant", "content": kept})
            if blocks:
                nudges = 0
                said = text[:blocks[-1].start()].strip()
                if said:
                    emit(type="item.completed", item={"id": f"msg_{turns}", "type": "agent_message", "text": said[:4000]})
                code, out = self.run(blocks[-1].group(1).strip())
                note = f"\n[your reply had {len(blocks)} fenced blocks: only the last one was run]" if len(blocks) > 1 else ""
                messages.append({"role": "user", "content": f"Exit code: {code}\nOutput:\n"
                                 + shorten(out, int(self.s["max_output_chars"])) + note})
            else:
                emit(type="item.completed", item={"id": f"msg_{turns}", "type": "agent_message", "text": text[:8000]})
                done = bool(re.search(r"(?m)^\W*DONE\W*$", text))
                if done or nudges >= 3:
                    self.save(thread, messages, head)
                    break
                nudges += 1
                messages.append({"role": "user", "content": CUT if finish == "length" else NO_BLOCK})
            if total and total >= int(self.s["context_limit"]):
                messages = self.restart(messages, head)
            self.save(thread, messages, head)
            emit(type="turn.completed", usage=dict(self.usage))
        emit(type="turn.completed", usage=dict(self.usage))


def main(argv: list[str]) -> int:
    if len(argv) not in (2, 4) or (len(argv) == 4 and argv[1] != "--resume"):
        sys.exit(__doc__)
    spec, prompt = json.loads(argv[0]), argv[-1]
    s = Session(spec)
    if len(argv) == 4:
        thread = argv[2]
        f = s.state / f"{thread}.json"
        if not re.fullmatch(r"loop_[0-9_]+", thread) or not f.exists():
            sys.exit(f"agent_loop: no saved conversation {thread}")
        d = json.loads(f.read_text(encoding="utf-8"))
        messages, head = d["messages"], d["head"]
        s.usage = d.get("usage") or s.usage           # the usage reported is that of the whole conversation
        messages.append({"role": "user", "content": prompt})
    else:
        thread = f"loop_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"
        messages = s.first_messages(prompt)
        head = len(messages)
    emit(type="thread.started", thread_id=thread)
    s.loop(thread, messages, head)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
