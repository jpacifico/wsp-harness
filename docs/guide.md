# Guide: running an experiment with WSP-Harness

This guide takes you through a first experiment step by step, then shows how to read its results, how to design your own, and what to do when something goes wrong. It assumes you have read the [overview](overview.md) (what weight-space programming and a pass are). For how the harness is built, see [architecture.md](architecture.md); for every pipeline step in detail, [phases.md](phases.md).

## 1. What you need

- **A GPU server with native BF16** (compute capability 8.0 or more): an NVIDIA A100 80 GB or H100, on which every session of the experiments ran. A T4 will not work. The 25- and 50-pass configurations require 80 GB (`min_gpu_gb = 75`), like the sessions they are compared with.
- **Linux with Python 3.11 or later**, or a Google Colab runtime with such a GPU.
- **For agent sessions, a machine where the Codex sandbox can work.** The sandbox isolates every command the agent runs with Linux user namespaces, the mechanism containers themselves are built on. An unprivileged Docker container, such as a RunPod pod, does not allow a process inside it to create them, even as root, so the sandbox fails there and `check` refuses to start a session. Use a virtual machine, a dedicated server or Colab, where `check --live` passed. Turning the sandbox off (`sandbox = "danger-full-access"`) would let the agent write anywhere, including the harness and its budget: the rules would then hold only through the instructions and the `review` step, which is not enough for results meant to be published. Steps without an agent (evaluations, `probe`, `eval-refs`) run in any container (section 2, "On RunPod").
- **An OpenAI account with access to the agent's LLM through the Codex CLI** (the configurations use GPT-6.2 Astra). The agent session is billed to that account; a 10-pass session used about 70,000 output tokens and 16 to 22 million input tokens, almost all served from the cache.
- **Optional:** a Hugging Face account and a write token, only to publish an edited model; a Google Drive (on Colab) for the backups.

Timings measured on one A100 80 GB with the math task: about 1 h 30 for a 10-pass agent session, and a few minutes to about an hour per evaluated model, depending on the evaluation sets (the original model, whose answers loop to the length limit, is the slowest).

## 2. Your first experiment

The reference experiment is the MIT CSAIL test case: Qwen3.5-0.8B with thinking enabled, which loops on competition math; the agent has 10 passes to fix it. Its configuration is [configs/qwen35_math_branches.toml](../configs/qwen35_math_branches.toml).

### On a Linux machine

```bash
git clone https://github.com/jpacifico/wsp-harness && cd wsp-harness
bash install.sh                         # once per machine: vLLM, lm_eval, math-verify, Codex CLI…
codex login --device-auth               # once per machine: shows a link and a code to enter in your browser

CFG=configs/qwen35_math_branches.toml
python pipeline.py --config $CFG check --live          # is the machine ready?
python pipeline.py --config $CFG all --detach          # every step, in the background
```

The configurations write under `/content/...` (the Colab layout). On another machine, either create `/content` or change `root` and `backup_dir` in `[paths]`.

### On Colab

Open [colab_launcher.ipynb](../colab_launcher.ipynb) on a runtime with an A100 and run, in order:

1. **Section 1** gets the code onto the server.
2. **Section 2** installs the dependencies and signs Codex in (once per server).
3. **Section 4** runs `all` in the background.

The notebook holds no state: everything is in files on the server, so you can close it and come back. If a cell stays at `[ ]` and nothing happens, the notebook is not connected to the Colab server (section 7).

### On Lambda

A Lambda instance is a virtual machine, so the Codex sandbox works there and agent sessions can run: the second and third sessions on Qwen3.5-2B, and the restart of the third, ran on one, with an H100 80 GB. [tools/lambda_setup.sh](../tools/lambda_setup.sh) sets the instance up like a Colab server: `/content` and a backup folder, Node 20, bubblewrap and the Codex CLI, user namespaces allowed for the sandbox (Ubuntu 24.04 restricts them by default), a Python 3.12 environment in `/content/venv`, the code and the dependencies. It asks for no key.

```bash
ssh ubuntu@<address of the instance>                       # with the SSH key registered at Lambda
curl -fsSLO https://raw.githubusercontent.com/jpacifico/wsp-harness/main/tools/lambda_setup.sh
bash lambda_setup.sh                                       # or: bash lambda_setup.sh BRANCH
source /content/venv/bin/activate && cd /content/chocolatine-wsp
codex login --device-auth                                  # only for an agent session

CFG=configs/qwen35_math_branches.toml
python pipeline.py --config $CFG check --live              # is the machine ready?
python pipeline.py --config $CFG all --detach              # in the background: it goes on if the SSH connection drops
python pipeline.py --config $CFG status
```

What differs from Colab:

- **No time limit, and you pay until you terminate the instance.** A step run with `--detach` keeps going when you disconnect; nothing stops the instance at the end.
- **No Google Drive.** The backups are written to `/content/drive/MyDrive/wsp_backups/` on the instance's own disk. That disk is erased when the instance is terminated: copy what you keep to another machine first (`scp -r ubuntu@<address>:/content/drive/MyDrive/wsp_backups .`), or set `[paths] backup_hf_repo`. A backup holds the agent's workspace, the harness state, the evaluations and the report, not the full weights.
- **Another GPU than the sessions of the article** (an A100 on Colab). The software is the same; a session is one trajectory in any case (section 4).

For a configuration with no agent session (both budgets at 0), `check` tests the GPU only, and Codex needs no login.

### On RunPod (no agent session)

A RunPod pod is a Docker container: the agent's sandbox cannot work there (section 1), so use it only for runs without an agent, such as evaluating saved or rebuilt models (`eval-refs`) or a scripted measurement (`probe`). [tools/runpod_setup.sh](../tools/runpod_setup.sh), run in the pod's terminal, sets the pod up like a Colab server: `/content` on the container disk (the persistent volume refuses `chmod`), the code, the dependencies, the original model's shared answers, the controller, and a copy of the backups to the volume every 10 minutes. Skip `check`, which tests Codex and its sandbox, for example:

```bash
python pipeline.py --config configs/qwen35_math_units.toml download setup eval-refs
```

Give the container disk at least 40 GB.

### What happens

`all` runs the steps in order and stops at the first failure:

| Step | What it does | Typical time |
|---|---|---|
| `check` | GPU, BF16 and a GPU compute test, Codex and its sandbox | 1 min |
| `download`, `setup` | Models, harness, practice data, the agent's rules | a few min |
| `smoke` | The model answers; every tool works | 2 min |
| `edit` | The agent's session | 1 h 30 for 10 passes |
| `review` | Re-reads what the agent ran and wrote | seconds |
| `export` | Rebuilds the edited model from the original plus the recorded edits | 1 min |
| `eval-math`, `eval-lm` | Held-out evaluation of the original and the edited model | up to about an hour per model |
| `results` | Writes the report | seconds |

## 3. Following a run

```bash
python pipeline.py --config $CFG status              # each step: done, running, failed; budget used
python pipeline.py --config $CFG log --follow        # live log of the running step
```

During the agent session you can also look at its workspace, `<root>/wsp/`: its notes (`reports/notes.md`) grow as it works, and `wsp_harness/state.json` shows the passes used. Do not change anything there while the session runs.

## 4. Reading the results

Everything ends up in `<root>/report/results.md`:

- **Edits:** what the agent kept, and how many weights changed.
- **Math (held-out):** one row per model and test set. The columns that matter most:
  - `accuracy %`, with `SE problems`, its standard error computed per problem (it accounts for the samples of one problem being correlated). A difference larger than about two standard errors is unlikely to come from the choice of problems alone.
  - `cut at max_tokens %`: answers that hit the length limit. For a model that loops, this is the flaw itself.
  - Below the table, the paired comparison: how many answers of the original the edit fixed, and how many it broke, on the same problems and samples.
- **Rows `*_no_thinking`:** the same models with thinking disabled, a mode the edit did not target. A drop there is a side effect.
- **LM Evaluation Harness:** general benchmarks, original against edited, with a "beyond noise?" column.
- **The agent's prediction and report:** what it expected before its first edit, and what it says it did.

To understand *how* the agent got there, read its notes and scripts in `wsp/` (`reports/notes.md`, `edits/`, `reports/edit_report.json`), and the alerts of `review` in `wsp_harness/reports/review.txt`. An alert is not a breach: check each one by hand (most are reads of harness files).

Keep in mind that two sessions with the same agent, tools and budget can differ by about 10 points: one session is an example, not a measure of a setting.

## 5. Designing your own experiment

Copy the closest configuration and change what you need. The fields you will touch most:

| To change | Field |
|---|---|
| Where the experiment lives on the server (one folder per experiment) | `[paths] root`, `backup_dir`, `runs_folder` |
| The model to edit | `[models] target`, `revision`, `base`, `notes` (architecture facts given to the agent) |
| The agent's LLM and reasoning effort | `[astra] model`, `reasoning` |
| An agent served on the same machine (for example the model editing itself) | `[astra.local]` and `[astra] runner`: see "A local model as the agent" below |
| The task | `[astra] edit_prompt` (a file in [prompts/](../prompts/)), `criterion` |
| The budget | `[harness] budget_edit`; `[astra] full_budget = true` to make the session last until every pass is used (the agent is resumed in the same conversation if it stops, at most `max_resumes` times); `max_session_min` for the session's time limit |
| The agent's rules and tool descriptions | `[astra] agents_template`: [harness/AGENTS.md](../harness/AGENTS.md) by default; [harness/AGENTS_neutral.md](../harness/AGENTS_neutral.md) has the same tools described without hints about any solution, with examples on unrelated problems |
| Multi-Start: several independent sessions instead of one | `[attempts] count`, `budget` (passes per session), `selection_problems`, `eval_sets`; run by the steps `attempts`, `select` and `eval-attempts` in place of `edit`, `review` and `export`; `deepen_passes` and the step `deepen` to let the selected session go on afterwards |
| Optional information in the agent's results | `[harness] guardrails`: any of `"ledger"` (which practice items a comparison uses for the first time; the comparisons made so far and the edit files never run, in `wsp status`), `"choice"` (statistics of a choice among several candidates), `"conditions"` (a flag when answers are limited to fewer tokens than in the evaluation). Empty by default: the tools and their descriptions are then unchanged |
| What the agent starts with, and how it handles saved answers | In `[harness] guardrails`: `"start"` (before the session and outside the budget, the step `smoke` has the original model answer a sample of the practice set, 256 items by default, `limits.start_items`; the graded answers and a digest of them, outcomes, lengths and the beginning and end of a few answers of each outcome, are put in `start/` in the workspace, and `wsp score start/items.jsonl` reuses them for free) and `"lengths"` (in `wsp score --paired`, the paired difference in tokens per answer and in answers cut at the token limit, with standard errors). In `[harness] extra_tools`: `"pick"` (`wsp pick`: the rows of a saved result with a given outcome, written as texts for the analysis tools; free). `[harness] practice_categories` limits the practice set to some categories. All off by default: a session that uses `"start"` gets information that earlier sessions paid for with passes, so it is not compared with them pass for pass |
| The tools | `[harness] disabled_tools`, for example `["fork"]`, or `["score", "logprobs", "with_edit", "branches", "fork"]` for the basic tools only |
| Parts of the model that cannot be edited | `[harness] forbidden_tensors`, `forbid_tensor_scaling` |
| The evaluation | `[eval] math_sets` (`math500`, `gsm8k`, `ifeval`) and their `*_samples`, `control_no_thinking`, `no_thinking_models`, `mc_tasks`, `reference_models`; `[eval.practice_sets.NAME]` (`categories`, `n`, `seed`) adds a set drawn from the practice file, for measurements with no agent session only: those problems are not held out from an agent |
| A measurement before any session, and after | `[probe] file`, `builder`, `samples`, `thinking`, and `[probe.profiles.NAME]` for other generation settings; run by the step `probe` (report in `report/probe.md`) |
| A check at another token limit | `[eval_long] sets`, `max_tokens`, `samples`, `original`, run by the step `eval-long` (results in `eval_results/math_<max_tokens>/`, apart from the main evaluation) |

Rules of thumb for a fair comparison:

- **Change one thing at a time.** To measure a tool, run the same agent, task, budget and evaluation with and without it (`disabled_tools`).
- **Give every experiment its own `root`,** and add the other experiments' folders to `forbidden_paths`, so that the agent cannot read earlier sessions.
- **Run more than one session per condition** when you can, given the spread between sessions.
- **Keep the evaluation sets away from the agent.** Its practice data must come from disjoint sources.

A target other than math needs held-out tests and graders of its own: see `probe`, `language_test`, `tasks_test` and `eval-tasks` in [phases.md](phases.md), and the graders in [harness/_checks.py](../harness/_checks.py). A neutral task prompt for such a target is [prompts/edit_task.md](../prompts/edit_task.md): it states the target and how it is checked, and nothing about how to reach it.

### A local model as the agent

The agent's LLM can be an open model served on the same GPU instead of a model reached through an OpenAI account. With `weights = "original"` it is the target model itself: the model that edits is the model being edited. [configs/qwen35_9b_self_edit_p20.toml](../configs/qwen35_9b_self_edit_p20.toml) is the example (not run yet when this was written).

- **`[astra.local]`** makes the pipeline start `vllm serve` on the agent's weights before a session and stop it afterwards: `weights`, `port`, `gpu_memory_utilization`, `max_model_len`, `serve_args` (the parsers of the model's reasoning and tool calls, from its model card). The server always holds the unedited weights; the agent's edits act only on the runs it asks for.
- **The GPU is shared** between that server and the runs of the edited model: `job_vllm_args = { gpu_memory_utilization = ... }` gives the runs their share during the session. The evaluations run afterwards, with the server stopped, on `[harness] vllm_args`.
- **`[astra] runner`** chooses what drives the model. `"codex"` (default) is the Codex CLI, pointed at the local server through a configuration folder the pipeline writes (`wsp_harness/codex_home/`); no OpenAI login is needed. `"loop"` is [agent_loop.py](../agent_loop.py), for a model that cannot follow Codex's protocol: the model replies with one fenced bash block, the command runs in the same sandbox (`codex sandbox`, so the Codex CLI must still be installed), and its output is sent back. Workspace, `AGENTS.md`, task prompt, tools, budget and the `review` step are the same with both.
- **`check --live`**, run after `download` and `setup`, starts the server and has the agent run one command in its sandbox, resume the conversation, and wait for a command that lasts 75 s. It uses no pass. If it fails with `"codex"`, try `"loop"`.

The agent's commands have no network access in the sandbox, so they cannot call the server themselves: every run of a model still goes through the worker and its budget.

**Several generations.** With `[recursion] generations` and `passes`, the step `recurse` replaces `edit` and `review`: the model a session leaves is the agent of the next one ([configs/qwen35_9b_self_recursive.toml](../configs/qwen35_9b_self_recursive.toml), not run yet when this was written). Between two sessions, a gate with no agent compares the weights the session left with the weights before it on practice problems kept out of the agent's practice set (`gate_problems`, `gate_samples`, `gate_categories`, `seed`). The edits are kept if the paired gain exceeds `min_gain` points; otherwise they are removed, and the weights from before that session stay the agent. The next session is a new conversation in the same workspace, told the gate's verdict ([prompts/continue_generation.md](../prompts/continue_generation.md)). `[harness] budget_edit` must equal `generations` × `passes`; `max_session_min` is the limit of one session. `recurse` can be run again after an interruption; the record is `eval_results/recursion/recursion.json`, and `results` adds a table of the generations.

### Sessions built on other sessions

- **More passes for a finished session:** `continue_session = true` with a larger `budget_edit`. The agent keeps its workspace and notes, and gets a continuation prompt.
- **Starting from another experiment:** `restore_from` (a backup folder), optionally with `rewind` to go back to an earlier point, or `import_edits` to apply the edits of other sessions.
- **A new session on the same folder:** `python pipeline.py archive` puts the current session aside and brings the weights and the budget back to the start.

## 6. Adding a tool

See [architecture.md, section 9](architecture.md#9-adding-a-tool): a script in [harness/](../harness/), a client and a worker function in [harness/wsp.py](../harness/wsp.py), a description in [harness/AGENTS.md](../harness/AGENTS.md), and a test in `smoke`. Before spending GPU time on agent sessions, it is worth checking offline that the tool's signal points the right way on saved outputs: two of our candidate tools failed such a check (see [the results journal](results/2026-11-28-qwen35-math-calibration.md)).

## 7. When something goes wrong

| Symptom | What to do |
|---|---|
| A Colab cell stays at `[ ]` and nothing happens | The notebook is not connected to the Colab server: in VS Code, "Notebook: Select Notebook Kernel", then your existing Colab server; if nothing is offered, "Developer: Reload Window" and try again. The server keeps running meanwhile |
| `check` fails on the GPU compute test | Some cloud GPUs compute wrong results in Triton kernels without any error. Take another server |
| `check` refuses the GPU | Not enough memory for this configuration (`min_gpu_gb`), or no native BF16 |
| `check --live` fails on Codex | Run `codex login --device-auth` again; check that the agent's LLM is available to your account |
| `check` fails on the Codex sandbox | The machine is probably an unprivileged container (a RunPod pod, for example), which forbids the user namespaces the sandbox needs. Do not turn the sandbox off: run agent sessions on a virtual machine, a dedicated server or Colab (section 1) |
| A step failed | `log --lines 80` shows why; fix the cause and run `all` again: what is done is skipped |
| The agent stopped before the end of its budget | Look at the end of its session log in `wsp_harness/logs/`: time limit (`max_session_min`), usage limit of the account, or an error |
| The server was cut during a session | The session in progress is lost unless its folder was copied while it ran. On a new server: `restore`, then `download setup`. A session can then be continued with the passes left (`continue_session`), but the agent loses the memory of its conversation, which must be reported |
| You need a step again | `python pipeline.py --config $CFG STEP --redo` |
