# Chocolatine × Weight-Space Programming

**New to the project?** Start with [docs/overview.md](docs/overview.md) ([en français](docs/overview.fr.md)): what weight-space programming is, what WSP-Harness adds, how it works, the agent's tools and our results.

An LLM agent (GPT-6.2 Astra, through Codex) audits [Chocolatine-2-4B-Instruct-DPO-v2.1](https://huggingface.co/jpacifico/Chocolatine-2-4B-Instruct-DPO-v2.1), then edits its weights directly to fix one behavior, without training or gradients. The method follows the MIT CSAIL blog post [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/). [targeted_editing.md](targeted_editing.md) explains how an edit works.

The original and edited models are then compared on a held-out language test and with LM Evaluation Harness. If the result is convincing, the edited model can be published on Hugging Face.

## Quick start

On a Linux machine with an A100 or L4 GPU (BF16 is required, so a T4 will not work):

```bash
bash install.sh                      # once per machine
codex login --device-auth            # once per machine: sign in with ChatGPT
python pipeline.py all --detach      # runs every step that is not done yet, in the background
python pipeline.py status            # where we are, at any time
python pipeline.py log --follow      # live log of the running step
```

On Colab, open [colab_launcher.ipynb](colab_launcher.ipynb). It gets the code onto the server from the private GitHub repo `jpacifico/chocolatine-wsp` (with a read-only deploy key of the repo, asked once per kernel; see the launcher), installs the dependencies and runs the same commands. The notebook holds no state, so it can be reloaded or closed at any time. After changing the code, push it to GitHub and run the first cell of the launcher again.

Set `root` in [config.toml](config.toml) to where the work should go. The default, `/content`, is the Colab path; on another machine, use for example `~/wsp_run`.

## Working on another model

Each model has its own configuration file. [config.toml](config.toml) is for Chocolatine; [configs/aramis.toml](configs/aramis.toml) is for [Aramis-2B-BitNet-bf16](https://huggingface.co/jpacifico/Aramis-2B-BitNet-bf16). Choose one with `--config` or the `WSP_CONFIG` environment variable (on Colab, `MODEL_CONFIG` in the first cell of the launcher):

```bash
python pipeline.py --config configs/aramis.toml all --detach
python pipeline.py --config configs/aramis.toml status
```

Each configuration has its own `root`, so the folders, the state, the budget and the backups of one model never touch the other's. Run one model at a time: they share the GPU.

For a new model, copy a configuration and set, in `[models]`:
- `target`, the model to audit and edit, and `base`, its starting model (reference of the diffs);
- `backend`: `vllm`, or `transformers` for an architecture vLLM does not run;
- `description` and `notes`, shown to Astra in its rules: what the model is, and anything about its architecture that matters for an edit.

In `[astra]`, `audit_criteria` lists the criteria of the audit, and `criterion` the target of the edit phase (choose it after reading the audit). In `[eval]`, `tasks_test` adds the held-out test of agentic tasks.

Aramis is a BitNet b1.58 model, which changes three things:
- vLLM does not run BitNet, so generation and LM Eval go through transformers (`backend = "transformers"`);
- its linear weights are stored in BF16 but quantized to ternary values at every forward pass. A small edit of these weights may have no effect at all, so `notes` gives Astra the quantization formula, and points it to the continuous levers (the RMSNorm weights and the embeddings);
- the reference of the diffs is `microsoft/bitnet-b1.58-2B-4T-bf16`.

Aramis is a bilingual French/English "agentic" model, meant to perform small tasks inside agentic pipelines. Its audit therefore looks at instruction following, structured outputs (JSON, tool calls, labels), the requested language, multi-turn consistency and concision. Its evaluation adds [eval/agentic_tasks.json](eval/agentic_tasks.json): 55 small pipeline tasks in French and English, checked automatically. Astra gets a separate practice set of the same kinds ([harness/practice/agentic_practice.json](harness/practice/agentic_practice.json), other tools and wordings) and the tools to score it ([docs/phases.md](docs/phases.md#astras-tools)).

### Calibration: Qwen3.5-0.8B on math

[configs/qwen35_math.toml](configs/qwen35_math.toml) follows the Qwen3.5-0.8B / MATH experiment of the MIT blog post, to check that our harness and Astra can remove a known blockage (published MATH-500 results: original 7.9%, GPT-6 Astra 12.3% / 14.1% / 48.1% with 10 / 25 / 50 passes; Claude Mythos 5.1 32.5% with 10 passes, 58.7% with 18). Same model revision, thinking mode, sampling (temperature 0.6, top_p 0.95, top_k 20, presence penalty 1.5), last `\boxed{}` graded with math-verify, 10 passes, the same out-of-scope tensors; but a reduced cost to fit an ordinary Colab session: answers of at most 16,384 tokens instead of 32,768, and MATH-500 with 2 samples instead of 4. Our numbers are therefore not directly comparable with the published ones; for a direct comparison, `eval-math` also evaluates the two published Mythos edits under our protocol (`reference_models`: the 10-pass edit alone, and the published 18-pass model), next to the original, the edited model, and the original with thinking disabled. No audit (`audit = false`): the target is given by [prompts/edit_math.md](prompts/edit_math.md). Astra's practice set is built by `setup` from the train splits of MATH and GSM8K ([tools/build_math_practice.py](tools/build_math_practice.py)).

**Result of the first run (2026-11-28)**, MATH-500 at 16,384 tokens: original 8.5%, GPT-6.2 Astra 13.1% (10 passes, one rank-one edit in layer 11), Mythos 30.9% (10 passes) and 58.3% (18 passes), original without thinking 46.0%. Control run with the basic tools only: 15.0%, so the extra tools did not improve the result at 10 passes. Details, Astra's method, the comparison with the Mythos edit and reading: [docs/results/2026-11-28-qwen35-math-calibration.md](docs/results/2026-11-28-qwen35-math-calibration.md).

**Control run: basic tools only.** [configs/qwen35_math_basic.toml](configs/qwen35_math_basic.toml) repeats the calibration with the same agent, task and budget, but Astra only gets `wsp run`, `wsp trace`, the weight-reading commands, `apply`/`undo` and the practice data ([prompts/edit_math_basic.md](prompts/edit_math_basic.md)): no `wsp score`, `wsp logprobs`, `--with-edit` or `--paired` (`[harness] disabled_tools`; the commands disappear from `wsp -h` and from AGENTS.md, and the worker refuses them). It runs in its own folders (`/content/qwen35_basic`); the first experiment's folders and the Drive backups are off limits for Astra (`[astra] forbidden_paths`, in AGENTS.md and flagged by `review`). `eval-math` reuses the generations of the original from the first experiment (`[eval] reuse_generations_from`) and does not evaluate the Mythos models again.

**Offline edit and `wsp branches` (2026-11-29).** Offline checks on the Mac (docs/results) led to `wsp branches` (branch points of saved texts, direct logit attribution) and to an edit built from it without any generation (`attribution_edit`, a reference model of [configs/qwen35_math.toml](configs/qwen35_math.toml), built by [tools/analysis/wait_edit.py](tools/analysis/wait_edit.py)). The `eval-refs` step evaluates the original and the reference models only, without an exported model; reference models whose generations exist are not downloaded or built again. [configs/qwen35_math_branches.toml](configs/qwen35_math_branches.toml) runs a new session with the full tools plus `wsp branches`, in its own folders. On a new server:

```
python pipeline.py --config configs/qwen35_math.toml restore                     # first experiment, from the Drive backup
python pipeline.py --config configs/qwen35_math.toml check download setup eval-refs
python pipeline.py --config configs/qwen35_math_branches.toml all
```

## Steps

[docs/phases.md](docs/phases.md) explains in detail what happens in each step and how to read its result ([version française](docs/phases.fr.md)).

| Step | What it does | Duration |
|---|---|---|
| `check` | GPU and BF16, Codex installed and logged in, Codex sandbox working | seconds |
| `download` | Chocolatine and Qwen3-4B-Instruct-2507 (skipped if already there) | minutes |
| `setup` | Installs the harness; safe to run again, it never resets the state | seconds |
| `smoke` | Quick test of the original model in BF16 | 1–2 min |
| `audit` | Astra session: scores each criterion and says whether a weight edit could help | up to `max_session_min` |
| `edit` | Astra session: targeted weight edits on `criterion` | up to `max_session_min` |
| `review` | Re-reads Astra's commands and scripts, looking for rule breaches | seconds |
| `export` | Rebuilds the edited model, copies it with its edits, compares it with the original | 1–2 min |
| `eval-language` | Held-out language test, original vs edited | minutes |
| `eval-tasks` | Held-out test of small agentic-pipeline tasks (if `tasks_test` is set), original vs edited | minutes |
| `eval-math` | Held-out math (MATH-500, GSM8K) in thinking mode, if `math_sets` is set, original vs edited | about an hour per model |
| `eval-lm` | LM Evaluation Harness, original vs edited | tens of minutes |
| `results` | Writes `report/results.md` | seconds |
| `publish` | Writes the model card; uploads only with `--yes` | minutes |
| `archive` | Puts an edit session aside to start a new one from the original weights | seconds |

Other commands: `status`, `log [--follow] [--lines N]`, `backup`, `restore`, `collect --to DIR`.

How the steps behave:
- `python pipeline.py all` stops at the first failure. Run the same command again after fixing it: whatever is already done is skipped.
- `audit` and `edit` cost Astra sessions, so they never run again without `--redo`. `edit` refuses to start while a previous session is still in place: run `archive` first.
- Only one step runs at a time. A second command is refused, with a message naming the step that is running.

## Getting the reports on the Mac

Section 6 of the Colab launcher runs `python pipeline.py collect` and sends the reports of the current model to the private repo `jpacifico/chocolatine-wsp-runs`, in a folder named after the model: audit, Astra's reports, prompts and edit scripts, evaluations, results and logs, never the weights. On the Mac:

```bash
./sync_runs.sh
```

brings them into `runs/`, a clone of that repo, ignored by this one. The reports thus never go back to the Colab server, where Astra could read them.

## Remote control from the Mac

Section 7 of the Colab launcher starts `remote.py` on the server. Every minute, it runs the commands queued in the reports repo (`control/queue/`), one at a time, and sends back the reports, the pipeline status (`control/status_<config>.txt`), the result of each command (`control/done/`) and its own log. On the Mac:

```bash
./remote.sh run configs/aramis.toml check --live download setup smoke   # queue a command
./remote.sh status                                                     # what the server reported
```

The controller only accepts pipeline steps, `status`, `backup` and `restore`, with `--live` and `--redo`: no shell command, and no `publish --yes`. It updates the code when it is idle, and restarts itself if `remote.py` changed.

## Where things are

Under `root`:

| Folder | Content |
|---|---|
| `pipeline/` | State of the steps (`state.json`) and logs: `pipeline.log` (summary), one detailed log per step |
| `wsp/` | Astra's workspace, the only folder it can write to: its prompts, runs, artifacts, edits and reports |
| `wsp_harness/` | The harness: tool `wsp`, model runner, state and budget, weights, applied edits, Astra session logs, archives |
| `eval_results/` | Language test and LM Eval results |
| `export/` | The edited model, with `wsp_edits/` (Astra's scripts, resulting tensors, reports, `manifest.json`) |
| `report/` | `results.md` and `results.json` |

Backups (everything except the full weights) go to `backup_dir` and/or `backup_hf_repo` after each Astra session and each evaluation. After a crash: `python pipeline.py restore`, then `python pipeline.py download setup`.

## Rules for Astra and how they are enforced

- **What Astra can write to.** Astra works in the Codex sandbox (`workspace-write`). It can read everything, but can only write to `wsp/`. The `check` step verifies that the sandbox actually works on the machine.
- **What runs outside the sandbox.** Model runs and weight edits go through a GPU worker running outside the sandbox. The worker checks every request and keeps the budget (15 runs for the audit, 35 for the edits).
- **Where Astra's code runs.** Astra's edit code runs inside the sandbox; the worker only receives the resulting tensors.
- **Prediction before editing.** The first edit is refused until Astra has written its prediction, which is then archived out of its reach.
- **Rules the sandbox cannot enforce.** Not training, not reading the evaluation sets or this code, not using the internet: these are stated in [harness/AGENTS.md](harness/AGENTS.md), and `review` flags anything suspicious.
- **When the test set is visible.** The language test ([eval/language_test.json](eval/language_test.json)) is part of this repo, so Astra could technically read it on the server. The rules forbid it, and `review` looks for it.

## Files

| File | Role |
|---|---|
| `pipeline.py` | Command line: steps, state, lock, logs |
| `steps_setup.py`, `steps_agent.py`, `steps_eval.py` | The steps |
| `common.py` | Configuration, paths, logging, backups |
| `config.toml`, `configs/` | All settings, one file per model |
| `harness/` | Installed on the server by `setup`: `wsp.py` (Astra's tool and the worker), `_gen.py` (vLLM), `_gen_hf.py` (transformers), `_trace.py` (activations), `_logprobs.py` (log-probabilities, logit lens), `_branches.py` (branch points and direct logit attribution), `_fork.py` (counterfactual continuations of saved texts), `_checks.py` (automatic checks shared with the evaluation), `practice/` (practice sets), `AGENTS.md` (Astra's rules) |
| `prompts/` | Astra's prompts: audit, edit, summary of a previous session |
| `eval/language_test.json` | Held-out language test (French prompts and an English control) |
| `eval/agentic_tasks.json` | Held-out test of small agentic-pipeline tasks, in French and English |
| `colab_launcher.ipynb` | Launcher for Colab |
| `sync_runs.sh` | Brings the reports sent from Colab into `runs/` |
| `remote.py`, `remote.sh` | Remote control: the controller on the Colab server, and the Mac side |
