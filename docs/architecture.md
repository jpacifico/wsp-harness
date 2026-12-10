# How WSP-Harness works

This page explains how the harness is built: who does what, how a command of the agent reaches the GPU, how an edit is checked and recorded, which rules are enforced by the machine and which are checked afterwards, and where every file lives. For what weight-space programming is and what the tools are for, read the [overview](overview.md) first; for each pipeline step and how to read its result, see [phases.md](phases.md).

## 1. Three actors

An experiment involves three programs on one GPU server (a Colab machine or any Linux machine with a BF16 GPU):

```mermaid
flowchart LR
    P["<b>Pipeline</b><br/>pipeline.py<br/>prepares, starts, checks,<br/>exports, evaluates"]
    subgraph S["Codex sandbox (workspace-write)"]
        A["<b>Agent</b><br/>GPT-6.2 Astra via Codex CLI<br/>reads, writes scripts,<br/>calls <code>wsp</code>"]
        W[("wsp/<br/>its workspace,<br/>the only place it can write")]
    end
    G["<b>GPU worker</b><br/>wsp.py worker<br/>runs the model, checks edits,<br/>keeps the budget"]
    H[("wsp_harness/<br/>weights, state, budget,<br/>applied edits")]
    P -- "starts" --> A
    P -- "starts" --> G
    A -- "writes" --> W
    W -- "requests (files)" --> G
    G -- "results (files)" --> W
    G -- "reads and writes" --> H
    A -. "can read, cannot write" .-> H
```

- **The pipeline** ([pipeline.py](../pipeline.py) and the `steps_*.py` files) runs the experiment from start to end: it installs the harness, starts the GPU worker and the agent session, then reviews what the agent did, exports the edited model and evaluates it on held-out data. It runs outside the sandbox, with full rights, and the agent never sees its code or its data.
- **The agent** is a language model run by the Codex CLI in its `workspace-write` sandbox. It can read the disk but write only to its workspace, `wsp/`, and it has no network. It never loads the model itself: everything goes through one command, `wsp`.
- **The GPU worker** is the same program as the `wsp` command ([harness/wsp.py](../harness/wsp.py)), started by the pipeline in worker mode, outside the sandbox. It is the only process that runs the model or changes the weights. It checks every request, counts the passes and records every edit.

This split is what makes the budget and the edit rules hold: the agent can prepare anything it likes, but only the worker can spend a pass or change a weight.

## 2. The life of a `wsp` command

Take `wsp score --practice out.jsonl --limit 256`, run by the agent in its sandbox:

1. **The client writes a request.** `wsp` (client side) turns the command into a small JSON job and writes it as a file in `wsp/queue/`, inside the agent's workspace, since that is the only place it can write.
2. **The worker picks it up.** It polls `wsp/queue/` every second, renames the job to mark it as running, and checks it: is the command allowed in this experiment (some tools can be switched off with `disabled_tools`)? Is the session in the right phase? Is there budget left?
3. **The worker spends the pass and runs the job.** For `score`, it generates the answers with vLLM, grades them with the same grader as the final evaluation ([harness/_checks.py](../harness/_checks.py)) and writes the results into the agent's workspace.
4. **The worker answers.** It writes a `.result` file next to the job; the client, which was waiting, prints the summary and exits.

The analysis tools work the same way: `wsp` hands the job to the worker, and the worker calls the script of that tool ([section 3](#3-where-the-tools-are)) on the GPU. Commands that only read the weights (`list`, `stats`, `diff`, `diff-summary`, `status`) run in the client and cost nothing.

A pass is one job that runs the model: up to 512 generated answers, or up to 1,024 texts read without generation (teacher forcing), as in the MIT CSAIL study. The budget lives in `wsp_harness/state.json`, which the agent can read but not write.

## 3. Where the tools are

All the agent's tools are in [harness/](../harness/), the folder installed on the server for each experiment:

| File | Role |
|---|---|
| [wsp.py](../harness/wsp.py) | The `wsp` command (client side) and the GPU worker: options of every tool, budget, edit checks, records |
| [_gen.py](../harness/_gen.py), [_gen_hf.py](../harness/_gen_hf.py) | Generation, for `wsp run` and `wsp score` (vLLM, or transformers for models vLLM does not run) |
| [_trace.py](../harness/_trace.py) | `wsp trace`: activations and attention on saved texts |
| [_logprobs.py](../harness/_logprobs.py) | `wsp logprobs`: probabilities of candidate continuations, with a logit lens |
| [_branches.py](../harness/_branches.py) | `wsp branches`: branch points and per-block direct logit attribution |
| [_fork.py](../harness/_fork.py) | `wsp fork`: continuations of saved texts from a chosen point |
| [_checks.py](../harness/_checks.py) | Graders, shared by `wsp score` and the final evaluation |
| [AGENTS.md](../harness/AGENTS.md) | The agent's rules and the description of every tool (copied into its workspace by `setup`) |
| [practice/](../harness/practice/) | Practice data (for math, built by `setup` from the train splits of MATH and GSM8K) |

The task itself is a prompt in [prompts/](../prompts/), for example [prompts/edit_math.md](../prompts/edit_math.md); the pipeline fills in the budget and the paths.

The folder [tools/](../tools/) holds something else: our own scripts, run by hand outside any session (the practice-set builder, offline checks on a laptop, builders of reference edits). The agent never sees them.

## 4. How an edit works

An edit is a short Python file in the agent's workspace that defines `edit(W)`. `W` maps tensor names to the current weights; the function replaces the tensors it changes:

```python
import torch
DESCRIPTION = "Remove one direction from the MLP output of layer 15"
def edit(W):
    name = "model.language_model.layers.15.mlp.down_proj.weight"
    d = torch.load("/content/.../wsp/artifacts/direction.pt")   # a unit vector
    W[name] = W[name] - torch.outer(d, d @ W[name])
```

What happens next:

1. **The edit is computed in the sandbox.** `wsp apply`, or `--with-edit` on a command that runs the model, runs `edit(W)` on the client side and saves only the resulting tensors. The agent's code never runs outside its sandbox.
2. **The worker checks the tensors.** It refuses edits to forbidden tensors (for the math task: the embedding and output layer, the final norm, the vision encoder, the multi-token-prediction head) and any edit that only multiplies a whole tensor by a constant.
3. **Trying is not keeping.** With `--with-edit`, the worker runs that one job on the current weights plus the candidate, without changing anything. `wsp score` accepts several candidates in one run and compares them with the current model on the same problems and the same random draws (`--paired`).
4. **Keeping is recorded.** `wsp apply` writes the new tensors into the current weights and records the edit: its script, its tensors and its description, in `wsp_harness/edits_applied/` and in the state. `wsp undo` removes the last one. Before the first `apply`, the agent must have written its prediction in `reports/prediction.json`; the worker archives it out of its reach.
5. **The exported model is rebuilt, not copied.** The `export` step starts again from the original weights, replays the recorded edits, and compares the result with the original tensor by tensor: a changed tensor without a recorded edit stops the step. The published model ships with its edits (`wsp_edits/`: scripts, tensors, `manifest.json`), so anyone can rebuild it from the base model.

## 5. Which rules are enforced, and how

| Rule | How it holds |
|---|---|
| Write only to the workspace | Codex sandbox (`workspace-write`); `check` tests that it works on the machine |
| No network | Codex sandbox: network access is off by default in `workspace-write` and the harness does not turn it on (`check` tests the write limits, not this); `review` also flags network calls |
| Run the model only through `wsp`, within the budget | Only the worker can run the model on the GPU; it counts every pass |
| No edit to forbidden tensors, no whole-tensor scaling | Checked by the worker before any edit is applied or tried |
| Prediction before the first edit | Enforced by the worker |
| No training (gradients, optimizers, fitting loops) | Stated in the rules; flagged by `review` |
| No reading of evaluation data, of the pipeline code or of other experiments | Stated in the rules (the sandbox can read the disk); flagged by `review` |
| No secrets within reach | Tokens and deploy keys are removed from the environment of every process the agent can reach |

`review` runs after the session. It re-reads every command the agent ran (from the Codex session log) and every script it wrote, and flags patterns such as `backward(`, `torch.optim`, a direct model load (`from_pretrained`, `vllm`), a network call, the name of an evaluation set, the worker's queue or state, the pipeline's folder, the harness scripts, and the folders of other experiments. An alert is not a breach: each one is checked by hand, and the session reports say what was found.

The held-out data is never given to the agent: the evaluation sets are downloaded by the pipeline's evaluation steps, the rules forbid reading them (and `review` flags their names), and the practice data comes from disjoint sources (for math, the train splits of MATH without the MATH-500 problems, and GSM8K).

## 6. The pipeline around the session

One configuration file per experiment ([configs/](../configs/)) holds everything that defines it:

| Section | Content |
|---|---|
| `[paths]` | `root`, the server folder of this experiment; the backup folder; the reports folder |
| `[models]` | Target model and revision, base model for `wsp diff`, generation backend, notes on the architecture given to the agent |
| `[astra]` | Agent's LLM, reasoning effort, sandbox, session time limit, task prompt, forbidden paths |
| `[harness]` | Budget, pass size, token limit, forbidden tensors, disabled tools, per-tool limits, sampling |
| `[eval]` | Held-out sets and samples, thinking-disabled controls, reference models, benchmarks |
| `[publish]` | Hugging Face repo and model card settings |

`python pipeline.py --config FILE all` runs the steps in order and stops at the first failure: `check`, `download`, `setup`, `smoke`, `edit`, `review`, `export`, the evaluations, `results`. Each step records its state in `pipeline/state.json`, so running `all` again skips what is done; the agent sessions never run again without `--redo`. [phases.md](phases.md) describes every step.

Because each experiment has its own `root`, several experiments can live on one server without touching each other's weights, budget, state or backups, and each one forbids the agent to read the others' folders. They share the GPU, so they run one at a time.

## 7. Files on the server

Under the experiment's `root`:

| Folder | Content |
|---|---|
| `wsp/` | The agent's workspace: its rules (`AGENTS.md`), task, scripts, runs, artifacts, edits, notes and reports; `queue/` for the worker |
| `wsp_harness/` | The harness: `wsp.py` and the tool scripts, weights (`models/original`, `models/current`, `models/base`), `state.json` (phase, budget, edits), `edits_applied/`, the Codex session logs |
| `pipeline/` | State of the steps and logs |
| `eval_results/` | Evaluation outputs: every generated answer and its grade |
| `export/` | The edited model and its `wsp_edits/` |
| `report/` | `results.md` and `results.json` |

The pipeline copies everything except the full weights and very large files to a backup folder (Google Drive on Colab) at the end of the agent session and of each evaluation; `restore` brings an experiment back on a new server, and `download setup` rebuilds the weights.

## 8. Driving a server from another machine

On Colab, [colab_launcher.ipynb](../colab_launcher.ipynb) gets the code onto the server, installs the dependencies and signs Codex in. It can also start a small controller ([remote.py](../remote.py)) that runs pipeline commands queued in a private Git repository and sends back the reports, the status and the logs. From another machine, [remote.sh](../remote.sh) queues a command and shows what the server reported. The controller accepts only pipeline steps (never a shell command, never a publication), updates the code only when no command is running, and a supervisor restarts it if it stops.

## 9. Adding a tool

A new tool needs three pieces, on the model of `wsp branches`:

1. **A script** `harness/_name.py` that does the GPU work on files (inputs and outputs in the agent's workspace).
2. **Two functions in [wsp.py](../harness/wsp.py)**: `cmd_name`, the client side (options, then `submit` of a job), and `job_name`, the worker side (budget, limits from the configuration, call of the script). Register the job and the command with the others, and give the tool a name that `disabled_tools` can switch off.
3. **A description in [AGENTS.md](../harness/AGENTS.md)**: the question the tool answers, when to use it, its input, its output and how to read it, with an example that does not give away the task at hand.

Then add the tool to the `smoke` step, so that every new server tests it before a session starts. A tool's help and description are part of what the agent reads: keep task-specific hints out of them.
