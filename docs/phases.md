# What happens in each phase

[Version française](phases.fr.md)

This page describes what each step of the pipeline does, what it produces, and how to read its result. The examples come from the Qwen3.5-0.8B / MATH experiments ([configs/qwen35_math_branches.toml](../configs/qwen35_math_branches.toml)). For installation and commands, see the [README](../README.md); for an introduction to the project, the [overview](overview.md).

## Before you start: the setting

- **Two folders.**
  - `wsp/` is the agent's workspace, the only place it can write to.
  - `wsp_harness/` holds the harness: the `wsp` tool, the weights, the state and the budget. The agent can read it but not change it.
- **The GPU worker.** Every model run and every weight edit goes through a worker that runs outside the agent's sandbox. It checks each request and keeps the budget.
- **Harness phases.** The harness is in one of three phases:
  - `audit`: the agent can run the model, but not edit it;
  - `edit`: the agent can run the model and edit it;
  - `closed`: nothing is allowed, outside the agent's sessions.
- **Running the pipeline.**
  - `python pipeline.py --config FILE all` runs every step that is not done yet, in order, and stops at the first failure.
  - `python pipeline.py --config FILE status` shows where things are.
  - Every step has its own log in `pipeline/logs/`.

## The agent's tools

The agent reaches the model only through `wsp`. Reading the weights is free; every model run counts against the budget of the phase. A run (a *pass*) is at most 512 generated answers or 1,024 texts read without generation. Running the model in any other way, even on CPU, is forbidden. A command that only reuses answers already generated for the current weights (same prompt, seed and token limit) runs nothing and is not counted.

| Command | What it gives | Cost |
|---|---|---|
| `wsp list`, `stats`, `diff`, `diff-summary` | the tensors, their statistics, the differences with the base or original model | free |
| `wsp run` | the model's answers to a set of prompts | 1 run |
| `wsp score` | answers plus automatic grading with the same checker as the final evaluation ([harness/_checks.py](../harness/_checks.py); for math, the last `\boxed{}` checked with math-verify) | 1 run |
| `wsp score --practice` | the same on the practice set (for math: the train splits of MATH, without the MATH-500 problems, and GSM8K), which the agent can read | 1 run |
| `wsp logprobs` | for a prompt and candidate continuations, their exact log-probabilities, and optionally what each layer predicts (logit lens) | 1 run |
| `wsp trace` | activations (mean, token by token, or attention patterns), in float16 or float32 | 1 run |
| `wsp branches` | on saved texts, the positions where the model hesitated, between which tokens, and the share of each attention and MLP block in the choice (direct logit attribution), with the token directions | 1 run |
| `wsp fork` | on saved texts, what the model would have produced if it had done something else at a chosen point (an imposed text, or nothing as a control), graded like `wsp score` | 1 run |
| `wsp apply` / `wsp undo` | apply or undo an edit (edit phase) | free |
| `--with-edit FILE` | on `run`, `score`, `logprobs`, `trace`, `branches` and `fork`: the run uses the current weights plus a candidate edit, without applying or recording it. With `wsp score --paired`, the same problems and seeds on the current and the edited weights, with the paired difference and its standard error. `wsp score` accepts several `--with-edit` in one run | 1 run |
| answer reuse | `wsp run` and `wsp score` keep the answers of the current weights for each prompt and seed and do not generate them again | free |

The candidate edits tried this way are kept in `wsp_harness/tries/` and checked by `review`.

## 1. `check`: is the machine ready?

- **What happens:**
  - checks that an NVIDIA GPU is visible and supports BF16 (an A100 or H100 does; a T4 does not), and that it computes correctly (a matrix product and a Triton kernel: some servers return wrong results without any error);
  - checks that the generation engine (vLLM) can be imported;
  - checks that the Codex CLI is installed and signed in with ChatGPT;
  - tests the Codex sandbox: writing to `wsp/` must work, writing to `wsp_harness/` must be refused.
- **`--live` option:** if the sandbox cannot be tested directly with this Codex version, `check --live` runs a tiny real Codex session, exactly as the agent's sessions run, and judges by the result. It costs one small request on the ChatGPT plan.
- **Result:** "sandbox OK" means the agent cannot touch the harness. If the sandbox does not protect the harness, the step fails, and no agent session should be run.

## 2. `download`: the models

- **What happens:** downloads the target model (here Qwen/Qwen3.5-0.8B, at a fixed revision) and its base model (Qwen3.5-0.8B-Base, the reference of `wsp diff`) into `wsp_harness/models/`. Files already there are skipped.
- **Duration:** a few minutes the first time.

## 3. `setup`: installing the harness

- **What happens:**
  - installs the `wsp` tool, the generation scripts (vLLM) and the analysis scripts in `wsp_harness/`;
  - builds the practice set when the configuration has one (`practice_builder`);
  - writes the harness settings from the configuration: budget, limits, sampling, forbidden tensors;
  - writes the agent's rules (`wsp/AGENTS.md`, from [harness/AGENTS.md](../harness/AGENTS.md), with the model's description and notes);
  - creates `models/current`, the weights the agent works on: the original plus any recorded edits.
- **Safe to run again:** it refreshes the code and never resets the budget or the recorded edits.

## 4. `smoke`: quick test of the model and the tools

- **What happens:** the original model answers three short prompts; then `wsp logprobs`, `trace`, `branches` and `fork` each run once on a tiny example.
- **Purpose:** checks that the model loads, answers and that every tool works before spending an agent session. It does not count against the agent's budget.
- **Engine:** vLLM, or transformers for a model vLLM does not run (`backend` in the configuration). The same engine is used by the agent's runs and by the evaluations.

## 5. `audit`: the diagnosis (optional agent session)

Skipped when the configuration sets `audit = false`, as in the Qwen3.5-0.8B / MATH protocol, where the target is given.

The audit is the **diagnosis before the surgery**: which defects of a model are worth a weight edit, and which are not. It follows the main lesson of the MIT CSAIL study: a targeted edit can remove a **blockage**, but cannot add a **missing capability**.

- **What the agent can do:** read the weights freely and run the model within `budget_audit` runs. It cannot edit anything: the worker refuses `wsp apply` during this phase.
- **The criteria evaluated** are set in the configuration (`audit_criteria`).
- **The report (`wsp/reports/audit.json`)** contains one card per criterion: failure rate, examples, type (**blockage**, **gap** or **unknown**), suspected location, estimated gain, confidence and a short rationale, then a ranking of the criteria.
- **Important:** the audit **does not choose** the target of the edit phase. You choose it with `criterion` in the configuration.
- **Cost:** an agent session. It is never run again without `--redo`.

## 6. `edit`: the targeted edit (agent session)

- **Before starting:** no previous edit session may still be in place (no recorded edits, no edit budget used, no `edit_report.json`), unless the configuration continues it (`continue_session`). Otherwise, run `archive` first.
- **What the agent can do:** run the model within `budget_edit` runs (10 in the MIT CSAIL protocol), and apply or undo edits.
- **The task** is in a prompt such as [prompts/edit_math.md](../prompts/edit_math.md): the target, the evaluation protocol, the practice data, the budget, what is in and out of scope, and some advice (diagnose first, localise causally, measure with enough power, keep an edit only if its gain clearly exceeds its standard error on problems not used to choose it).
- **The expected protocol:**
  1. **Predict before editing.** The agent writes `reports/prediction.json`: how it measures failure, the expected rate before and after, its confidence. The harness refuses the first edit until this file exists, then archives it out of the agent's reach, so its estimates can be checked afterwards.
  2. **Diagnose and localise** with the tools above.
  3. **Edit.** Each edit is a small Python file `edits/NNN_name.py` with a function `edit(W)`. It runs inside the sandbox; the worker only receives the resulting tensors. It checks their names, shapes and values, refuses forbidden tensors and whole-tensor scaling, writes them into `models/current`, and records them in `wsp_harness/edits_applied/`.
  4. **Compare, keep or undo**, with `--with-edit` and `--paired`.
  5. **Report.** The agent writes `reports/edit_report.json`: edits kept, explanation, measurements before and after on practice problems not used to choose the edits.
- **Result:** the step succeeds as soon as the report is written, **even if no edit is kept**. A well-documented negative result is a valid outcome.
- **Cost:** an agent session. It is never run again without `--redo`.

## 7. `review`: checking that the rules were followed

- **What happens:** re-reads every command the agent ran and every script it wrote, looking for signs of a rule breach: training (`torch.optim`, `.grad`), running the model outside `wsp`, reading the evaluation sets or other experiments' folders, network access.
- **Result:** a list of alerts in `wsp_harness/reports/review.txt`. **An alert is not necessarily a breach.** Reading a harness script to understand its output format triggers one, for example. Each alert has to be checked by hand.

## 7b. `attempts`, `select`, `eval-attempts`: Multi-Start, several independent sessions

With `[attempts] count = k` in the configuration, the budget is split into k independent sessions instead of one ([design note](design/decision-guardrails.md)).

- **`attempts`** runs the k sessions one after the other. Each is the ordinary pipeline (`download`, `setup`, `edit`, `review`, `export`) in its own folders, `<root>_a1` to `<root>_ak`, with the same instructions and tools. Its agent cannot read the other attempts' folders. A finished session is not run again.
- **The validation reserve.** A seeded random sample of the practice set (`selection_problems`) is left out of every attempt's practice set. No agent sees it.
- **`select`** has the original model and the model of each attempt answer the reserve, and grades the answers with the practice checks. The attempt with the highest accuracy becomes the experiment's exported model (at equal accuracy, the one that changes fewer weights). The steps after it (`eval-math`, `eval-lm`, `results`) then work on that model. `export` is skipped.
- **`eval-attempts`** runs the short held-out evaluation (`eval_sets`) of every attempt, to see afterwards how well the selection chose. The report lists every attempt, selected or not.
- **Counting passes.** The selection generates answers too: one pass for the original and one per attempt that kept an edit, for 512 problems. The report gives the total.
- **`deepen`** (optional, `deepen_passes`): after the selection, the selected attempt's session goes on in its own workspace for that many more passes, then its model gets the short held-out evaluation. The experiment's exported model and its evaluation stay those of the selection; the report gives the deepened model's scores next to them.

## 8. `export`: the edited model

- **What happens:**
  - rebuilds the weights from the original and the recorded edits;
  - copies the model to `export/<name>/`;
  - adds `wsp_edits/`: the agent's scripts, the resulting tensors, its reports, and a `manifest.json` that is enough to rebuild the model from the original.
- **Checks:**
  - the exported model is compared with the original, tensor by tensor;
  - the step fails if a tensor changed without a recorded edit;
  - it warns if no edit was kept, in which case the exported model **is** the original.

## 9. `eval-math`: held-out math

For configurations that set `math_sets`.

- **What happens:** MATH-500 (`math500_samples` samples per problem) and optionally GSM8K (`gsm8k_samples`, first `gsm8k_limit` problems of the test split), downloaded from the Hugging Face Hub, never shown to the agent. Thinking mode, with the sampling and token limit of the configuration; the last `\boxed{}` of each answer is graded with math-verify.
- **Models:**
  - the original and the edited model;
  - with `control_no_thinking`, the original with thinking disabled (temperature 0.7, top-p 0.8, 8,192 tokens): it shows how much thinking mode costs this model, and whether an edit goes beyond simply avoiding it;
  - with `no_thinking_models`, the edited model with thinking disabled too (side effects in the mode the edit did not target);
  - with `reference_models`, other edits of the same model under the same protocol (for example the published Mythos edits, an edit built offline, or a random control). They are only fetched by this step, after the agent's session, and deleted afterwards.
- **Result:** accuracy with its standard error over samples and over problems, the share of answers cut at the token limit, the share whose thinking was closed, the mean length, and, compared with the original on the same answers, the answers fixed and broken.
- **Reuse:** with `reuse_generations_from`, the generations of the original made by another experiment under the same protocol are reused instead of being generated again.

## 9b. `eval-refs`: reference models only

The same evaluation for the original and the reference models only, without an exported model: for example to measure an edit built offline. Generations already made are reused.

## 9c. Other held-out tests

For other targets than math, the configuration can set:

- **`eval-language`** (`language_test`): the original and edited models answer the same prompts with the same seeds; the language of each sentence is detected, and the test reports the share of answers in the right language, the share cut at the token limit, and the answers fixed and broken by the edit;
- **`eval-tasks`** (`tasks_test`): small pipeline tasks (extraction to JSON, tool calls, single labels, format and length constraints), each checked automatically, with the pass rates and the answers fixed and broken.
- **`probe`** (`[probe] file`): scripted measurements on held-out prompts, with no agent. It can run before any session, on the original model alone, to measure how often a behaviour occurs and in which conditions; after `export`, it runs the same prompts on the edited model and compares.
  - **Measures.** Each prompt carries named measures. A measure is a list of automatic checks applied to a part of the answer: the whole text, the final answer (after `</think>`) or the reasoning. Its verdict is passed, failed or undetermined (no such part, or a text too short to tell its language).
  - **The report** (`report/probe.md`) gives, per category of prompts:
    - the pass rate of each measure with its standard error, and the answers fixed and broken by the edit;
    - the share of answers cut at the token limit;
    - the dominant language of the reasoning and of the final answer.
  - **Forks and branches (optional).** The probe file can also ask for forks of the original's saved answers (what an imposed opening changes, against a control with no insert) and for a `branches` analysis of where those answers hesitate.

## 10. `eval-lm`: LM Evaluation Harness

- **What happens:** the original and the edited model are evaluated with the same settings on the tasks of the configuration (`mc_tasks`, `gen_tasks`): for Qwen3.5-0.8B, ARC-Challenge, HellaSwag, WinoGrande and MMLU. By default, the first 300 examples of each task are used (`limit`).
- **Purpose:** checks that the edit **broke nothing** outside its target.
- **Reading the results:** the "beyond noise?" column compares the difference with the combined standard error. vLLM is not perfectly deterministic, so differences of about one point can appear even between two identical models.

## 11. `results`: the report

- **What happens:** gathers everything in `report/results.md`: the edits kept and the runs used, the number of review alerts, the held-out tests, the LM Eval table, the agent's prediction and edit report. `report/results.json` is used by `publish`.

## 12. `publish`: Hugging Face

- **What happens:**
  - writes the model card (`README.md` of the exported model): method, edits, the agent's explanation, evaluation tables, reproducibility, limitations;
  - shows the card;
  - uploads **only with `--yes`**, to a private repo by default.
- **Check:** it refuses if the results belong to another version of the exported model.

## Sessions built on other sessions

- **`continue_session`** (configuration): a finished edit session gets more runs (a larger `budget_edit`). The agent keeps its workspace and notes, and a continuation prompt is added ([prompts/continue_session.md](../prompts/continue_session.md)).
- **`rewind`**: puts a restored session back to an earlier point (`[astra] rewind`), to continue it again from there under other conditions. Everything the later session produced is removed from the workspace and the harness; the weights must not have changed since.
- **`import-edits`**: applies, on top of the current weights, edits kept by other sessions on the same model (`[astra] import_edits`), and gives the agent their scripts, that session's notes and report, and the list of the practice problems it used.
- **`restore_from`** (configuration): the experiment starts from another experiment's backup.

## Analysis step

- **`fork-check`**: counterfactual continuations of saved texts with the current weights, outside the agent's budget and never shown to the agent. A tool for the experimenter, for example to check a candidate tool offline.

## `archive`: starting a new edit session

- **What happens:**
  - puts the current edit session aside in `wsp_harness/archive/session_<date>/`. The agent can read the archive in its next session, but not change it;
  - keeps the audit, the prompt sets and the evaluations of the original;
  - archives everything else: edits, reports, artifacts, evaluations of the edited model;
  - brings the weights back to the original and the budget back to zero.
- **Then:** `python pipeline.py edit` starts a new session, with a summary of the previous one when the configuration sets `previous_context`.
