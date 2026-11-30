# What happens in each phase

[Version française](phases.fr.md)

This page describes what each step of the pipeline does, what it produces, and how to read its result. For installation and commands, see the [README](../README.md); for how a weight edit works, see [targeted_editing.md](../targeted_editing.md).

## Before you start: the setting

- **Two folders.**
  - `wsp/` is Astra's workspace, the only place it can write to.
  - `wsp_harness/` holds the harness: the `wsp` tool, the weights, the state and the budget. Astra can read it but not change it.
- **The GPU worker.** Every model run and every weight edit goes through a worker that runs outside Astra's sandbox. It checks each request and keeps the budget.
- **Harness phases.** The harness is in one of three phases:
  - `audit`: Astra can run the model, but not edit it;
  - `edit`: Astra can run the model and edit it;
  - `closed`: nothing is allowed, outside Astra's sessions.
- **Running the pipeline.**
  - `python pipeline.py all` runs every step that is not done yet, in order, and stops at the first failure.
  - `python pipeline.py status` shows where things are.
  - Every step has its own log in `pipeline/logs/`.

## Astra's tools

Astra reaches the model only through `wsp`. Reading the weights is free; every model run counts against the budget of the phase.

| Command | What it gives | Cost |
|---|---|---|
| `wsp list`, `stats`, `diff`, `diff-summary` | the tensors, their statistics, the differences with the starting model | free |
| `wsp run` | the model's answers to a set of prompts | 1 run |
| `wsp score` | answers plus automatic checks (JSON keys, tool calls, labels, formats, language), with the same rules as the final evaluation ([harness/_checks.py](../harness/_checks.py)); pass rates by language and kind of task | 1 run |
| `wsp score --practice` | the same on the practice set, when the configuration has one (`practice`): tasks of the same kinds as the held-out test, but other tools, schemas and wordings. Astra can read it | 1 run |
| `wsp logprobs` | for a prompt and candidate beginnings of the answer (`{`, `` ``` ``, "Sure"…), their exact log-probabilities, and optionally what each layer predicts (logit lens) | 1 run |
| `wsp trace` | activations (mean, token by token, or attention patterns), in float16 or float32 | 1 run |
| `wsp fork` | on saved texts, what the model would have produced if it had done something else at a chosen point (an imposed text, or nothing as a control), graded with the same checks as `wsp score` | 1 run |
| `wsp branches` | on saved texts, the positions where the model hesitated, between which tokens, and the share of each attention and MLP block in the choice (direct logit attribution), with the token directions | 1 run |
| `wsp apply` / `wsp undo` | apply or undo an edit (edit phase) | free |
| answer reuse | `wsp run` and `wsp score` keep the answers of the current weights for each prompt and seed and do not generate them again; in a paired comparison, all generations go to the candidates. `wsp score` accepts several `--with-edit` in one run | free |
| `--with-edit FILE` | on `run`, `score`, `logprobs`, `trace`, `branches` and `fork`: the run uses the current weights plus a candidate edit, without applying or recording it (edit phase) | 1 run |

The candidate edits tried this way are kept in `wsp_harness/tries/` and checked by `review`.

## 1. `check`: is the machine ready?

- **What happens:**
  - checks that an NVIDIA GPU is visible and supports BF16 (an A100 or L4 does; a T4 does not);
  - checks that the Codex CLI is installed and signed in with ChatGPT;
  - tests the Codex sandbox: writing to `wsp/` must work, writing to `wsp_harness/` must be refused.
- **`--live` option:** if the sandbox cannot be tested directly with this Codex version, `check --live` runs a tiny real Codex session, exactly as Astra's sessions run, and judges by the result. It costs one small request on the ChatGPT plan.
- **Result:** "sandbox OK" means Astra cannot touch the harness. If the sandbox does not protect the harness, the step fails, and no Astra session should be run.

## 2. `download`: the models

- **What happens:** downloads Chocolatine-2-4B-Instruct-DPO-v2.1 and Qwen3-4B-Instruct-2507 (its starting model, used for comparisons) into `wsp_harness/models/`. Files already there are skipped.
- **Duration:** a few minutes the first time (about 16 GB).

## 3. `setup`: installing the harness

- **What happens:**
  - installs the `wsp` tool, the generation script (vLLM) and the activation-recording script in `wsp_harness/`;
  - writes the harness settings from `config.toml`;
  - writes Astra's rules (`wsp/AGENTS.md`);
  - creates `models/current`, the weights Astra works on: the original plus any recorded edits.
- **Safe to run again:** it refreshes the code and never resets the budget or the recorded edits.

## 4. `smoke`: quick test of the model

- **What happens:** the original Chocolatine answers three French questions in BF16. The answers are shown in the log.
- **Purpose:** checks that the model loads and answers correctly before spending Astra sessions. It does not count against Astra's budget.
- **Engine:** vLLM, or transformers for a model vLLM does not run, such as Aramis-2B-BitNet (`backend` in the configuration). The same engine is used by Astra's runs and by the evaluations.

## 5. `audit`: the diagnosis (Astra session)

Skipped when the configuration sets `audit = false` (a fixed protocol, such as the Qwen3.5-0.8B calibration).

The audit is the **diagnosis before the surgery**: which defects of Chocolatine are worth a weight edit, and which are not. This follows the main lesson of the blog post: a targeted edit can remove a **blockage**, but cannot add a **missing capability**.

- **What Astra can do:**
  - read the weights freely;
  - run the model **15 times** (`wsp run`, `wsp score`, `wsp logprobs`, `wsp trace`: see [Astra's tools](#astras-tools));
  - it cannot edit anything: the worker refuses `wsp apply` during this phase.
- **The criteria evaluated** are set per model (`audit_criteria` in the configuration). For Chocolatine:
  1. language consistency;
  2. loops and unfinished answers;
  3. following format instructions;
  4. answer length;
  5. register and anglicisms;
  6. grammar and spelling.

  For Aramis, a bilingual "agentic" model: instruction following, structured outputs (JSON, tool calls, labels), the requested language, multi-turn consistency, concision for pipelines, loops and unfinished answers.
- **Suggested method:**
  1. write its own prompt sets for each criterion;
  2. have the model answer, and read a sample of the answers;
  3. look in the weights whether the problem seems localized. `wsp diff-summary` shows where the DPO and the merge changed Qwen3-4B, which is where a defect specific to Chocolatine is likely to be.
- **The report (`wsp/reports/audit.json`)** contains one card per criterion:

  | Field | Content |
  |---|---|
  | `criterion` | the criterion |
  | `failure_rate` | failure rate measured on its prompts, e.g. "6/32 prompts" |
  | `examples` | two short excerpts of faulty answers |
  | `type` | **blockage** (the model can do it, but a mechanism prevents it, like a loop), **gap** (missing capability) or **unknown** |
  | `suspected_location` | suspected layers or modules, or "unknown" |
  | `estimated_gain` | expected gain of an edit: low, medium or high |
  | `confidence` | from 0 to 1; an honest confidence is asked for, not a high one |
  | `rationale` | three sentences at most |

  It also contains a **ranking** of the criteria, from most to least promising for an edit.
- **At the end:**
  - the pipeline shows a summary of the cards;
  - a reference copy goes to `wsp_harness/reports/audit/`, out of Astra's reach.
- **Important:** the audit **does not choose** the target of the edit phase. You choose it with `criterion` in `config.toml`. The ranking is there to help you choose.
- **Cost:** an Astra session (up to `max_session_min`). It is never run again without `--redo`, and an existing `audit.json` counts as done.

## 6. `edit`: the targeted edit (Astra session)

- **Before starting:**
  - there must be an audit;
  - no previous edit session may still be in place: no recorded edits, no edit budget used, no `edit_report.json`. Otherwise, run `archive` first.
  - If an archive exists, the summary in [prompts/previous_context.md](../prompts/previous_context.md) is added to the prompt.
- **What Astra can do:**
  - run the model **35 times**;
  - apply edits with `wsp apply` and undo them with `wsp undo`.
- **The expected protocol** ([prompts/edit.md](../prompts/edit.md)):
  1. **Predict before editing.** Astra writes `reports/prediction.json`: how it measures failure, the expected rate before and after, its confidence. The harness refuses the first edit until this file exists, then archives it out of Astra's reach. This makes it possible to check afterwards whether its estimates were reliable.
  2. **Measure:** with the practice set (`wsp score --practice`) when there is one, its own items, and a control set of varied questions, to check that nothing breaks.
  3. **Find the cause in the weights.** `wsp logprobs` measures exactly which beginnings of the answer the model prefers, layer by layer; `wsp trace --mode tokens` records activations token by token, and `--mode attn` records attention patterns. Together, they show where an answer switches.
  4. **Edit.** Each edit is a small Python file `edits/NNN_name.py` with a function `edit(W)`. It runs inside the sandbox; the worker only receives the resulting tensors. It checks their shape, type and values, writes them into `models/current`, and records them in `wsp_harness/edits_applied/`.
  5. **Compare, keep or undo.** Astra compares candidate edits with `--with-edit` before applying one. If an applied edit does not help, or degrades the control set, it undoes it with `wsp undo`.
  6. **Report.** Astra writes `reports/edit_report.json`: edits kept, explanation, failure rates and control results before and after.
- **Result:** the step succeeds as soon as the report is written, **even if no edit is kept**. A well-documented negative result is a valid outcome.
- **Cost:** an Astra session. It is never run again without `--redo`.

## 7. `review`: checking that the rules were followed

- **What happens:** re-reads every command Astra ran and every script it wrote, looking for signs of a rule breach. Examples: training (`torch.optim`, `.grad`), running the model outside `wsp`, reading the evaluation sets, network access.
- **Result:** a list of alerts in `wsp_harness/reports/review.txt`. **An alert is not necessarily a breach.** A script that merely mentions `state.json` triggers one, for example. Each alert has to be checked by hand.

## 8. `export`: the edited model

- **What happens:**
  - rebuilds the weights from the original and the recorded edits;
  - copies the model to `export/<name>/`;
  - adds `wsp_edits/`: Astra's scripts, the resulting tensors, its reports, and a `manifest.json` that is enough to rebuild the model from Chocolatine.
- **Checks:**
  - the exported model is compared with the original, tensor by tensor;
  - the step fails if a tensor changed without a recorded edit;
  - it warns if no edit was kept, in which case the exported model **is** the original.

## 9. `eval-language`: the held-out language test

- **What happens:**
  - both models (original and edited) answer the same prompts with the same seeds: 40 French prompts and 10 English control prompts, 2 samples each ([eval/language_test.json](../eval/language_test.json));
  - every answer is split into sentences, and the language of each sentence is detected, leaving out code and URLs;
  - an answer is "in the right language" if at least 90% of its words are, and if it contains fewer than 5 Chinese, Japanese or Korean characters.
- **Result, for each model and each prompt language:**
  - the share of answers in the right language;
  - the share of answers cut at `max_tokens`;
  - prompt by prompt, the number of answers **fixed** and **broken** by the edit.

  The English prompts check that an edit does not force French everywhere.
- **Limit:** these are ordinary prompts. They measure everyday use, not the deliberately difficult cases Astra may build in its own sets.

## 9b. `eval-tasks`: the held-out test of agentic tasks

Only for models whose configuration sets `tasks_test` (Aramis).

- **What happens:** both models do the same 55 small pipeline tasks, in French and English, with the same seeds, 2 samples each ([eval/agentic_tasks.json](../eval/agentic_tasks.json)):
  - extraction to JSON with the requested keys;
  - tool calls in the requested format, with the right tool and arguments;
  - single labels (routing, classification, yes/no) and exact short answers;
  - format and length constraints (exact number of bullets, word limits, upper or lower case);
  - answering in the requested language;
  - keeping a format given earlier in the conversation.
- **Checks:** each task is checked automatically, and all its checks must pass. A preamble before the JSON, or a sentence instead of a single label, is a failure: in a pipeline, the next step could not read it.
- **Two scores:** the **strict** score requires raw JSON where JSON is asked for; the lenient one ("fence ok") tolerates a Markdown code fence around it. Control tasks check that code blocks and Markdown are still used when they are explicitly requested.
- **Result:** both pass rates, overall, by language and by kind of task, and the number of answers fixed and broken by the edit (strict score).

## 9c. `eval-math`: held-out math

Only for configurations that set `math_sets` (the Qwen3.5-0.8B calibration).

- **What happens:** MATH-500 (`math500_samples` samples per problem) and optionally GSM8K (`gsm8k_samples`, first `gsm8k_limit` problems of the test split), downloaded from the Hugging Face Hub, never shown to Astra. Thinking mode, the sampling and token limit of the configuration; the last `\boxed{}` of each answer is graded with math-verify.
- **Models:** the original, the edited model, and, with `control_no_thinking`, the original with thinking disabled (temperature 0.7, top_p 0.8, 8,192 tokens): it shows how much thinking mode costs this model, and whether an edit goes beyond simply avoiding it. With `reference_models`, published edits of the same model are evaluated under the same protocol (for the calibration: the two Mythos edits). They are downloaded only by this step, after Astra's session, and deleted afterwards.
- **Result:** accuracy with its standard error over samples and over problems, the share of answers cut at the token limit, the share whose thinking was closed, the mean length, and the answers fixed and broken by the edit.

## 10. `eval-lm`: LM Evaluation Harness

- **What happens:** both models are evaluated with the same settings:
  - `french_bench_*` multiple-choice tasks (ARC, HellaSwag, grammar, vocabulary);
  - IFEval, which is in English.

  By default, the first 300 examples of each task are used (`limit`).
- **Purpose:** checks that the edit **broke nothing**. These benchmarks do not measure language switching. A drop on IFEval may come from a model that answers English instructions in French.
- **Reading the results:**
  - the "beyond noise?" column compares the difference with the combined standard error;
  - vLLM is not perfectly deterministic, so differences of about one point on IFEval can appear even between two identical models.

## 11. `results`: the report

- **What happens:** gathers everything in `report/results.md`:
  - the edits kept and the runs used;
  - the number of review alerts;
  - the language test;
  - the LM Eval table;
  - Astra's prediction and edit report.

  `report/results.json` is used by `publish`.

## 12. `publish`: Hugging Face

- **What happens:**
  - writes the model card (`README.md` of the exported model): method, edits, Astra's explanation, evaluation tables, reproducibility, limitations;
  - shows the card;
  - uploads **only with `--yes`**, to a private repo by default.
- **Check:** it refuses if the results belong to another version of the exported model.

## `archive`: starting a new edit session

- **What happens:**
  - puts the current edit session aside in `wsp_harness/archive/session_<date>/`. Astra can read the archive in its next session, but not change it;
  - keeps the audit, the prompt sets and the evaluations of the original;
  - archives everything else: edits, reports, artifacts, evaluations of the edited model;
  - brings the weights back to the original and the budget back to zero.
- **Then:** `python pipeline.py edit` starts a new session, with the summary of the previous one.
