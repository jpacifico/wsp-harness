# WSP-Harness

📝 [Article](https://huggingface.co/blog/jpacifico/fanning-the-sparks-of-weight-space-programming) | 🤗 Models: [math](https://huggingface.co/jpacifico/Astra6-WSP-Qwen3.5-0.8B), [French](https://huggingface.co/jpacifico/Astra62-WSP-DeepSeek-R1-Distill-Qwen-1.5B-French)

WSP-Harness lets an LLM agent edit the weights of a language model directly, to change one behaviour, without training or gradients: **weight-space programming** (WSP), as introduced by the MIT CSAIL study [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/). The agent (here a frontier LLM, GPT-6 Astra or GPT-6.2 Astra, run through the Codex CLI) reads the weights, runs the model under a fixed budget, writes Python edits of the weights, and keeps the ones that work. The harness gives it the tools to find *where* a behaviour is decided, runs the experiment end to end, enforces the budget and the forbidden edits, and evaluates the result on held-out data.

**Why a harness?** A coding agent could write its own instruments: load the model, hook its activations, compute attributions. Under a budget, every run of the model costs a pass, and an instrument written in a hurry can be wrong. The harness keeps every experiment comparable and verifiable: a budget counted by the machine, every edit recorded and rebuildable, and a held-out evaluation the agent is never given. On top of that frame, its analysis tools are tested once and suggest a method: find where a behaviour is decided, then test it causally. With them, the agent starts with tested methods and spends its passes on the problem rather than on building its own instruments.

The harness is meant for any language model and any behaviour that can be measured. You choose the model, the behaviour to change, practice data, held-out tests and a grader; nothing in the agent's tools is specific to one model or one task. Our first case is Qwen3.5-0.8B on competition math. We chose it because the MIT CSAIL study gives a published point of comparison. A second model and flaw followed (DeepSeek-R1-Distill-Qwen-1.5B answering in English to French prompts), then two experiments that teach instead of repairing. Other models, sizes and architectures come next (see [Roadmap](#roadmap)).

**New to the project?** Start with [docs/overview.md](docs/overview.md) ([en français](docs/overview.fr.md)): what weight-space programming is, what a pass is, how the harness works, the agent's tools and our results.

## Results so far

Every score is held-out: the test sets are never given to the agent, reading them is forbidden, and the automatic review flags any attempt. On math, the figures are for MATH-500 with thinking enabled, 2 samples per problem and answers of at most 16,384 tokens (the published studies use 32,768 tokens and 4 samples). Each setting was run once unless stated. The [article](docs/article/draft.md) gives the details, the agents' own scripts and the limits.

**Qwen3.5-0.8B on competition math**, the task of the MIT CSAIL study. The original model scores 8.5%.

| Agent's LLM and budget | MIT CSAIL study (published) | WSP-Harness | WSP-Harness, at the study's token limit |
|---|---|---|---|
| GPT-6 Astra, 10 passes | 12.3% | 33.3% | **35.7%** |
| GPT-6 Astra, 25 passes | 14.1% | 47.3% | **49.6%** |
| GPT-6 Astra, 50 passes | 48.1% | 57.2% | **57.6%** |
| GPT-6.2 Astra, 10 passes, earlier version of the harness | | 47.4% | 48.2% |
| GPT-6.2 Astra, 18 passes, earlier version of the harness | | 51.1% | 50.2% |

- **With the frontier LLM of the study (GPT-6 Astra)**, in the sessions run with the latest version of the harness, the edited model scores nearly three times higher with 10 passes, three and a half times higher with 25 and 9 points higher with 50, at the study's token limit. With 25 passes, half as many, it is at the level the study reaches with 50 (49.6% against 48.1%). With 10 passes, the agent reverses a "Wait" direction in the last MLP block. With 25, it gives one neuron a new job (3,070 weights), and the edit has no measurable cost with thinking disabled (47.8% against 46.0% for the original). With 50, it uses activation patching (`wsp patch`), drops the "Wait" repair and finds another one upstream, in an attention block. Earlier sessions of the same LLM, on earlier versions of the harness, scored 39.9%, 36.2% and 38.1% with 10, 25 and 50 passes (43.3%, 39.4% and 43.4% at the study's token limit).
- **One tool, with the LLM held fixed.** With GPT-6.2 Astra and 10 passes, the edited model scores 13.1% and 15.0% without `wsp branches`, and 32.2% and 42.0% with it. For reference, the published 10-pass edit by Claude Mythos 5.1 (Keyvan.ai) scores 30.9% under this protocol.
- **A cost the agent could not see.** The 10-pass edit of GPT-6.2 Astra (47.4%) drops the model with thinking disabled from 46.0% to 31.9% on MATH-500. Only the final evaluation, which runs every test in both modes, shows it.
- **A finer edit.** Continued for 8 passes with tools to build an edit that acts in one situation only, the same session replaced the input and output weights of one neuron (3,070 weights): 47.4% to 51.1% on MATH-500 and 60.1% to 67.4% on GSM8K, with no added cost elsewhere. The model keeps the cost of the 10-pass edit with thinking disabled.
- **Sessions vary.** Four identical 11-pass sessions scored 30.8%, 35.3%, 38.1% and 39.4% (a standard deviation of 3.8 points), and the two sessions with `wsp branches` above differ by 10 points.

**DeepSeek-R1-Distill-Qwen-1.5B answering in French**, a flaw for which no weight edit had been published. Three 10-pass sessions found a strong repair and rejected it themselves, because it cost accuracy. Continued for 8 passes, the third found out why and kept an edit of 27,641 weights. On 780 held-out prompts, the share of final answers in French goes from 26.7% to 74.6% on French general questions and from 67.6% to 77.1% on French math problems; English answers do not change, and accuracy on French math moves by −2.8 points (standard error 2.7). [Model](https://huggingface.co/jpacifico/Astra62-WSP-DeepSeek-R1-Distill-Qwen-1.5B-French).

**Teaching instead of repairing**, on Qwen3.5-0.8B with thinking disabled. Five facts the model did not know are recalled on new wordings (2% to 80%), but the model cannot use them in a multiple-choice or a two-step question: it is recall, not knowledge. An answer format was installed in 65% of the test answers, against the 80% required, at a cost of 16 points on IFEval.

Records: [calibration and first sessions](docs/results/2026-11-28-qwen35-math-calibration.md), [budget series](docs/results/2026-12-03-budget-series.md), [how the sessions spent their budget](docs/analysis/sessions-review.md), [design notes](docs/design/) and [model cards](docs/cards/).

## Contributions

The idea of weight-space programming, the task, the evaluation protocol, the budget in passes and the rules come from the MIT CSAIL study. The practice data with solutions and grader come from Keyvan.ai's setup. Direct logit attribution and counterfactual continuations are known interpretability techniques. What this project adds:

1. **Analysis tools designed for an agent under a budget.**
   - `wsp branches` turns direct logit attribution into a one-pass tool: where saved texts hesitate, between which words, and which blocks of the network decide.
   - **With the same LLM, task and budget,** sessions reached 13.1% and 15.0% without it, and 42.0% and 32.2% with it. That is two sessions on each side.
   - `wsp fork` tests what a saved answer would have become after a different choice.
   - `wsp detector` and `wsp footprint` serve an edit that acts in one situation only: the first finds a direction of the model's internal state that tells marked positions from all the others, and returns input weights for a neuron that reads it against a threshold; the second shows, word by word and without generating, where a candidate edit changes the model's predictions.
   - **Budget-saving features:** several candidate edits are scored in one pass, and answers already generated are reused.
   - The tools' descriptions teach a method (find where a behaviour is decided, then test it causally), with examples on unrelated problems. In the math sessions, two sentences of the agent's instructions may steer it (see [Roadmap](#roadmap)); the DeepSeek and teaching sessions ran with neutral instructions.
2. **An open harness, with the budget held by the machine and edits that can be rebuilt.** MIT CSAIL published the complete logs of its runs and its evaluation code, but not the harness of its math experiment: only its Codex configuration and the sandbox of another experiment.
   - Some rules are held by the machine: a GPU worker outside the agent's reach counts the passes, refuses forbidden edits and requires a written prediction before the first edit, and `check` tests the agent's sandbox before a session. The others (no training, no reading of the evaluation sets or of other experiments) are stated in the instructions and checked afterwards: an automatic review re-reads everything the agent ran and wrote. See [Rules for the agent](#rules-for-the-agent-and-how-they-are-enforced).
   - The exported model is rebuilt from the recorded edits and shipped with them, so anyone can rebuild it from the base model.
3. **A general and complete test bench.**
   - Any model and any measurable behaviour, with shared graders.
   - Paired evaluation with standard errors per problem, and reference models evaluated under the same protocol.
   - Every test is run with thinking enabled and with thinking disabled, plus general benchmarks: the frame sees side effects the agent does not.
   - A first form of model audit, an end-to-end pipeline and remote control.
4. **A way to develop tools.** A candidate tool is first checked offline on saved outputs, to see whether its signal points the right way, before any GPU time is spent. Two candidate tools failed this check and were never built.

**What the comparison with MIT CSAIL does and does not show.** GPT-6 Astra is the frontier LLM behind the agent of the MIT CSAIL study. In WSP-Harness, at the study's token limit, the edited model scores 35.7% against 12.3% with 10 passes, 49.6% against 14.1% with 25 and 57.6% against 48.1% with 50 (on IFEval it stays below the study, 56.2% against 62.3%). The two set-ups differ in more than the tools: in the study the agent wrote code that the study's harness ran, here the agent runs its own commands. So these figures compare two whole set-ups. Our sessions with and without `wsp branches` hold the LLM fixed, with two differences left: the tool's help named "Wait" as an example, and one of the two sessions without the tool had fewer tools. With 50 passes, an earlier session did not give a better model than with 10 (38.1%); `wsp patch` and two other options were designed after analysing it ([design note](docs/design/speed-and-exploration.md)), and each budget is a single session.

## How it works

Two parts:

- **The pipeline** ([pipeline.py](pipeline.py)) prepares the server, starts the agent session, checks what the agent did, exports the edited model and evaluates it. Each step is resumable and logged.
- **The harness** ([harness/](harness/)), installed on the server, is what the agent works with: its rules ([harness/AGENTS.md](harness/AGENTS.md)) and the `wsp` tool. Model runs and weight changes go through a GPU worker outside the agent's sandbox, which checks every request and counts the passes.

The agent's tools (`wsp -h` on the server; details in [docs/overview.md](docs/overview.md#6-the-agents-tools)):

| Command | What it does | Cost |
|---|---|---|
| `wsp list`, `stats`, `diff`, `diff-summary` | Read the weights: names, statistics, differences with the base or original model | free |
| `wsp run` | Generate answers to prompts | 1 pass |
| `wsp score` | Generate and grade answers; `--with-edit` tests one or several candidate edits without applying them, `--paired` compares them with the current model on the same problems. Answers already generated with the current weights are reused | 1 pass |
| `wsp logprobs` | Teacher-forced probabilities of candidate beginnings of an answer | 1 pass |
| `wsp trace` | Activations and attention on saved texts | 1 pass |
| `wsp branches` | Branch points of saved texts: which competing words were close, and which blocks pushed toward each (direct logit attribution) | 1 pass |
| `wsp fork` | Counterfactual continuations: insert a different choice at a point of a saved answer and let the model go on | 1 pass |
| `wsp detector` | Can the model's internal state tell marked positions from all the others? Returns a direction, how often it fires on held-out texts, and input weights for a neuron that reads it against a threshold (optional tool) | 1 pass |
| `wsp footprint` | Where a candidate edit changes the next-word predictions, word by word, on texts the agent chooses, without generating (optional tool) | 1 pass |
| `wsp patch` | Activation patching at a decision point: which blocks change the decision when they are given what they wrote at a reference point (optional tool, used in the three latest math sessions) | 1 pass |
| `wsp apply`, `undo` | Apply an edit script (a Python function `edit(W)`), or undo the last one | free |
| `wsp status` | Passes used and edits applied | free |

A pass is at most 512 generated answers or 1,024 teacher-forced texts, as in the MIT CSAIL study. Optional tools are switched on per configuration (`[harness] extra_tools`).

## Quick start

On a Linux machine with an A100 80 GB or H100 GPU (every session of the experiments ran on 80 GB; BF16 is required, so a T4 will not work):

```bash
bash install.sh                                              # once per machine
codex login --device-auth                                    # once per machine: sign in with ChatGPT
python pipeline.py --config configs/qwen35_math.toml all --detach   # every step not done yet, in the background
python pipeline.py --config configs/qwen35_math.toml status         # where we are
python pipeline.py --config configs/qwen35_math.toml log --follow   # live log of the running step
```

On Colab, open [colab_launcher.ipynb](colab_launcher.ipynb). It clones this repository onto the server, installs the dependencies and runs the same commands. The notebook holds no state: it can be reloaded or closed at any time. After a change, push it to GitHub and run the first cell again.

Each configuration sets `root`, the folder where its work goes (`/content/...` on Colab), so experiments never touch each other's files, state, budget or backups. Run one at a time: they share the GPU.

## Your own model and behaviour

One configuration file describes an experiment. To work on another model or another behaviour, you set:

- **The model:** any causal language model on Hugging Face, run with vLLM, or with Transformers for architectures vLLM does not support. Add its base model as the reference for `wsp diff`, and notes on its architecture for the agent.
- **The behaviour to change:** a criterion and a task prompt for the agent. [prompts/edit.md](prompts/edit.md) is the generic one, and [prompts/edit_math.md](prompts/edit_math.md) the math one.
- **Practice data, held-out tests and a grader.** The graders of [harness/_checks.py](harness/_checks.py) are shared by the agent's `wsp score` and the final evaluation. Besides math answers, they cover answer language, JSON and tool calls, labels, regular expressions, word limits and bullet lists.
- **The budget, the tools offered and the parts of the model that may not be edited.**

The [guide](docs/guide.md#5-designing-your-own-experiment) explains each field and the rules for a fair comparison.

**First trial on another model.** The harness was first built on Chocolatine-2-4B-Instruct, a French fine-tune of Qwen3-4B-Instruct (36 layers), to fix answers that switch out of French ([config.toml](config.toml)). The whole pipeline ran: audit, edit session, held-out language test and French benchmarks. No edit was kept. The defect turned out to be rare: 97.5% of held-out answers were already in the right language. This lesson motivates the audit on our [Roadmap](#roadmap): check that a defect is real and frequent before trying to repair it.

## Configurations

| File | Experiment |
|---|---|
| [config.toml](config.toml) | Chocolatine-2-4B-Instruct / language consistency: the first trial, with an audit session and a 35-run edit budget |
| [configs/qwen35_math.toml](configs/qwen35_math.toml) | Qwen3.5-0.8B / MATH, first session (extended tools, before `wsp branches`); also evaluates the reference models (original without thinking, Mythos edits, offline edit, random control, combined edits) with `eval-refs` |
| [configs/qwen35_math_basic.toml](configs/qwen35_math_basic.toml) | Control: basic tools only (no `score`, `logprobs`, `--with-edit`, `branches`, `fork`) |
| [configs/qwen35_math_branches.toml](configs/qwen35_math_branches.toml), `_r2` | The two sessions with `wsp branches`, with side-effect evaluations |
| [configs/qwen35_math_fork.toml](configs/qwen35_math_fork.toml) | Session with `wsp branches` and `wsp fork` |
| [configs/qwen35_math_branches_18.toml](configs/qwen35_math_branches_18.toml), `_18f` | Continuations of session 1 to 18 passes (without and with `wsp fork`) |
| [configs/qwen35_math_s1s3.toml](configs/qwen35_math_s1s3.toml) | Continuation of session 1 with session 3's edit imported (three sessions, 28 passes in all) |
| [configs/qwen35_math_p10.toml](configs/qwen35_math_p10.toml), `_p50b`, `_p10_astra6`, `_p25_astra6`, `_p50_astra6` | Budget series: independent sessions at 10, 25 and 50 passes, every pass used as at MIT CSAIL (`full_budget`); the `_astra6` sessions with GPT-6 Astra, the LLM of MIT CSAIL's agent ([journal](docs/results/2026-12-03-budget-series.md)) |
| [configs/qwen35_math_p50.toml](configs/qwen35_math_p50.toml) | The same at 50 passes with the agent free to stop (it stopped after 27) |
| [configs/qwen35_math_p50_astra6_tools.toml](configs/qwen35_math_p50_astra6_tools.toml) | GPT-6 Astra, 50 passes, with `wsp detector`, `wsp footprint` and three kinds of information added to the agent's comparisons (38.1% on MATH-500) |
| [configs/qwen35_math_p50_astra6_p123.toml](configs/qwen35_math_p50_astra6_p123.toml), `_p10_astra6_p123`, `_p25_astra6_p123` | The same with the three options of the [design note](docs/design/speed-and-exploration.md) switched on: rates per position in `wsp detector`, the size of each test next to the largest one, and `wsp patch` (57.2% on MATH-500 with 50 passes, 33.3% with 10) |
| [configs/qwen35_math_g1_astra6.toml](configs/qwen35_math_g1_astra6.toml) | Multi-Start: 4 independent sessions of 11 passes, then a selection on practice problems no session has seen (49 passes in all; 30.8% to 39.4%, 39.4% selected; [design note](docs/design/decision-guardrails.md)) |
| [configs/qwen35_math_units.toml](configs/qwen35_math_units.toml) | No agent: one neuron given a new job on top of the 10-pass edit of GPT-6 Astra, built outside any session, to check that this form of edit works ([design note](docs/design/selectivity-tools.md)) |
| [configs/qwen35_math_p10_astra6_18s.toml](configs/qwen35_math_p10_astra6_18s.toml), [qwen35_math_p10_18s.toml](configs/qwen35_math_p10_18s.toml) | Continuations of a 10-pass session for 8 passes with `wsp detector` and `wsp footprint`, no goal given: GPT-6 Astra kept nothing; GPT-6.2 Astra replaced the weights of one neuron (51.1%, the published math model) |
| [configs/deepseek15_fr.toml](configs/deepseek15_fr.toml), `_tools`, `_tools2` | A second model and flaw: DeepSeek-R1-Distill-Qwen-1.5B answering in English to French prompts. A scripted measurement first (step `probe`), then three 10-pass sessions with neutral instructions and more tools each time; each rejected its own repair ([design note](docs/design/deepseek-language-audit.md)) |
| [configs/deepseek15_fr_tools2_18s.toml](configs/deepseek15_fr_tools2_18s.toml), `_18s_lmeval` | The third session continued for 8 passes: the published French model; and its evaluation on general benchmarks |
| [configs/qwen35_format.toml](configs/qwen35_format.toml), [qwen35_facts.toml](configs/qwen35_facts.toml) | "Repair or teach?", on Qwen3.5-0.8B with thinking disabled and neutral instructions: install an answer format (65% of the test answers, 80% required), and five facts the model did not know (the published facts model) ([design note](docs/design/teach-experiments.md)) |
| [configs/fr_gap_think_qwen35_2b_p50.toml](configs/fr_gap_think_qwen35_2b_p50.toml), `_s2`, `_s3`, `_s3b`, `_s4` | Qwen3.5-2B in thinking mode, GPT-6.3 Astra, four sessions of 50 passes in one folder; the second one's edit is the [published model](https://huggingface.co/jpacifico/Qwen3.5-2B-WSP-Astra63-Efficient). Measurements with no agent before them (`fr_gap_qwen35_2b`, `fr_gap_stage_a_qwen35_2b`, ...), the data builders and Luth-2's evaluation in [the experiment note](docs/results/2026-12-12-qwen35-2b-thinking.md) |

A session can start from another one: `continue_session` adds passes to a finished session, `rewind` cuts a session back to an earlier point, `import_edits` applies the kept edits of another session (and gives the agent the list of the practice problems that session used), and `restore_from` starts from another experiment's backup.

## Steps

[docs/phases.md](docs/phases.md) explains each step and how to read its result ([version française](docs/phases.fr.md)).

| Step | What it does |
|---|---|
| `check` | GPU, BF16 and a GPU compute test, Codex installed and logged in, Codex sandbox working |
| `download` | Target and reference models (skipped if already there) |
| `setup` | Installs the harness and the practice data; safe to run again, it never resets the state |
| `smoke` | Quick test of the model and of every tool |
| `probe` | Scripted measurements on held-out prompts, with no agent: how often a behaviour occurs on the original model, and the same on the edited model once it is exported (if configured) |
| `audit` | Agent session: scores each criterion and says whether a weight edit could help (skipped when the target is given) |
| `edit` | Agent session: edits the weights toward the target, within the budget |
| `review` | Re-reads the agent's commands and scripts, looking for rule breaches |
| `recurse` | With `[recursion]`: the model as its own agent over several sessions, each followed by a gate on reserved practice problems; replaces `edit` and `review` |
| `attempts`, `select`, `eval-attempts`, `deepen` | With `[attempts]`: the budget split into independent sessions, the best one chosen on reserved practice problems, the short held-out evaluation of each, and optionally more passes for the selected one |
| `export` | Rebuilds the edited model, copies it with its edits, compares it with the original |
| `eval-language`, `eval-tasks` | Held-out language and agentic-task tests, for a target that is not math |
| `eval-math` | Held-out MATH-500, GSM8K and IFEval with thinking enabled, for the original, the edited model and reference models; the same with thinking disabled when the configuration asks for it |
| `eval-refs` | The same, for the original and the reference models only |
| `eval-long` | MATH-500 again at 32,768 tokens, the token limit of the published studies |
| `fork-check` | Offline check of `wsp fork` on saved answers |
| `rewind`, `import-edits` | Cut a session back to an earlier point; apply the edits of another session |
| `eval-lm` | LM Evaluation Harness (ARC, HellaSwag, WinoGrande, MMLU), original vs edited |
| `results` | Writes `report/results.md` |
| `publish` | Writes the model card; uploads to Hugging Face only with `--yes` |
| `archive` | Puts an edit session aside to start a new one from the original weights |

Other commands: `status`, `log [--follow] [--lines N]`, `backup`, `restore`, `collect --to DIR`.

- `all` runs every step not done yet and stops at the first failure; run it again after the fix.
- `audit` and `edit` cost agent sessions, so they never run again without `--redo`.
- Only one step runs at a time.

## Reports and remote control

Section 6 of the launcher sends the reports of an experiment (the agent's notes, scripts and runs, evaluations, results, logs; never the weights) to a private reports repository of your own (ours is `jpacifico/wsp-harness-runs`). On the Mac, `./sync_runs.sh` brings them into `runs/`, a clone ignored by this repo. The reports never go back to the server, where the agent could read them.

Section 7 starts the controller ([remote.py](remote.py)) on the server. Every minute it runs the commands queued in the reports repo (`control/queue/`), one at a time, and sends back the reports, the pipeline status and its log. From the Mac:

```bash
./remote.sh run configs/qwen35_math_fork.toml check download setup smoke   # queue a command
./remote.sh status                                                         # what the server reported
```

The controller accepts only pipeline steps, `status`, `backup` and `restore`, with `--live` and `--redo`: no shell command, and no `publish --yes`. It updates the code when idle. A small supervisor starts it again whenever it stops (at once after a code update, after 30 s to 10 min after a failure), so the server stays reachable without rerunning the notebook.

## Rules for the agent and how they are enforced

Two kinds of rules, kept apart on purpose ([architecture](docs/architecture.md#5-which-rules-are-enforced-and-how)).

**Enforced by the machine**, whatever the agent does:

- **Where it can write.** The agent works in the Codex sandbox (`workspace-write`): it can read everything but write only to its workspace, `wsp/`, and it has no network access (off by default in this mode; the harness does not turn it on). `check` verifies that the write limits work on the machine.
- **What runs outside the sandbox.** Model runs and weight changes go through the GPU worker, which checks every request and keeps the budget. The agent's edit code runs inside the sandbox; the worker only receives the resulting tensors.
- **Prediction first.** The first edit is refused until the agent has written its prediction, which is then archived out of its reach.
- **No secrets.** Deploy keys and tokens are kept out of the environment of every process the agent can reach.

**Stated in the instructions and checked afterwards**, because the sandbox cannot prevent them (it can read the disk, and training code runs like any other code):

- **No training**, no reading of the evaluation sets, of this code or of other experiments' folders: stated in [harness/AGENTS.md](harness/AGENTS.md). After the session, `review` re-reads every command the agent ran and every script it wrote, and flags training code, reads of evaluation data, attempts to bypass the worker and network calls; each alert is checked by hand.
- **Held-out data.** The evaluation sets are never given to the agent, and its practice data comes from disjoint sources (for math, the train splits of MATH, without the MATH-500 problems, and GSM8K). That the agent did not look for them is what `review` checks.

## Where things are

Under each configuration's `root`:

| Folder | Content |
|---|---|
| `pipeline/` | State of the steps (`state.json`) and logs |
| `wsp/` | The agent's workspace: prompts, runs, artifacts, edits, notes and reports |
| `wsp_harness/` | The harness: `wsp` tool, worker, budget, weights, applied edits, session logs |
| `eval_results/` | Evaluation outputs |
| `export/` | The edited model, with `wsp_edits/` (the agent's scripts, resulting tensors, `manifest.json`) |
| `report/` | `results.md` and `results.json` |

Backups (everything except the full weights and very large traces) go to `backup_dir` after each agent session and each evaluation. After a crash: `restore`, then `download setup` (which rebuilds the weights).

## Files

| File | Role |
|---|---|
| `pipeline.py` | Command line: steps, state, lock, logs |
| `steps_setup.py`, `steps_probe.py`, `steps_agent.py`, `steps_attempts.py`, `steps_eval.py` | The steps |
| `common.py` | Configuration, paths, logging, backups |
| `config.toml`, `configs/` | Settings, one file per experiment |
| `agent_loop.py` | A minimal agent runner for a locally served model: one shell command per reply, in the Codex sandbox |
| `harness/` | `wsp.py` (the agent's tool and the worker), `_gen.py` / `_gen_hf.py` (generation with vLLM / transformers), `_trace.py`, `_logprobs.py`, `_branches.py`, `_fork.py`, `_detector.py`, `_footprint.py`, `_patch.py`, `_checks.py` (graders shared with the evaluation), `practice/`, `ordinary/` (ordinary prompts for `wsp footprint`), `AGENTS.md` and `AGENTS_neutral.md` (the agent's rules) |
| `prompts/` | The agent's task prompts: audit, edit, continuation, summary of an earlier session |
| `eval/` | Held-out language and agentic-task tests; the held-out sets of the `probe` step (`probes/`); saved forks for `fork-check` |
| `tools/` | Builders of the practice and held-out sets; offline analyses, reference-model builders and the article's figures (`tools/analysis/`) |
| `docs/` | Overview, steps, results, session review, design notes, model cards, article draft |
| `colab_launcher.ipynb` | Launcher for Colab |
| `remote.py`, `remote.sh`, `sync_runs.sh` | Remote control and report sync |

## Roadmap

So far, weight-space programming has mostly been used to repair: to remove an obstacle that hid an ability the model already had. The aim of this project, in the medium and long term, is to go further: to teach a model what it does not know, and to improve models, without training.

**Where the project is going**

- **Teaching beyond recall.** Two first experiments are done on Qwen3.5-0.8B ([design note](docs/design/teach-experiments.md)). An answer format was installed in 65% of the test answers, against the 80% required. Five facts the model did not know are now recalled on new wordings (2% to 80%), but the model cannot use them in a multiple-choice or a two-step question. Next: more facts, longer answers, and facts the model can use. The rule stays the same: the change is built from the network's own quantities, never fitted to the desired answers.
- **Improving small models.** Specialising a small model finely, to make it very good in its speciality, or simply improving the performance of a small general-purpose model. Small models in French are of particular interest: a model that is very good in a given language, without giving up any of its reasoning ability. A first example is DeepSeek-R1-Distill-Qwen-1.5B, which now gives its final answer in French on French prompts far more often (26.7% to 74.6% on general questions) with no measurable loss of accuracy ([model](https://huggingface.co/jpacifico/Astra62-WSP-DeepSeek-R1-Distill-Qwen-1.5B-French), [design note](docs/design/deepseek-language-audit.md)).
- **More models and more agents.** Other architectures and sizes, and agents built on other frontier LLMs, to check that what works on these two models carries over. Benchmarks such as OpenWSP (152 weight-space programming tasks) give a way to test the approach at scale.

**Checks still to run**

- **Neutral instructions on the math task.** Two sentences of the agent's instructions point at the math problem itself: the model description says that the answers that finish are mostly correct, and the `wsp fork` section cites an answer "already within reach" that the model does not deliver. The tools' code holds nothing specific to the task. A planned session uses the same agent and budget with these hints removed, to separate what the tools bring from what their descriptions suggest ([journal](docs/results/2026-12-03-budget-series.md#do-the-tools-or-the-instructions-point-the-agent-at-this-problem)). The DeepSeek and teaching sessions already ran with neutral instructions (`harness/AGENTS_neutral.md`).
- **The selectivity tools from the start.** The 10-pass session of GPT-6.2 Astra reached 47.4% on MATH-500 with thinking, but its edit dropped the model with thinking disabled from 46.0% to 31.9%. The tools that build an edit acting in one situation only (`wsp detector`, `wsp footprint`) were then given to a continuation of that session, which inherits the cost. Since then, the three GPT-6 Astra sessions of the budget series (10, 25 and 50 passes) had these tools from the original model. Only the 25-pass agent pointed `wsp footprint` at texts written with thinking disabled, and only its edit has no measurable cost in that mode; the 10- and 50-pass edits cost 4 to 5 points. Having the tools is not enough. Still open: whether measuring the other mode within the budget (below) leads agents to avoid the cost ([design note](docs/design/selectivity-tools.md)).
- **Speed against exploration.** With 50 passes, a first GPT-6 Astra session in WSP-Harness kept the same kind of repair as with 10 (38.1% on MATH-500, 43.4% at 32,768 tokens, against 48.1% in the MIT CSAIL study). Three options answer what the session's own files show: rates per position in `wsp detector`, the size of each test next to the largest one, and activation patching (`wsp patch`). They are off by default. With them, three GPT-6 Astra sessions score 33.3% (10 passes), 47.3% (25) and 57.2% (50) on MATH-500, and 35.7%, 49.6% and 57.6% at 32,768 tokens. Still to run: a check on another problem ([design note](docs/design/speed-and-exploration.md), [configuration](configs/qwen35_math_p50_astra6_p123.toml)).

**Tooling**

- **A model audit.** Before any edit, find which defects of a model are worth repairing by weight edits. Each candidate defect is checked on four points: it is frequent and measurable on enough examples; the ability exists elsewhere in the model (another mode, the base model, another language); it is decided at identifiable points; and changing those decisions changes the outcome. Design draft: [docs/design/audit.md](docs/design/audit.md). Two first forms exist: the `audit` step, an agent session that rates each criterion without editing, and the `probe` step, a scripted measurement with thresholds written in advance, used for DeepSeek before any session.
- **A side-effect panel for the agent.** The agent validates its edit on the behaviour it repairs, in the mode it repairs it in. `wsp footprint` is a first part of the answer: without generating anything, it compares the model's predictions with and without a candidate edit, word by word, on texts the agent chooses, including ordinary prompts answered by the original model in each mode. A second part was added on 2026-12-12: an item of `wsp score` can name its chat template options (for example `{"enable_thinking": false}`), so that a session can measure, within its budget, the accuracy of generated answers in the model's other mode; and a paired comparison says what the edit does to the answers the current weights already got right. Not built yet: the same check on a few unrelated tasks.
- **Other GPU providers.** Most sessions ran on Colab Pro+, which caps a session at 24 hours. The pipeline itself is not tied to Colab: each configuration sets its own `root`, and only the launcher notebook and the defaults of `remote.py` assume `/content`. Agent sessions also ran on virtual machines with an H100 at Lambda: a 50-pass session of the budget series, and the second and third sessions on Qwen3.5-2B ([tools/lambda_setup.sh](tools/lambda_setup.sh), [guide](docs/guide.md#on-lambda)). A RunPod pod runs the steps without an agent ([tools/runpod_setup.sh](tools/runpod_setup.sh)), but not agent sessions: a pod is an unprivileged Docker container, which forbids the Linux user namespaces the Codex sandbox needs ([guide](docs/guide.md#1-what-you-need)). Still missing: a ready-to-use launcher or container image, and storage that survives the machine (models, backups, conversation).

## Documentation

- [Overview](docs/overview.md) ([en français](docs/overview.fr.md)): weight-space programming, passes, the harness, the agent's tools and the results, for a first read.
- [Guide](docs/guide.md): a first experiment step by step, reading the results, designing your own experiment, and what to do when something goes wrong.
- [Architecture](docs/architecture.md): how the harness is built: the pipeline, the agent in its sandbox and the GPU worker; the life of a `wsp` command; where the tools are; how edits are checked; which rules are enforced and how.
- [Steps](docs/phases.md) ([en français](docs/phases.fr.md)): each pipeline step and how to read its result.
- [Results record](docs/results/2026-11-28-qwen35-math-calibration.md): the first experiments on Qwen3.5-0.8B / MATH-500, with controls, replications and side effects.
- [Budget series](docs/results/2026-12-03-budget-series.md): the sessions at 10, 25 and 50 passes, how each used the harness, and what in the instructions may steer the agent.
- [Design notes](docs/design/): Multi-Start and guardrails, the selectivity tools (one neuron given a new job), speed against exploration, the DeepSeek language experiment, the teaching experiments, the model audit.
- [Session review](docs/analysis/sessions-review.md): how each agent session spent its budget.
- [What is left to repair](docs/analysis/remaining-failures.md): the failures of the edited models; the edits remove the word the loops went through, and the remaining loops run on other words.
- [Article: Fanning the Sparks of Weight-Space Programming](https://huggingface.co/blog/jpacifico/fanning-the-sparks-of-weight-space-programming) on Hugging Face: the results, for a general audience ([source](docs/article/draft.md), [French working translation](docs/article/draft.fr.md)).
- Edited models, each with its edit scripts and its card ([docs/cards/](docs/cards/)): [Qwen3.5-0.8B, math](https://huggingface.co/jpacifico/Astra6-WSP-Qwen3.5-0.8B) (57.2% on MATH-500, 50 passes) and [DeepSeek-R1-Distill-Qwen-1.5B, French](https://huggingface.co/jpacifico/Astra62-WSP-DeepSeek-R1-Distill-Qwen-1.5B-French). The edit that teaches five facts is not published as a model; its card is in [docs/cards/](docs/cards/astra62_wsp_qwen35_facts.md).

## Built on

- The task and protocol of *Sparks of Weight-Space Programming* (R. Takehi, J. Teoh, A. Zhang, O. Khattab, [MIT CSAIL](https://rikiyat.github.io/blog/weight-space-programming/), November 2026).
- The Claude Mythos 5.1 edits and report of K. Hardani ([Keyvan.ai](https://doi.org/10.5281/zenodo.24036187), November 2026), evaluated here as reference models.
- [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) (Qwen Team) and [DeepSeek-R1-Distill-Qwen-1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B) (DeepSeek), the models being edited.
- MATH (Hendrycks et al., 2021) and its MATH-500 subset (Lightman et al., 2023); GSM8K (Cobbe et al., 2021); IFEval (Zhou et al., 2023); MGSM (Shi et al., 2022).
- [Codex CLI](https://github.com/openai/codex) to run the agent, [vLLM](https://github.com/vllm-project/vllm) and [Transformers](https://github.com/huggingface/transformers) to run the model.

## Citation

```bibtex
@software{pacifico2026wspharness,
  author = {Pacifico, Jonathan},
  title  = {{WSP-Harness}: an open harness for weight-space programming},
  year   = {2026},
  url    = {https://github.com/jpacifico/wsp-harness}
}
```

## Author, contact and license

Created by **Jonathan Pacifico**.
[Questions and issues](https://github.com/jpacifico/wsp-harness/issues) · [MIT license](LICENSE).
