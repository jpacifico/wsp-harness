# WSP-Harness

📝 [Article](https://huggingface.co/blog/jpacifico/fanning-the-sparks-of-weight-space-programming) | 🤗 [Model](https://huggingface.co/jpacifico/Astra62-WSP-Qwen3.5-0.8B)

WSP-Harness lets an LLM agent edit the weights of a language model directly, to change one behaviour, without training or gradients: **weight-space programming** (WSP), as introduced by the MIT CSAIL study [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/). The agent (here GPT-6.2 Astra, through the Codex CLI) reads the weights, runs the model under a fixed budget, writes Python edits of the weights, and keeps the ones that work. The harness gives it the tools to find *where* a behaviour is decided, runs the experiment end to end, enforces the rules and evaluates the result on held-out data.

**Why a harness?** A coding agent could write its own instruments: load the model, hook its activations, compute attributions. Under a budget, every run of the model costs a pass, and an instrument written in a hurry can be wrong. The harness keeps every experiment comparable and verifiable: a counted budget, rules that hold, every edit recorded and rebuildable, and held-out evaluation the agent never sees. On top of that frame, its analysis tools are tested once and suggest a method: find where a behaviour is decided, then test it causally. With them, the agent starts with tested methods and spends its passes on the problem rather than on building its own instruments.

The harness is meant for any language model and any behaviour that can be measured. You choose the model, the behaviour to change, practice data, held-out tests and a grader; nothing in the agent's tools is specific to one model or one task. Our first validated case is Qwen3.5-0.8B on competition math. We chose it because the MIT CSAIL study gives a published point of comparison. Other models, sizes and architectures come next (see [Roadmap](#roadmap)).

**New to the project?** Start with [docs/overview.md](docs/overview.md) ([en français](docs/overview.fr.md)): what weight-space programming is, what a pass is, how the harness works, the agent's tools and our results.

## Results so far

First validated case: Qwen3.5-0.8B in thinking mode on competition math, the task of the MIT CSAIL study. Accuracy on MATH-500 (500 held-out problems never shown to the agent, 2 samples each, answers of at most 16,384 tokens, one NVIDIA A100 80 GB). Every agent session has a budget of 10 passes, as in the study.

| Qwen3.5-0.8B | MATH-500 |
|---|---|
| Original | 8.5% |
| Edited by GPT-6 Astra, 10 passes (MIT CSAIL, their protocol) | 12.3% |
| Edited by GPT-6.2 Astra, 10 passes, basic tools only | 15.0% |
| Edited by Claude Mythos 5.1, 10 passes (Keyvan.ai edit, evaluated under our protocol) | 30.9% |
| **Edited by GPT-6.2 Astra + WSP-Harness, 10 passes** | **up to 42.0%** |

The difference comes from a tool that locates the decision behind a failure: `wsp branches`, which shows which words and which blocks of the network decide a branch point. With the same agent, task and budget, the model edited without it reached 13.1% and 15.0% (two sessions); with it, up to 42.0%. Full record of every experiment, with controls, replications and side effects: [docs/results/2026-11-28-qwen35-math-calibration.md](docs/results/2026-11-28-qwen35-math-calibration.md). How the sessions spent their budget: [docs/analysis/sessions-review.md](docs/analysis/sessions-review.md).

## Contributions

The idea of weight-space programming, the task, the evaluation protocol, the budget in passes and the rules come from the MIT CSAIL study. The practice data with solutions and grader come from Keyvan.ai's setup. Direct logit attribution and counterfactual continuations are known interpretability techniques. What this project adds:

1. **Analysis tools designed for an agent under a budget.**
   - `wsp branches` turns direct logit attribution into a one-pass tool: where saved texts hesitate, between which words, and which blocks of the network decide.
   - **With the same agent, task and budget,** sessions reached 13.1% and 15.0% without it, and 42.0% and 32.2% with it. That is two sessions on each side.
   - `wsp fork` tests what a saved answer would have become after a different choice.
   - **Budget-saving features:** several candidate edits are scored in one pass, and answers already generated are reused.
   - The tools' descriptions teach a method (find where a behaviour is decided, then test it causally) without hinting at any solution.
2. **An open harness, with rules held by the machine and edits that can be rebuilt.** MIT CSAIL published the complete logs of its runs and its evaluation code, but not the harness of its math experiment: only its Codex configuration and the sandbox of another experiment.
   - The rules are held by the machine: the agent's sandbox is checked on every server, and a GPU worker outside its reach counts the passes and refuses forbidden edits. A written prediction is required before the first edit, and an automatic review re-reads everything the agent ran and wrote.
   - The exported model is rebuilt from the recorded edits and shipped with them, so anyone can rebuild it from the base model.
3. **A general and complete test bench.**
   - Any model and any measurable behaviour, with shared graders.
   - Paired evaluation with standard errors per problem, and reference models evaluated under the same protocol.
   - A first form of model audit, an end-to-end pipeline and remote control.
4. **A way to develop tools.** A candidate tool is first checked offline on saved outputs, to see whether its signal points the right way, before any GPU time is spent. Two candidate tools failed this check and were never built.

**What the comparison with MIT CSAIL does and does not show.** Our sessions use GPT-6.2 Astra; MIT CSAIL's used GPT-6 Astra. The evidence that the harness matters comes from our own sessions with and without the tools, with the same agent. The gap between MIT CSAIL's 12.3% and our 42.0% mixes the effect of the harness with that of the agent model. A 10-pass session with GPT-6 Astra in our harness is planned to separate the two.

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
| `wsp apply`, `undo` | Apply an edit script (a Python function `edit(W)`), or undo the last one | free |

A pass is at most 512 generated answers or 1,024 teacher-forced texts, as in the MIT CSAIL study.

## Quick start

On a Linux machine with an A100 or L4 GPU (BF16 is required, so a T4 will not work):

```bash
bash install.sh                                              # once per machine
codex login --device-auth                                    # once per machine: sign in with ChatGPT
python pipeline.py --config configs/qwen35_math.toml all --detach   # every step not done yet, in the background
python pipeline.py --config configs/qwen35_math.toml status         # where we are
python pipeline.py --config configs/qwen35_math.toml log --follow   # live log of the running step
```

On Colab, open [colab_launcher.ipynb](colab_launcher.ipynb). It gets the code onto the server from this private repo (with a read-only deploy key, asked once per kernel), installs the dependencies and runs the same commands. The notebook holds no state: it can be reloaded or closed at any time. After a change, push it to GitHub and run the first cell again.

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
| [configs/qwen35_math_branches.toml](configs/qwen35_math_branches.toml), `_r2`, `_r3` | Sessions with `wsp branches` (session 1 and replications), with side-effect evaluations |
| [configs/qwen35_math_fork.toml](configs/qwen35_math_fork.toml) | Session with `wsp branches` and `wsp fork` |
| [configs/qwen35_math_branches_18.toml](configs/qwen35_math_branches_18.toml), `_18f` | Continuations of session 1 to 18 passes (without and with `wsp fork`) |
| [configs/qwen35_math_s1s3.toml](configs/qwen35_math_s1s3.toml) | Continuation of session 1 with session 3's edit imported (three sessions, 28 passes in all) |
| [configs/qwen35_math_p10.toml](configs/qwen35_math_p10.toml), `_p25`, `_p50b`, `_p10_astra6`, `_p25_astra6`, `_p50_astra6` | Budget series: independent sessions at 10, 25 and 50 passes with the current harness, every pass used as at MIT CSAIL (`full_budget`); the `_astra6` sessions with GPT-6 Astra, MIT CSAIL's agent model ([journal](docs/results/2026-12-03-budget-series.md)) |
| [configs/qwen35_math_p50.toml](configs/qwen35_math_p50.toml) | The same at 50 passes with the agent free to stop (it stopped after 27) |
| [configs/qwen35_math_g1_astra6.toml](configs/qwen35_math_g1_astra6.toml), `_g1i_astra6` (the same with the optional information of `[harness] guardrails` switched on) | Planned. Multi-Start: the 50 passes of `_p50_astra6` split into 4 independent sessions of 11 passes, then a selection on practice problems no session has seen ([design note](docs/design/decision-guardrails.md)) |
| [configs/qwen35_format.toml](configs/qwen35_format.toml) | Planned. "Repair or teach?": install an answer format in Qwen3.5-0.8B with thinking disabled, with neutral instructions; a preliminary measurement first, then a 10-pass session ([design note](docs/design/teach-experiments.md)) |
| [configs/deepseek15_fr.toml](configs/deepseek15_fr.toml) | Planned. A second model and defect: DeepSeek-R1-Distill-Qwen-1.5B answering in another language than the question's; the scripted measurement that comes before any session ([design note](docs/design/deepseek-language-audit.md)) |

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
| `attempts`, `select`, `eval-attempts` | With `[attempts]`: the budget split into independent sessions, the best one chosen on reserved practice problems, and the short held-out evaluation of each |
| `export` | Rebuilds the edited model, copies it with its edits, compares it with the original |
| `eval-language`, `eval-tasks` | Held-out language and agentic-task tests, for a target that is not math |
| `eval-math` | Held-out math (MATH-500, GSM8K) in thinking mode, edited model and reference models |
| `eval-refs` | The same, for the original and the reference models only |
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

Section 6 of the launcher sends the reports of an experiment (the agent's notes, scripts and runs, evaluations, results, logs; never the weights) to the private repo `jpacifico/wsp-harness-runs`. On the Mac, `./sync_runs.sh` brings them into `runs/`, a clone ignored by this repo. The reports never go back to the server, where the agent could read them.

Section 7 starts the controller ([remote.py](remote.py)) on the server. Every minute it runs the commands queued in the reports repo (`control/queue/`), one at a time, and sends back the reports, the pipeline status and its log. From the Mac:

```bash
./remote.sh run configs/qwen35_math_fork.toml check download setup smoke   # queue a command
./remote.sh status                                                         # what the server reported
```

The controller accepts only pipeline steps, `status`, `backup` and `restore`, with `--live` and `--redo`: no shell command, and no `publish --yes`. It updates the code when idle. A small supervisor starts it again whenever it stops (at once after a code update, after 30 s to 10 min after a failure), so the server stays reachable without rerunning the notebook.

## Rules for the agent and how they are enforced

- **Where it can write.** The agent works in the Codex sandbox (`workspace-write`): it can read everything but write only to its workspace, `wsp/`. `check` verifies that the sandbox works on the machine.
- **What runs outside the sandbox.** Model runs and weight changes go through the GPU worker, which checks every request and keeps the budget. The agent's edit code runs inside the sandbox; the worker only receives the resulting tensors.
- **Prediction first.** The first edit is refused until the agent has written its prediction, which is then archived out of its reach.
- **What the sandbox cannot enforce.** No training, no reading of the evaluation sets, of this code or of other experiments' folders, no internet: stated in [harness/AGENTS.md](harness/AGENTS.md) and checked by `review`.
- **Held-out data.** The evaluation sets are never given to the agent. Its practice data comes from disjoint sources (for math, the train splits of MATH, without the MATH-500 problems, and GSM8K).
- **No secrets.** Deploy keys and tokens are kept out of the environment of every process the agent can reach.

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
| `steps_setup.py`, `steps_agent.py`, `steps_eval.py` | The steps |
| `common.py` | Configuration, paths, logging, backups |
| `config.toml`, `configs/` | Settings, one file per experiment |
| `harness/` | `wsp.py` (the agent's tool and the worker), `_gen.py` / `_gen_hf.py` (generation with vLLM / transformers), `_trace.py`, `_logprobs.py`, `_branches.py`, `_fork.py`, `_checks.py` (graders shared with the evaluation), `practice/`, `AGENTS.md` (the agent's rules) |
| `prompts/` | The agent's task prompts: audit, edit, continuation, summary of an earlier session |
| `eval/` | Held-out language and agentic-task tests; saved forks for `fork-check` |
| `tools/` | Practice-set builder; offline analyses and reference-model builders (`tools/analysis/`) |
| `docs/` | Overview, steps, results, session review, design notes, article draft |
| `colab_launcher.ipynb` | Launcher for Colab |
| `remote.py`, `remote.sh`, `sync_runs.sh` | Remote control and report sync |

## Roadmap

- **More models.** Other Qwen models, then other architectures and sizes, to check that what works on Qwen3.5-0.8B carries over. First candidate: DeepSeek-R1-Distill-Qwen-1.5B, which tends to answer in English or Chinese when asked in French. Another model, another architecture and another defect, measured before any session ([design note](docs/design/deepseek-language-audit.md)).
- **A model audit.** Before any edit, find which defects of a model are worth repairing by weight edits. Each candidate defect is checked on four points: it is frequent and measurable on enough examples; the ability exists elsewhere in the model (another mode, the base model, another language); it is decided at identifiable points; and changing those decisions changes the outcome. Design draft: [docs/design/audit.md](docs/design/audit.md). Today's `audit` step is a first form of it: an agent session that rates each criterion without editing.
- **Repair or teach?** So far, weight-space programming has removed defects: the edited Qwen3.5-0.8B could already solve these problems (46.0% with thinking disabled), and the edits stop it from looping. A planned experiment tests the boundary. The agent is asked to install something new but small and measurable, for example:
  - an imposed answer format;
  - a handful of invented facts.

  The test is whether the change holds on held-out phrasings and leaves the rest of the model unchanged. New skills, as opposed to new rules or facts, are not expected to be within reach of a few dozen passes without training. Both experiments are planned, the format first ([design note](docs/design/teach-experiments.md)).
- **A side-effect panel for the agent.** Today the agent validates its edit only on the behaviour it repairs, in the mode it repairs it in. A planned tool would let it measure, within its budget, what the edit does elsewhere:
  - the model's other modes, such as answering with thinking disabled for models that have both;
  - answers that already worked before the edit;
  - a few unrelated tasks.

  Why: the 10-pass session p10 of the budget series reached 47.4% on MATH-500 with thinking, but its edit dropped the model with thinking disabled from 46.0% to 31.9% on MATH-500 and from 56.4% to 35.2% on GSM8K. The other edits cost 0 to 4 points there. The agent had seen a warning sign (fewer correct answers among those that already finished) but had no way to measure the other mode. The tool is not specific to math: it concerns any reasoning model whose thinking can be switched off.
- **Neutral instructions.** Two sentences of the agent's instructions point at the math problem itself: the model description says that the answers that finish are mostly correct, and the `wsp fork` section cites an answer "already within reach" that the model does not deliver. The tools' code holds nothing specific to the task. A planned session uses the same agent and budget with these hints removed, to separate what the tools bring from what their descriptions suggest ([journal](docs/results/2026-12-03-budget-series.md#do-the-tools-or-the-instructions-point-the-agent-at-this-problem)).
- **Decisions that depend less on luck.** With the same agent and harness, the 50-pass session gave a weaker model than the 10-pass one (24.4% against 39.9% on MATH-500). The sessions' own data show why: an early choice of how to build the edit, never revisited, and estimates that rose as the same practice problems were reused. Two answers, neither of which tells the agent where to look: **Multi-Start** (the budget split into independent attempts, then a selection on practice problems no attempt has seen) and **guardrails** (optional information in the agent's results: a ledger of what was measured on what, statistics of a choice among candidates, a flag on shortened tests). Both are built and not yet run ([design note](docs/design/decision-guardrails.md)).
- **Other GPU providers.** Today every session runs on Colab Pro+, which caps a session at 24 hours. The pipeline itself is not tied to Colab: each configuration sets its own `root`, and only the launcher notebook and the defaults of `remote.py` assume `/content`. A RunPod pod already runs the steps without an agent ([tools/runpod_setup.sh](tools/runpod_setup.sh)), but not agent sessions: a pod is an unprivileged Docker container, which forbids the Linux user namespaces the Codex sandbox needs ([guide](docs/guide.md#1-what-you-need)). Agent sessions need a virtual machine or a dedicated server, at RunPod or at a large cloud provider such as Microsoft Azure. Running them elsewhere than Colab means a ready-to-use launcher or container image, storage that survives the machine (models, backups, conversation), and no session cap forcing long budgets to be split.
- **The budget series.** Sessions at 10, 25 and 50 passes with one harness and one evaluation, to compare with all of MIT CSAIL's budgets ([journal](docs/results/2026-12-03-budget-series.md), in progress).

## Documentation

- [Overview](docs/overview.md) ([en français](docs/overview.fr.md)): weight-space programming, passes, the harness, the agent's tools and the results, for a first read.
- [Guide](docs/guide.md): a first experiment step by step, reading the results, designing your own experiment, and what to do when something goes wrong.
- [Architecture](docs/architecture.md): how the harness is built: the pipeline, the agent in its sandbox and the GPU worker; the life of a `wsp` command; where the tools are; how edits are checked; which rules are enforced and how.
- [Steps](docs/phases.md) ([en français](docs/phases.fr.md)): each pipeline step and how to read its result.
- [Results record](docs/results/2026-11-28-qwen35-math-calibration.md): every experiment on Qwen3.5-0.8B / MATH-500, with controls, replications and side effects.
- [Session review](docs/analysis/sessions-review.md): how each agent session spent its budget.
- [What is left to repair](docs/analysis/remaining-failures.md): the failures of the edited models; the edits remove the word the loops went through, and the remaining loops run on other words.
- [Article: Fanning the Sparks of Weight-Space Programming](https://huggingface.co/blog/jpacifico/fanning-the-sparks-of-weight-space-programming) on Hugging Face: the phase-1 results, for a general audience ([source](docs/article/draft.md), [French working translation](docs/article/draft.fr.md)).
- [Edited model](https://huggingface.co/jpacifico/Astra62-WSP-Qwen3.5-0.8B): Qwen3.5-0.8B edited by the agent powered by GPT-6.2 Astra, with the full harness (42.0% on MATH-500), with its model card.

## Built on

- The task and protocol of *Sparks of Weight-Space Programming* (R. Takehi, J. Teoh, A. Zhang, O. Khattab, [MIT CSAIL](https://rikiyat.github.io/blog/weight-space-programming/), November 2026).
- The Claude Mythos 5.1 edits and report of K. Hardani ([Keyvan.ai](https://doi.org/10.5281/zenodo.24036187), November 2026), evaluated here as reference models.
- [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) (Qwen Team), the model being edited.
- MATH (Hendrycks et al., 2021) and its MATH-500 subset (Lightman et al., 2023); GSM8K (Cobbe et al., 2021).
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
