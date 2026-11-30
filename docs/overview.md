# WSP-Harness: an overview

[Version française](overview.fr.md)

This page is for someone discovering the project. It explains what weight-space programming is, what this repository adds, how it works, what the agent's tools are for, and what we have found so far. For installation and commands, see the [README](../README.md); for the steps in detail, [phases.md](phases.md); for the full results, [results/](results/).

## 1. Weight-space programming in a few words

A language model's behaviour is set by its weights, billions of numbers learned in training. The usual way to change a behaviour is more training: show examples and let gradient descent adjust all the weights a little.

**Weight-space programming (WSP)** does something else. An AI agent (another, larger model) **reads the weights and activations of a model and edits a few of them directly**, by computing the change itself, as a small formula written in code. There are no gradients and no training loop. It is closer to surgery than to retraining.

A typical edit, once the agent has found a direction `d` in the network that carries an unwanted behaviour (say, "restart the reasoning"):

```
W' = W − d (dᵀ W)        # the layer can no longer write along d
```

The changed weights are often a fraction of a percent of the model. [targeted_editing.md](../targeted_editing.md) walks through an example.

The idea was shown by MIT CSAIL in [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) (November 2026). One of its test cases: Qwen3.5-0.8B, a small model that fails competition math in "thinking" mode because its reasoning falls into endless loops. An agent (GPT-6 Astra) had to repair it with a fixed budget of model runs. A later report (Zenodo, 10.5281/zenodo.24036187) did the same with Claude Mythos 5.1 and found much larger gains.

## 2. How a WSP experiment works

1. **A target.** A model and a behaviour to fix (for example: "reasoning loops until the token limit on math problems").
2. **An agent in a sandbox.** The agent can read every weight, write analysis scripts, and propose edits. It cannot train, and it cannot see the evaluation data.
3. **A budget of model runs, counted in passes.** Running the model is what costs; reading weights and analysing saved outputs is free. The reference budget is 10 passes (see below).
4. **Practice data.** Problems of the same kind as the evaluation, with their solutions and the same grader, for the agent to diagnose and test its edits.
5. **Rules.** Some tensors are off limits (embeddings, output layer, final norm), and "global knobs" such as multiplying a whole tensor by a constant are refused.
6. **A held-out evaluation** at the end, on data the agent never saw, against the original model and against other agents' edits.

### What a pass is, concretely

A **generated answer** is one complete answer of the model being repaired (here Qwen3.5-0.8B, not the agent) to one prompt.

1. The agent writes a file of prompts, for example 384 math problems from the practice data.
2. It asks the harness to have the model solve them (`wsp run`, or `wsp score` to have them graded too).
3. The GPU runs the model on each problem with the protocol's settings: the model writes its reasoning, then its answer, up to 16,384 tokens. Each of these texts is one generated answer.
4. The agent gets the texts back (with their grades, for `wsp score`) and can analyse them as much as it likes, for free.

A **pass** is one request to the GPU of up to 512 generated answers at once. A diagnosis on 384 problems costs one pass, about ten minutes on an A100.

The other kind of pass generates nothing: the model **reads** up to 1,024 existing texts, and the harness records what happens inside it (activations, the probability of each word, the contribution of each block). This is what `wsp trace` and `wsp branches` do. For `wsp fork`, each continuation counts as one generated answer.

**Why count passes rather than tokens or time?** This is the MIT study's choice. The budget limits the number of **experiments** the agent can run on the model, not its thinking. With 10 passes, the agent has to plan: each pass should answer a real question. That is what makes comparing agents meaningful, and it is where good tools make a difference: they get more information out of each pass.

## 3. The goal of this project

This repository started as an attempt to improve our own models (Chocolatine, Aramis) by WSP. It became **WSP-Harness**: a reusable harness to run, measure and compare WSP experiments on any model.

- **A measurement frame.** Fixed protocol, budget enforced by the harness, practice data kept apart from held-out data, held-out evaluation, comparison with published edits under the same conditions. Results from different agents, tools or budgets can then be compared.
- **A working environment.** The tools the agent uses to look inside the model, run it cheaply and test edits before keeping them.
- **A test bench for agents and tools.** The same task can be run with different agents, or with and without a tool, to see what actually helps.

## 4. What WSP-Harness adds

Taken from the MIT study: the task, sampling, grading, budget and out-of-scope rules. Taken from the Zenodo setup: a practice set with solutions and the grader. Added here:

- **Rules enforced, not just stated.** Every model run and every edit goes through a GPU worker that runs outside the agent's sandbox. It keeps the budget, refuses forbidden tensors and whole-tensor scaling, and records every edit and every tried candidate.
- **An automatic review** of everything the agent ran and wrote (training code, reading evaluation data, bypassing the worker…).
- **Evaluation of reference models** under our protocol (the published Mythos edits, a no-thinking control), and pairing with the original (answers fixed and broken).
- **Tools beyond the basics**: scoring with paired comparisons, teacher-forced log-probabilities with a logit lens, and `wsp branches` (where texts hesitate and which blocks decide).
- **An end-to-end pipeline** on Colab: setup, agent session, review, export, evaluation, report, optional publication. It also has backups to Google Drive, and a remote control through a private repository so the experiment can be driven from another machine.
- **Offline checks** of candidate tools on a laptop before spending GPU time (section 7).

## 5. How it works

### Two folders, two roles

- `wsp/`: the agent's workspace, the only place it can write (its prompts, scripts, runs, edits, notes).
- `wsp_harness/`: the harness itself, which the agent can read but not change. It holds the `wsp` tool, the original and current weights, the state and the budget.

The agent is GPT-6.2 Astra, run through the Codex CLI with sandbox `workspace-write`. Its rules are in `AGENTS.md`, generated from [harness/AGENTS.md](../harness/AGENTS.md) for each experiment. Its task is in a prompt such as [prompts/edit_math.md](../prompts/edit_math.md).

### The pipeline

`python pipeline.py --config <file> all` runs the steps in order. Each step is described in [phases.md](phases.md).

| Step | What it does |
|---|---|
| `check` | GPU (including a test that it computes correctly), vLLM, Codex login, sandbox |
| `download`, `setup` | models, harness, practice data, the agent's rules |
| `smoke` | the original model answers; the analysis tools work |
| `audit` (optional), `edit` | the agent's sessions |
| `review` | re-reads the agent's commands and scripts for rule breaches |
| `export` | rebuilds the edited model from the original plus the recorded edits |
| `eval-math` and others | held-out evaluation: original, edited, controls, reference models |
| `eval-refs` | the original and the reference models only (an edit built offline, for example) |
| `results`, `publish` | report; model card and upload (publication only on explicit request) |

One configuration file per experiment ([configs/](../configs/)): the model, the agent's task, budget, limits, rules, evaluation and reference models.

## 6. The agent's tools

The agent never touches the model directly. Everything goes through one command, `wsp`, a bit like a lab bench with its instruments: some only *look* at the weights and are free; others *run* the model and cost a pass (section 2). The full reference is in [phases.md](phases.md#astras-tools) and in the agent's rules.

### Looking at the weights (free)

- **`wsp list`, `wsp stats`**: the list of the model's weight matrices with their sizes, and simple statistics on one of them (mean, spread, largest values).
- **`wsp diff`, `wsp diff-summary`**: what differs from the model it started from (for a fine-tuned model, its base model). This shows where fine-tuning changed the network, a natural place to look for a defect it introduced.

### Running the model (1 pass each)

- **`wsp run`**: the agent gives prompts and gets back the model's answers. *Example: 384 practice problems, to read how the model fails.*
- **`wsp score`**: the same, plus grading with the same grader as the final evaluation. The agent gets the success rate and, for each failure, why it failed (no answer, wrong answer, cut at the length limit). With `--paired` and a candidate edit, the same problems are run on the current model and on the edited one, with the same random draws, and the tool reports how many answers the edit fixed, how many it broke, and the margin of error. *Example: Astra's validation, 26 → 150 correct answers out of 256 on problems it had never used.*
- **`wsp fork`**: "what would have happened if…?". The agent takes saved answers, cuts each one at a chosen point, optionally imposes a text there (another word, a sentence, the end of a section), and lets the model go on. Each new ending is graded. *Example: when the model repeats the same line for the third time, letting it go on solves 2 problems out of 64; making it close its reasoning and answer solves 23.*

### Looking inside the model (1 pass each, nothing generated)

These tools make the model read existing texts and record what happens inside it.

- **`wsp logprobs`**: how likely the model finds given continuations, and, layer by layer, what it already predicts at that depth. *Example question: at this point, how likely is "Wait" compared with "So"?*
- **`wsp trace`**: the network's internal activity, token by token: what each layer writes, or which earlier words each attention head looks at. This is the raw material for finding the direction behind a behaviour. *Example: two attention heads that look at what followed an earlier occurrence of the current phrase.*
- **`wsp branches`**: "where did the model hesitate, and who decided?". In saved texts, it finds the points where the model could have written one word or another, records the word it chose and its strongest competitor, and splits the decision exactly between the network's blocks. *Example: inside loops, the model hesitates between "Wait" and "If", and the attention blocks of layers 15 and 19 tip the balance toward "Wait".*

### Changing the weights (free)

- **An edit** is a short Python file that changes a few weight matrices, for example by removing one direction from a layer's output.
- **`--with-edit FILE`**, on any command that runs the model, tries the edit for that run only, without applying it. This is how candidate edits are compared.
- **`wsp apply`** keeps an edit and **`wsp undo`** removes the last one. The harness refuses edits to forbidden parts of the model and records everything.

### A typical session

1. Diagnose: `wsp score` on practice problems, then read the failing answers.
2. Locate: `wsp branches`, `wsp trace` or `wsp logprobs` on those answers, to find where and how the failure is decided.
3. Check the idea: `wsp fork` shows whether a different decision at those points would change the outcome.
4. Write a candidate edit and compare it with the current model on the same problems: `wsp score --with-edit … --paired`.
5. Keep it (`wsp apply`) only if the gain is clearly larger than its margin of error, on problems not used to choose it.

| Tool | Question it answers | Cost |
|---|---|---|
| `wsp list`, `stats`, `diff`, `diff-summary` | What are the weights, and what changed? | free |
| `wsp run` | What does the model answer? | 1 pass |
| `wsp score` (`--paired`) | How often is it right? Does an edit do better on the same problems? | 1 pass |
| `wsp fork` | What would have happened if the model had done something else here? | 1 pass |
| `wsp logprobs` | How likely are given continuations, layer by layer? | 1 pass |
| `wsp trace` | What happens inside the network, token by token? | 1 pass |
| `wsp branches` | Where did the model hesitate, between what, and which blocks decided? | 1 pass |
| `--with-edit`, `wsp apply`, `wsp undo` | Try, keep or drop an edit | as the command / free |

## 7. Results so far

### Our own models (November 2026)

- **Chocolatine-2-4B** (language consistency): two edit sessions, no clear gain on held-out data.
- **Aramis-2B-BitNet** (structured outputs): a safe edit, but a marginal held-out gain. BitNet's ternary weights make small edits ineffective; the trial was closed.

These led to the calibration below: first check the harness and the agent on a case with published results.

### Calibration: Qwen3.5-0.8B on MATH (2026-11-28)

Same protocol as the MIT study, at half the token limit (16,384) and half the samples (MATH-500 × 2, 1,000 answers). Accuracy on MATH-500:

| Model | Accuracy |
|---|---|
| Original | 8.5% |
| GPT-6.2 Astra, 10 passes, full tools | 13.1% |
| GPT-6.2 Astra, 10 passes, basic tools only (control) | 15.0% |
| Claude Mythos 5.1, 10 passes (published edit, our protocol) | 30.9% |
| Claude Mythos 5.1, 18 passes (published model, our protocol) | 58.3% |
| " Wait" projection from `wsp branches` attribution (built offline, 2026-11-29) | 36.1% |
| Original, thinking disabled | 46.0% |

- **The harness works as a measurement frame.** It reproduces the MIT result for Astra (12.3% published) and Mythos's published scores within 2 points, with half the tokens.
- **The extra tools did not change the result at 10 passes.** The control run with basic tools did as well (+1.9 points, paired SE about 1.1).
- **The gap with Mythos comes from what the agent finds.**
  - Mythos removes a 3-dimensional subspace from the attention output of layers 15, 19 and 23. Read through the vocabulary, that subspace is "Wait / Actually / But / However": the edit stops the model from restarting its reasoning, before a loop starts.
  - Both Astra runs targeted the loop once under way (layer 11), in directions nearly orthogonal to Mythos's.

### Offline checks and `wsp branches` (2026-11-29)

Candidate tools were first checked on a laptop, on saved outputs, before spending a GPU session.

- **Two ideas were rejected.**
  - A cheap "does the edit break loops in progress?" test ranks the edits in the reverse order of their real effect.
  - A blind reading of the loop/normal contrast as tokens shows nothing readable.
- **One idea passed: branch points plus per-block attribution.**
  - At the highest-entropy positions inside loops, without being told what to look for, "Wait" is the most frequent choice or competitor.
  - The blocks that decide are the attention outputs of layers 15, 23 and 19, Mythos's layers.
  - The " Wait" token direction overlaps Mythos's subspace at 0.90 (0.05 for a random direction).
- **The edit built mechanically from this matches Mythos on a small test.** It projects the " Wait" direction out of those three layers, with no tuning and no generation. On 32 practice problems at 8,192 tokens, generated on the laptop: original 3/32, this edit 9/32, Mythos (10 passes) 8/32. The two edits cannot be told apart at this sample size.
- **`wsp branches` is now part of the harness.**

- **On MATH-500 under the full protocol, this edit reaches 36.1%** (original 8.5%, Mythos 10 passes 30.9%): +5.2 points over the Mythos 10-pass edit on the same problems (SE 1.4), 284 answers fixed and 8 broken against the original. In the harness's terms it cost about 2 passes (one generation pass for the texts, one teacher-forced pass for the attribution).

**Not yet shown.**
- Whether an agent, discovering the problem without knowing the answer, would use `wsp branches` this way. That is the next session ([configs/qwen35_math_branches.toml](../configs/qwen35_math_branches.toml)).

## 8. Limits to keep in mind

- **One session per arm.** Agent sessions vary, so a single run cannot exclude a small effect either way.
- **Hindsight in the offline checks.** They were designed knowing the Mythos edit. They show that a tool *can* lead to the right edit, not that an agent *would* use it that way.
- **A reduced protocol** (16,384 tokens, 2 samples) to fit one Colab session. It reproduces the published scores, but it is not the papers' exact protocol.
- **Server failures exist.** On 2026-11-29 a Colab A100 computed wrong results in Triton kernels. `check` now tests for this.

## 9. Where to look

| | |
|---|---|
| [README.md](../README.md) | installation, commands, configurations |
| [docs/phases.md](phases.md) | each step in detail, the agent's tools |
| [targeted_editing.md](../targeted_editing.md) | how an edit works, on an example |
| [docs/results/](results/) | full write-ups of the experiments |
| [harness/](../harness/) | the `wsp` tool, the worker, the generation and analysis scripts, the agent's rules |
| [configs/](../configs/) | one file per experiment |
| [tools/analysis/](../tools/analysis/) | the offline checks |
