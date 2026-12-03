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

The changed weights are often a fraction of a percent of the model.

The idea was shown by MIT CSAIL in [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) (November 2026). One of its test cases: Qwen3.5-0.8B, a small model that fails competition math in "thinking" mode because its reasoning falls into endless loops. An agent (GPT-6 Astra) had to repair it with a fixed budget of model runs. A later report by Keyvan Hardani (Keyvan.ai; [doi:10.5281/zenodo.24036187](https://doi.org/10.5281/zenodo.24036187)) did the same with Claude Mythos 5.1 and found much larger gains.

## 2. How a WSP experiment works

1. **A target.** A model and a behaviour to fix (for example: "reasoning loops until the token limit on math problems").
2. **An agent in a sandbox.** The agent can read every weight, write analysis scripts, and propose edits. It cannot train, and it cannot see the evaluation data.
3. **A budget of model runs, counted in passes.** Only running the model counts; reading weights and analysing saved outputs is free and unlimited. The reference budget is 10 passes (see below for why).
4. **Practice data.** Problems of the same kind as the evaluation, with their solutions and the same grader, for the agent to diagnose and test its edits.
5. **Rules.** Some tensors are off limits (embeddings, output layer, final norm), and "global knobs" such as multiplying a whole tensor by a constant are refused.
6. **A held-out evaluation** at the end, on data the agent never saw, against the original model and against other agents' edits.

### What a pass is, concretely

A **generated answer** is one complete answer of the model being edited (here Qwen3.5-0.8B, not the agent) to one prompt.

1. The agent writes a file of prompts, for example 384 math problems from the practice data.
2. It asks the harness to have the model solve them (`wsp run`, or `wsp score` to have them graded too).
3. The GPU runs the model on each problem with the protocol's settings: the model writes its reasoning, then its answer, up to 16,384 tokens. Each of these texts is one generated answer.
4. The agent gets the texts back (with their grades, for `wsp score`) and can analyse them as much as it likes, for free.

A **pass** is one request to the GPU of up to 512 generated answers at once. A diagnosis on 384 problems costs one pass, about ten minutes on an A100.

The other kind of pass generates nothing: the model **reads** up to 1,024 existing texts, and the harness records what happens inside it (activations, the probability of each word, the contribution of each block). This is what `wsp trace` and `wsp branches` do. For `wsp fork`, each continuation counts as one generated answer.

**How the harness enforces it.** The agent can run the model only through `wsp`: its rules forbid running the model, or any part of it, in any other way, even on CPU. Each `wsp` command that uses the model is one batch, sent to a GPU worker outside the agent's sandbox. The worker counts the passes and refuses any new request once the budget is spent. One exception: answers are not generated twice. The harness keeps the answers of the current weights for each prompt, seed and token limit, and a command that only reuses stored answers runs nothing and costs nothing. After `wsp apply` or `wsp undo`, the weights change and the stored answers no longer apply.

**Why a budget at all?** Not to save GPU time; that is a side benefit. With unlimited runs, an agent could try thousands of small random edits and keep whichever raised the score. That would be a blind search, close to training by trial and error, with no understanding of the network. Limiting the runs forces it to understand before acting: diagnose, locate, form a hypothesis, then test it with few tries. Running the model is the only way to see its **behaviour**, so that is the scarce resource. Reading the weights and computing on them shows no behaviour directly; it must be inferred, and that analysis is exactly what the study wants to encourage, so it is free. The budget would be the same if GPUs cost nothing.

**Why count passes rather than tokens or time?** This is the MIT CSAIL study's choice. The budget limits the number of **experiments** the agent can run on the model, not its thinking. With 10 passes, the agent has to plan: each pass should answer a real question. That is what makes comparing agents meaningful, and it is where good tools make a difference: they get more information out of each pass.

## 3. The goal of this project

**WSP-Harness** is a reusable harness to run, measure and compare WSP experiments on any model.

- **A measurement frame.** Fixed protocol, budget enforced by the harness, practice data kept apart from held-out data, held-out evaluation, comparison with published edits under the same conditions. Results from different agents, tools or budgets can then be compared.
- **A working environment.** The tools the agent uses to look inside the model, run it cheaply and test edits before keeping them.
- **A test bench for agents and tools.** The same task can be run with different agents, or with and without a tool, to see what actually helps.

## 4. What WSP-Harness adds

Taken from the MIT CSAIL study: the task, sampling, grading, budget and out-of-scope rules. Taken from the Keyvan.ai setup: a practice set with solutions and the grader. Added here:

- **Rules enforced, not just stated.** Every model run and every edit goes through a GPU worker that runs outside the agent's sandbox. It keeps the budget, refuses forbidden tensors and whole-tensor scaling, and records every edit and every tried candidate.
- **An automatic review** of everything the agent ran and wrote (training code, reading evaluation data, bypassing the worker…).
- **Evaluation of reference models** under our protocol (the published Mythos edits, a no-thinking control), and pairing with the original (answers fixed and broken).
- **Tools beyond the basics**: scoring with paired comparisons, teacher-forced log-probabilities with a logit lens, `wsp branches` (where texts hesitate and which blocks decide), and `wsp fork` (what a saved answer would have become after a different choice). Several candidate edits can be scored in one pass, and answers already generated are reused.
- **An end-to-end pipeline** on Colab: setup, agent session, review, export, evaluation, report, optional publication. It also has backups to Google Drive, and a remote control through a private repository so the experiment can be driven from another machine.
- **Offline checks** of candidate tools on a laptop before spending GPU time (section 7).

**Why this matters.** A coding agent could write all of this itself: load the model, hook its activations, compute attributions. But under a budget every run of the model costs a pass, and an instrument written in a hurry can be wrong. With the harness, the agent starts with tested methods and spends its passes on the problem rather than on building its own instruments. The tools also suggest a method: find where a behaviour is decided, then test it causally. In our two sessions without `wsp branches`, the agent read a few directions of the network through its output vocabulary (one session found "Wait" and "But" in attention outputs of layers 15, 19 and 23). It never broke a decision down block by block at the points where the model hesitates, although `wsp trace` gave it the means to.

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

The agent never touches the model directly. Everything goes through one command, `wsp`, a bit like a lab bench with its instruments: some only *look* at the weights and are free; others *run* the model and cost a pass (section 2). The full reference is in [phases.md](phases.md#the-agents-tools) and in the agent's rules.

### Looking at the weights (free)

- **`wsp list`, `wsp stats`**: the list of the model's weight matrices with their sizes, and simple statistics on one of them (mean, spread, largest values).
- **`wsp diff`, `wsp diff-summary`**: what differs from the model it started from (for a fine-tuned model, its base model). This shows where fine-tuning changed the network, a natural place to look for a defect it introduced.

### Running the model (1 pass each)

- **`wsp run`**: the agent gives prompts and gets back the model's answers. *Example: 384 practice problems, to read how the model fails.*
- **`wsp score`**: the same, plus grading with the same grader as the final evaluation. The agent gets the success rate and, for each failure, why it failed (no answer, wrong answer, cut at the length limit). With `--paired` and a candidate edit, the same problems are run on the current model and on the edited one, with the same random draws, and the tool reports how many answers the edit fixed, how many it broke, and the margin of error. *Example: Astra's validation, 26 → 150 correct answers out of 256 on problems it had never used.*
- **`wsp fork`**: "what would have happened if…?". The agent takes saved answers, cuts each one at a chosen point, optionally imposes a text there (another word, a sentence, the end of a section), and lets the model go on. Each new ending is graded. *Example: cut an answer where the model starts looping, make it close its reasoning there, and see whether it already had the right answer.*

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

Qwen3.5-0.8B in thinking mode on competition math, the task of the MIT CSAIL study, with the same protocol at half the token limit (16,384) and half the samples (MATH-500 × 2, 1,000 answers). Every agent session has a budget of 10 passes. Accuracy on MATH-500:

| Qwen3.5-0.8B | Accuracy |
|---|---|
| Original | 8.5% |
| Edited by GPT-6 Astra, 10 passes (MIT CSAIL, published figure, their protocol) | 12.3% |
| Edited by GPT-6.2 Astra, 10 passes, without `wsp branches` (two sessions) | 13.1% and 15.0% |
| Edited by Claude Mythos 5.1, 10 passes (published edit, our protocol) | 30.9% |
| **Edited by GPT-6.2 Astra + WSP-Harness with `wsp branches`, 10 passes** | **up to 42.0%** |
| Edited by Claude Mythos 5.1, 18 passes, with a goal set by the experimenter (published model, our protocol) | 58.3% |
| Original, thinking disabled | 46.0% |

- **The harness works as a measurement frame.** It reproduces the MIT CSAIL result for Astra and Mythos's published scores within 2 points, with half the tokens.
- **Without `wsp branches`, the newer agent scores like the older one.** Edited by GPT-6.2 Astra, the model reached 13.1% and 15.0%, against 12.3% when edited by GPT-6 Astra in the MIT CSAIL study. Both sessions chased a false lead and changed the network where it *is* in a loop; Mythos had changed it where it *decides to restart* its reasoning, before a loop begins.
- **The tool came from offline checks.** Before spending GPU time, candidate tools were checked on a laptop, on saved outputs. Two ideas were rejected; one passed: branch points plus per-block attribution. Without being told what to look for, it points to the word "Wait" and to the attention blocks of layers 15, 19 and 23, Mythos's layers. An edit built mechanically from its output, with no tuning, reaches 36.1% on MATH-500.
- **With `wsp branches`, the same agent finds the mechanism without being told it.** Same agent, task, budget and protocol: the edited model reaches up to 42.0%, above its score when edited by Mythos with 10 passes. The agent traced the loops to the restart on "Wait", removed it, and added a second, conditional correction.
- **Eight more passes, without a goal, kept the same model.** Continued to 18 passes, the best session found new patterns in the remaining failures but no change that improved accuracy on unused problems, so it kept none: 42.0%, against 58.3% for the model edited by Mythos in 18 passes with an experimenter-set goal.

The full record, with every session, control and side effect: [docs/results/](results/).

## 8. Limits to keep in mind

- **One model and one task.** Qwen3.5-0.8B with thinking enabled, on math.
- **Few sessions per condition.** Agent sessions vary a lot (about 10 points between two sessions with the same tool).
- **One agent version.** All Astra sessions use GPT-6.2. Without the new tool it scores like GPT-6 Astra; we do not know what GPT-6 Astra would do with it.
- **A reduced protocol** (16,384 tokens, 2 samples) to fit one GPU session. It reproduces the published scores, but it is not the papers' exact protocol.
- **Hindsight in the offline checks.** They were designed knowing the Mythos edit. The agent sessions were not.
- **A hint in the tool's help.** During these sessions, the built-in help of `wsp branches` gave "' Wait,But'" as an example of tokens to look for, and the agent read it at the start of both sessions with the tool. The help says nothing about loops, layers or what to change, but we cannot say the agent would have picked "Wait" without it. The example has since been removed.
- **Server failures exist.** A Colab A100 once computed wrong results in Triton kernels without any error. `check` now tests for this.

## 9. Where to look

| | |
|---|---|
| [README.md](../README.md) | installation, commands, configurations |
| [docs/phases.md](phases.md) | each step in detail, the agent's tools |
| [docs/results/](results/) | full write-ups of the experiments |
| [docs/article/](article/) | the article draft, in English and French |
| [harness/](../harness/) | the `wsp` tool, the worker, the generation and analysis scripts, the agent's rules |
| [configs/](../configs/) | one file per experiment |
| [tools/analysis/](../tools/analysis/) | the offline checks |
