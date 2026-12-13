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

This kind of edit acts at every word. A second kind acts only in a chosen situation: the input and output weights of one neuron are replaced, so that the neuron reads a signal against a threshold and writes only above it. That is a few thousand weights (section 6).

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

Taken from the MIT CSAIL study: the task, sampling, grading, budget and out-of-scope rules, and the principle that the harness enforces the budget and the out-of-scope rules itself. As in the MIT CSAIL study and the Keyvan.ai setup, the agent has a practice set with solutions and the grader of the evaluation. Added here:

- **A worker outside the agent's sandbox.** The study's harness already counted the passes and refused out-of-scope edits. Here, every model run and every edit goes through a GPU worker that runs outside the agent's sandbox. It keeps the budget, refuses forbidden tensors and whole-tensor scaling, and records every edit and every tried candidate.
- **An automatic review** of everything the agent ran and wrote (training code, reading evaluation data, bypassing the worker…).
- **Evaluation of reference models** under our protocol (the published Mythos edits, a no-thinking control), and pairing with the original (answers fixed and broken).
- **Tools beyond the basics**: scoring with paired comparisons, teacher-forced log-probabilities with a logit lens, `wsp branches` (where texts hesitate and which blocks decide), `wsp fork` (what a saved answer would have become after a different choice), and `wsp detector` and `wsp footprint` (where a precise situation lies in the model's internal state, and where an edit acts). Several candidate edits can be scored in one pass, and answers already generated are reused.
- **Side effects measured.** The final evaluation runs every test with thinking enabled and with thinking disabled, plus general benchmarks: it sees what an edit costs elsewhere, which the agent does not.
- **An end-to-end pipeline** on a GPU server (Colab for most sessions): setup, agent session, review, export, evaluation, report, optional publication. It also has backups to Google Drive, and a remote control through a private repository so the experiment can be driven from another machine.
- **Offline checks** of candidate tools on a laptop before spending GPU time (section 7).

**Why this matters.** A coding agent could write all of this itself: load the model, hook its activations, compute attributions. But under a budget every run of the model costs a pass, and an instrument written in a hurry can be wrong. With the harness, the agent starts with tested methods and spends its passes on the problem rather than on building its own instruments. The tools also suggest a method: find where a behaviour is decided, then test it causally. In our two sessions without `wsp branches`, the agent read a few directions of the network through its output vocabulary (one session found "Wait" and "But" in attention outputs of layers 15, 19 and 23). It never broke a decision down block by block at the points where the model hesitates, although `wsp trace` gave it the means to.

## 5. How it works

### Two folders, two roles

- `wsp/`: the agent's workspace, the only place it can write (its prompts, scripts, runs, edits, notes).
- `wsp_harness/`: the harness itself, which the agent can read but not change. It holds the `wsp` tool, the original and current weights, the state and the budget.

The agent is GPT-6 Astra or GPT-6.2 Astra, run through the Codex CLI with sandbox `workspace-write`. Its rules are in `AGENTS.md`, generated for each experiment from [harness/AGENTS.md](../harness/AGENTS.md), or from [harness/AGENTS_neutral.md](../harness/AGENTS_neutral.md) for a task where no sentence may hint at a solution. Its task is in a prompt such as [prompts/edit_math.md](../prompts/edit_math.md).

### The pipeline

`python pipeline.py --config <file> all` runs the steps in order. Each step is described in [phases.md](phases.md).

| Step | What it does |
|---|---|
| `check` | GPU (including a test that it computes correctly), vLLM, Codex login, sandbox |
| `download`, `setup` | models, harness, practice data, the agent's rules |
| `smoke` | the original model answers; the analysis tools work |
| `probe` (optional) | scripted measurements on held-out prompts, with no agent: how often a behaviour occurs, before and after the edit |
| `audit` (optional), `edit` | the agent's sessions |
| `review` | re-reads the agent's commands and scripts for rule breaches |
| `attempts`, `select` (optional) | the budget split into independent sessions, then the best one chosen on practice problems none of them has seen |
| `export` | rebuilds the edited model from the original plus the recorded edits |
| `eval-math` and others | held-out evaluation: original, edited, controls, reference models |
| `eval-refs` | the original and the reference models only (an edit built offline, for example) |
| `eval-long` | MATH-500 again at 32,768 tokens, the token limit of the published studies |
| `results`, `publish` | report; model card and upload (publication only on explicit request) |

One configuration file per experiment ([configs/](../configs/)): the model, the agent's task, budget, limits, rules, evaluation and reference models.

## 6. The agent's tools

The agent never touches the model directly. Everything goes through one command, `wsp`, a bit like a lab bench with its instruments: some only *look* at the weights and are free; others *run* the model and cost a pass (section 2). The full reference is in [phases.md](phases.md#the-agents-tools) and in the agent's rules.

### Looking at the weights (free)

- **`wsp list`, `wsp stats`**: the list of the model's weight matrices with their sizes, and simple statistics on one of them (mean, spread, largest values). *Example question: which matrices make up the last layer, and how large are their values?*
- **`wsp diff`, `wsp diff-summary`**: what differs from the model it started from (for a fine-tuned model, its base model). This shows where fine-tuning changed the network, a natural place to look for a defect it introduced. *Example question: in a fine-tuned model, which layers did the fine-tuning change the most?*

### Running the model (1 pass each)

- **`wsp run`**: the agent gives prompts and gets back the model's answers. *Example: 384 practice problems, to read how the model fails.*
- **`wsp score`**: the same, plus grading with the same grader as the final evaluation. The agent gets the success rate and, for each failure, why it failed (no answer, wrong answer, cut at the length limit). With `--paired` and a candidate edit, the same problems are run on the current model and on the edited one, with the same random draws, and the tool reports how many answers the edit fixed, how many it broke, and the margin of error. *Example: Astra's validation, 26 → 150 correct answers out of 256 on problems it had never used.*
- **`wsp fork`**: "what would have happened if…?". The agent takes saved answers, cuts each one at a chosen point, optionally imposes a text there (another word, a sentence, the end of a section), and lets the model go on. Each new ending is graded. *Example: cut an answer where the model starts looping, make it close its reasoning there, and see whether it already had the right answer.*

### Looking inside the model (1 pass each, nothing generated)

These tools make the model read existing texts and record what happens inside it.

- **`wsp logprobs`**: how likely the model finds given continuations, and, layer by layer, what it already predicts at that depth. *Example question: at the point where an answer starts to loop, how likely is "Wait" compared with "So", and from which layer on does "Wait" lead?*
- **`wsp trace`**: the network's internal activity, token by token: what each layer writes, or which earlier words each attention head looks at. This is the raw material for finding the direction behind a behaviour. *Example: in looping answers, an agent found two attention heads that look at what followed an earlier occurrence of the current phrase, as if to copy the earlier text again.*
- **`wsp branches`**: "where did the model hesitate, and who decided?". In saved texts, it finds the points where the model could have written one word or another, records the word it chose and its strongest competitor, and splits the decision exactly between the network's blocks. *Example: inside loops, the model hesitates between "Wait" and "If", and the attention blocks of layers 15 and 19 tip the balance toward "Wait".*
- **`wsp detector`** (optional tool): "where exactly?". The agent marks positions in texts, for example where an answer goes wrong. The tool looks for a direction of the model's internal state that tells these positions from all the others, measures it on texts it has not used, and returns input weights for a neuron that reads it against a threshold. *Example: an agent marked the points where the model restarts a check it has already done. The tool returned a direction that recognises them, and a threshold. The agent gave these input weights to a neuron of the last layer that was almost never active: above the threshold, the neuron now pushes toward the marker that ends the reasoning, and it stays silent everywhere else.*
- **`wsp footprint`** (optional tool): "does my edit act where I mean it to, and nowhere else?". It compares the model's predictions with and without a candidate edit, word by word, on texts the agent chooses. *Example: before generating anything, an agent checked two candidate edits at a point where the model restarts a check. The first raised the probability of "Wait" there: rejected. The second took it from 52% to 1%. Another agent ran its final edit over 96 ordinary texts, half of them written with thinking disabled: the only notable changes were in 4 texts that themselves contained repeated checks.*
- **`wsp patch`** (optional tool): "which blocks really decide here?". At a point where the model chooses between two words, it gives one block at a time what that block wrote at a reference point (for example the same place in an answer that went right), and measures how much the decision changes. *Example: `wsp branches` pointed to the attention block of layer 19 as the one that writes "Wait". `wsp patch` gave that block no effect of its own, and showed an effect spread over several blocks (attention 14, 21 and 22, MLP 18). A short test agreed: changing that block alone did not get the model out of its loops.*

### Changing the weights (free)

- **An edit** is a short Python file that changes a few weight matrices, for example by removing one direction from a layer's output, or by replacing the input and output weights of one neuron so that it acts only in one situation.
- **`--with-edit FILE`**, on any command that runs the model, tries the edit for that run only, without applying it. This is how candidate edits are compared. *Example: six strengths of the same edit, compared on the same problems before one is kept.*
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
| `wsp detector` (optional) | Can the model's internal state tell the positions I marked from all the others? | 1 pass |
| `wsp footprint` (optional) | Where does a candidate edit change the model's predictions, word by word? | 1 pass |
| `wsp patch` (optional) | Which blocks of the network make this decision tip one way or the other? | 1 pass |
| `--with-edit`, `wsp apply`, `wsp undo` | Try, keep or drop an edit | as the command / free |

## 7. Results so far

Every score is held-out: the test sets are never given to the agent, and reading them is forbidden and flagged by the automatic review. On math, the protocol is that of the MIT CSAIL study at half the token limit (16,384) and half the samples (MATH-500 × 2, 1,000 answers), with thinking enabled. Each setting was run once unless stated.

**Qwen3.5-0.8B on competition math**, the task of the MIT CSAIL study. Accuracy on MATH-500; the original model scores 8.5% (46.0% with thinking disabled).

| Agent's LLM and budget | MIT CSAIL study (published) | WSP-Harness | WSP-Harness, at the study's token limit |
|---|---|---|---|
| GPT-6 Astra, 10 passes | 12.3% | 33.3% | **35.7%** |
| GPT-6 Astra, 25 passes | 14.1% | 47.3% | **49.6%** |
| GPT-6 Astra, 50 passes | 48.1% | 57.2% | **57.6%** |
| GPT-6.2 Astra, 10 passes, earlier version of the harness | | 47.4% | 48.2% |
| GPT-6.2 Astra, 18 passes, earlier version of the harness | | 51.1% | 50.2% |

- **The harness works as a measurement frame.** Under our protocol, the published edits by Claude Mythos 5.1 score within 2 points of their published values (30.9% for 32.5% with 10 passes, 58.3% for 58.7% with 18 passes and a goal set by the experimenter), with half the tokens.
- **With the frontier LLM of the study (GPT-6 Astra)**, in the sessions run with the latest version of the harness, the edited model scores nearly three times higher with 10 passes, three and a half times higher with 25 and 9 points higher with 50, at the study's token limit. With 25 passes, half as many, it is at the level the study reaches with 50 (49.6% against 48.1%). With 10 passes, the agent reverses a "Wait" direction in the last MLP block. With 25, it gives one neuron a new job (3,070 weights), and the edit has no measurable cost with thinking disabled (47.8% against 46.0% for the original). With 50, it uses activation patching (`wsp patch`), drops the "Wait" repair and finds another one upstream, in an attention block. Earlier sessions of the same LLM, on earlier versions of the harness, scored 39.9%, 36.2% and 38.1% with 10, 25 and 50 passes (43.3%, 39.4% and 43.4% at the study's token limit).
- **One tool, with the LLM held fixed.** With GPT-6.2 Astra and 10 passes, the edited model scores 13.1% and 15.0% without `wsp branches`, and 32.2% and 42.0% with it. Without the tool, both sessions changed the network where it *is* in a loop; with it, both acted where the model *decides to restart* its reasoning, before a loop begins, as the published Mythos edit had done.
- **The tool came from offline checks.** Before spending GPU time, candidate tools were checked on a laptop, on saved outputs. Two ideas were rejected; one passed: branch points plus per-block attribution. An edit built mechanically from its output, with no tuning, reaches 36.1% on MATH-500.
- **A cost the agent could not see.** The 10-pass edit of GPT-6.2 Astra (47.4%) drops the model with thinking disabled from 46.0% to 31.9%. Only the final evaluation, which runs every test in both modes, shows it.
- **A finer edit.** Continued for 8 passes with `wsp detector` and `wsp footprint`, and no goal given, that session replaced the input and output weights of one neuron (3,070 weights): 47.4% to 51.1% on MATH-500 and 60.1% to 67.4% on GSM8K, with no added cost elsewhere.
- **Sessions vary.** Four identical 11-pass sessions scored 30.8%, 35.3%, 38.1% and 39.4% (a standard deviation of 3.8 points).

**DeepSeek-R1-Distill-Qwen-1.5B answering in French**, a flaw for which no weight edit had been published. Three 10-pass sessions found a strong repair and rejected it themselves, because it cost accuracy. Continued for 8 passes, the third found out why (its edit made the model reason in French, where it computes worse) and kept an edit of 27,641 weights that acts only at the start of the final answer. On 780 held-out prompts, final answers in French go from 26.7% to 74.6% on French general questions; English answers do not change, and accuracy on French math moves by −2.8 points (standard error 2.7).

**Teaching instead of repairing**, on Qwen3.5-0.8B with thinking disabled. Five facts the model did not know are recalled on new wordings (2% to 80%), but the model cannot use them in a multiple-choice or a two-step question. An answer format was installed in 65% of the test answers, against the 80% required.

The full record, with every session, control and side effect: [docs/results/](results/), [docs/design/](design/) and the [article](article/draft.md).

## 8. Limits to keep in mind

- **Two models, one repaired flaw each.** Qwen3.5-0.8B on math, DeepSeek-R1-Distill-Qwen-1.5B on the language of its answers. For the first, a solution had been published before we started.
- **One session per setting.** Identical sessions differ by a few points (a standard deviation of 3.8), sometimes by 10 (the two sessions with `wsp branches`: 42.0% and 32.2%).
- **Two set-ups that differ in more than the tools.** In the MIT CSAIL study the authors ran the agent's code; here the agent runs its own commands. The comparison with the study is between two whole set-ups. The sessions with and without `wsp branches` hold the LLM fixed, with two differences left: the tool's help named "Wait" as an example (below), and one of the two sessions without the tool had fewer tools.
- **A reduced protocol** (16,384 tokens, 2 samples) to fit one GPU session. Re-evaluated at 32,768 tokens, five of our edited models move by −0.9 to +5.3 points.
- **Instructions that may steer the agent.** In the math sessions, two sentences of the agent's instructions were written knowing the problem (the answers that finish are mostly correct; an answer "already within reach" that the model does not deliver). Whether they steered the agent was not measured. The DeepSeek and teaching sessions ran with neutral instructions.
- **Tools designed with hindsight.** `wsp branches` and its offline checks were designed knowing the 10-pass Mythos edit, and the form that gives one neuron a new job knowing its 18-pass edit. The DeepSeek result is the only repair for which no solution was known in advance.
- **A hint in the tool's help.** During the two first sessions with `wsp branches`, its built-in help gave "' Wait,But'" as an example of tokens to look for, and the agent read it. The example has since been removed; in the 14 sessions that followed, the agent put "Wait" in its first list of words by itself.
- **Restoring more than improving.** On math, the edits remove an obstacle that hid an ability the model already had: with thinking disabled, the original model solves 46% of MATH-500.
- **Server failures exist.** A Colab A100 once computed wrong results in Triton kernels without any error. `check` now tests for this.

## 9. Where to look

| | |
|---|---|
| [README.md](../README.md) | installation, commands, configurations |
| [docs/phases.md](phases.md) | each step in detail, the agent's tools |
| [docs/results/](results/) | full write-ups of the experiments |
| [docs/design/](design/) | design notes: the selectivity tools, Multi-Start, speed against exploration, the DeepSeek and teaching experiments |
| [docs/cards/](cards/) | the cards of the three published models |
| [docs/article/](article/) | the article draft, in English and French |
| [harness/](../harness/) | the `wsp` tool, the worker, the generation and analysis scripts, the agent's rules |
| [configs/](../configs/) | one file per experiment |
| [tools/analysis/](../tools/analysis/) | the offline checks |
