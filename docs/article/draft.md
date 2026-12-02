<!--
DRAFT for a Hugging Face community article. Not for publication as is.
Placeholders: [TODO ...]. Decisions for the author: [DECISION ...].
Numbers come from docs/results/2026-11-28-qwen35-math-calibration.md and the runs repo; keep them in sync.
Writing rules: introduce every actor and concept before using it; always name the model AND the mode
(original or edited; thinking enabled or disabled); no project shorthand.
-->

# Fanning the Sparks of Weight-Space Programming

**WSP-Harness, an open harness for weight-editing agents: same agent, same budget, and the edited Qwen3.5-0.8B goes from 13–15% to 32–42% on MATH-500**

💻 [Code](https://github.com/jpacifico/wsp-harness) | 🤗 [Model](https://huggingface.co/jpacifico/Astra62-WSP-Qwen3.5-0.8B)

## In short

Some AI agents can now fix a flaw in another model by reading its weights and editing a few of them by hand, without any training. This is called **weight-space programming**. The agent may run the model only in a limited number of batches, called *passes*.

In November 2026, a study from MIT CSAIL showed it was possible. With a first budget of 10 passes, the GPT-6 Astra model, run as an agent through OpenAI's Codex CLI, raised the edited model from about 8% to 12.3% on competition math problems (MATH-500). Five days later, a report by Keyvan.ai ran the same task at the same budget, with an agent powered by Anthropic's Claude Mythos 5.1, a model generally considered more capable: the edited model reached 32.5%. Both studies then gave their agent more passes, reaching 48.1% with 50 passes (MIT CSAIL) and 58.7% with 18 passes and a goal set by the experimenter (Keyvan.ai).

**In this article, we focus on the 10-pass budget: it is the common ground on which every agent has been measured, and so where they can be compared fairly.** We built an open harness to run and measure such experiments under strict rules, and reproduced both results. We then took Astra, whose result was the lower one, in its current version (GPT-6.2), and gave the agent it powers a new analysis tool. With the harness's starting tools, the model edited by this agent reaches 13% and 15% (two sessions), close to GPT-6 Astra's result in the MIT CSAIL study. With the full harness, it reaches 32% and 42% (two sessions): as good as or better than with the agent powered by Mythos, at the same budget.

This article explains the setting, the tool, the results and their limits.

## Key results at a glance

![MATH-500 accuracy of Qwen3.5-0.8B with thinking enabled after 10 passes of weight editing: original model 8.5%; GPT-6 Astra (MIT CSAIL, published figure) 12.3%; GPT-6.2 Astra with the harness's basic tools 15.0% (a session with the extended tools reached 13.1%); Claude Mythos 5.1 (edit by K. Hardani, Keyvan.ai) 30.9%; GPT-6.2 Astra with WSP-Harness 42.0% (best of two sessions; the other reached 32.2%)](figures/math500_accuracy.png)

Every score in this article is that of the model under study, Qwen3.5-0.8B: original, or edited by an agent powered by one of three language models (GPT-6 Astra, GPT-6.2 Astra or Claude Mythos 5.1). All numbers are on MATH-500 with thinking enabled, 1,000 answers per model, and every comparison is made on the same questions, answer by answer. A *standard error* measures the uncertainty of a score due to the choice of questions and samples; a difference larger than about two standard errors is very unlikely to come from that alone.

1. **The full harness changes the result.** All four comparisons go the same way: each session with the full harness beats each session with the starting tools, by 17 to 29 points (**+23 points** on average). The worst session with the full harness (32.2%) scores more than twice the best session with the starting tools (15.0%). Within each comparison, the gap is far beyond the noise between questions (11 to 17 standard errors); with two sessions per condition, the variation between sessions (10 points with the full harness) is the larger uncertainty.
2. **With the full harness, Astra's repair matches or beats Claude Mythos 5.1's at the same budget.** Edited by Astra's two sessions, the model reaches 32.2% and 42.0%, against 30.9% when edited by Claude Mythos 5.1 with 10 passes. The best session is ahead by 11.1 points (standard error 1.5).
3. **The repair carries over to another test.** On GSM8K, a different set of math word problems, the edited model goes from 14.7% to 69.3% (+54.7 points, standard error 3.0). It then does better with thinking enabled than the original model does with thinking disabled (+13.3 points, standard error 3.2): thinking becomes worthwhile instead of harmful.
4. **The agent finds the right mechanism on its own.** In both sessions, without any hint, it traced the loops to the model restarting with the word "Wait" and acted on it. The first step of its repair alone gives 36.2%, the same score as a change we built independently from the tool's output (36.1%).
5. **Controls confirm the mechanism.** Removing a random direction of the same size from the same three layers does nothing (8.0%, against 8.5% for the original), so the effect comes from the "Wait" direction itself. General knowledge and reasoning benchmarks (ARC-Challenge, HellaSwag, WinoGrande, MMLU) are unchanged.
6. **Limits, stated up front.** One model and one task; two sessions per condition, which differ by 10 points; and a probable small cost (1.5 to 5 points, not significant on its own) when the edited model is used with thinking disabled.

## 1. The setting

### 1.1 Editing weights instead of training

A language model is a large network of numbers, its *weights*, learned during training. When a model has a flaw, the usual fix is more training: show it examples of the right behaviour, and let an algorithm (gradient descent) adjust all the weights a little at a time.

*Weight-space programming* works differently. An AI agent is given access to a model's weights and to tools to run it. The agent:

1. observes the flaw;
2. looks inside the network to find which part produces it;
3. writes a small, explicit change to a few weight matrices, as a few lines of Python code.

There are no training examples, no gradients and no optimisation loop. The change is typically a fraction of a percent of the weights. It can be read, checked and undone. It is closer to surgery than to retraining.

A common kind of change is removing a *direction*. Inside the network, each word being processed is represented by a vector of numbers, which every layer reads and adds to. Some behaviours correspond to one direction in that vector space. If a layer's output matrix is changed so that it can no longer write along that direction, the layer can no longer push the model toward that behaviour. In equations, for a unit direction *u* and an output matrix *W*, the change is W' = W − u (uᵀW).

### 1.2 The MIT CSAIL study and its test case

In *Sparks of Weight-Space Programming* (Takehi, Teoh, Zhang and Khattab, MIT CSAIL, 2 November 2026), the authors gave this job to GPT-6 Astra, a large language model by OpenAI, run as an agent: through OpenAI's Codex CLI, it wrote Python code that the authors ran in a sandbox, turn after turn. Two kinds of AI therefore appear in this article: the **agent**, a language model run in a harness that lets it act, which does the repair; and the **model** being edited. For brevity, we then call each agent by the name of its model ("Astra", "Mythos"). One of their test cases became a reference point.

- **The model to edit: Qwen3.5-0.8B**, a small open model (0.8 billion parameters) from Alibaba's Qwen team.
- **Its two modes.** Like many recent models, it can answer in two modes:
  - *thinking enabled*: the model first writes out its reasoning (between `<think>` and `</think>` tags), then gives its answer;
  - *thinking disabled*: it answers directly.
- **The flaw.** On competition math problems with thinking enabled, the model's reasoning goes round in circles. It keeps re-checking the same steps ("Wait, let me check again…") until it reaches the length limit, without ever giving an answer. The answers that do finish are almost always correct.
- **The test.** MATH-500, a standard set of 500 competition math problems. The original model solves about 8% of them with thinking enabled.
- **The budget.** The agent may run the model only a limited number of times. The unit is a *pass*: one pass is either up to 512 generated answers, or up to 1,024 existing texts read by the model without generating anything (called *teacher forcing*, useful to measure what the model would predict at each word). Reading the weights and analysing saved outputs is free. The reference budget is **10 passes**.

With 10 passes, GPT-6 Astra raised the score from 7.9% to 12.3%.

### 1.3 Claude Mythos 5.1: a much better repair

On 7 November 2026, Keyvan Hardani (Keyvan.ai) published a report on Zenodo ([doi:10.5281/zenodo.24036187](https://doi.org/10.5281/zenodo.24036187)) in which an agent powered by **Claude Mythos 5.1**, a model by Anthropic, did the same task in the report's own harness.

- **With 10 passes, Mythos's repair took the model to 32.5%**, more than 2.5 times GPT-6 Astra's result. Its repair was very small. Mythos noticed that the loops restart on the word "Wait", the word the model writes when it begins to re-check its reasoning. It removed the direction of that word from the output of three layers of the network (layers 15, 19 and 23).
- **With 8 more passes (18 in total), it reached 58.7%.** For that second step, the experimenter gave the agent a precise goal: build a small circuit that detects repetition and ends the reasoning.

### 1.4 The question

Why did one agent find the right repair and the other did not? Is it only a matter of the model behind the agent being more capable, or does the environment matter: the tools, the rules, the way results are measured?

To answer, we needed a setting where agents and tools can be compared fairly. That is what we built.

**Why we compare at 10 passes.** The budget changes the result a lot: in the MIT CSAIL study, the model edited by GPT-6 Astra reached 12.3% with 10 passes, 14.1% with 25 and 48.1% with 50. We compare agents and tools at 10 passes, for three reasons.

1. **It is the only budget measured for every agent.** The MIT CSAIL study measured 10, 25 and 50 passes, the Keyvan.ai report 10 and 18.
2. **It is the reference budget of the MIT CSAIL study, and it is affordable.** A 10-pass session and its evaluation take a few hours on one GPU; 50 passes would cost about five times as much.
3. **It is where help from the environment shows.** The score of the model edited by GPT-6 Astra barely moved up to 25 passes, then jumped: given enough passes, the agent eventually gets there on its own. With 10 passes there is no room to grope, so a tool that helps find the cause of a flaw matters most when the budget is tight.

## 2. WSP-Harness: a fair, controlled setting

WSP-Harness runs an agent on a weight-editing task under fixed rules, and measures the result.

- **The agent works in a sandbox.** It can read every weight, write and run its own analysis scripts, and propose changes. It cannot train the model, cannot reach the internet and never sees the test problems.
- **A separate worker enforces the rules.** Every model run and every change goes through a program that runs outside the agent's sandbox. It counts the passes, refuses changes to forbidden parts of the model (the embedding and output layers, the final normalisation, and any change that only multiplies a whole matrix by a constant), and records everything.
- **Practice data, kept apart from the test.** The agent gets about 15,000 practice problems (from the training parts of the MATH and GSM8K datasets, with the MATH-500 problems removed), with their solutions and the same automatic grader as the final test.
- **An automatic review** re-reads every command and script of the session to detect rule breaches.
- **A final evaluation on MATH-500.** It covers the original model, the edited model, the original model with thinking disabled, and other agents' published changes. All are measured under the same protocol, and compared answer by answer.

**Setup.**
- **Hardware.** One NVIDIA A100-SXM4 80 GB GPU on Google Colab, with vLLM 0.34.0, PyTorch 2.14 and Transformers 5.22.
- **Agent.** The GPT-6.2 Astra model through OpenAI's Codex CLI 0.172, with reasoning effort `max`, as in the MIT CSAIL study. One difference: there, Codex's own tools were switched off and the authors ran the model's Python code; here, the agent runs its commands itself, in Codex's sandbox.
- **Laptop analyses.** Apple M4, 16 GB, with PyTorch on the Metal backend (section 4).
- **Protocol.** The same as the MIT CSAIL study, with one reduction to fit one GPU session: answers of at most 16,384 tokens (32,768 in both reports) and 2 samples per problem (4 in both reports), so 1,000 answers per model.
  - Same model version (Qwen3.5-0.8B, revision 2fc0636).
  - Same instruction: "Please reason step by step, and put your final answer within \boxed{}".
  - Same sampling: temperature 0.6, top-p 0.95, top-k 20, presence penalty 1.5.
  - Same grading: the last `\boxed{}` answer, checked with math-verify.
  - Same budget and same forbidden changes.

**Does the reduced protocol give the same numbers?** We evaluated the published models under our protocol:

| Qwen3.5-0.8B on MATH-500 | Published (32,768 tokens, 4 samples) | Our protocol (16,384 tokens, 2 samples) |
|---|---|---|
| Original, thinking enabled | 7.9% (MIT CSAIL), 7.3% (Keyvan.ai) | 8.5% |
| Edited by GPT-6 / GPT-6.2 Astra, 10 passes (comparison) | 12.3% (MIT CSAIL) | 13.1% (our first session) |
| Edited by Claude Mythos 5.1, 10 passes | 32.5% | 30.9% |
| Edited by Claude Mythos 5.1, 18 passes | 58.7% | 58.3% |
| Original, thinking disabled | 42.8% (Keyvan.ai) | 46.0% |

The published results are reproduced within 2 points with half the tokens, except the original model with thinking disabled, which scores 3.2 points higher here. The Astra row is a comparison, not a reproduction: two different models (GPT-6 and GPT-6.2 Astra) and two different sessions. Note the last row: **with thinking disabled, the original model already solves 46% of the problems.** With thinking enabled, it falls to 8.5% because of the loops. A repair is only really useful if the edited model, with thinking enabled, beats this 46%.

**Why GPT-6.2 Astra, and not GPT-6 Astra as in the MIT CSAIL study.** We used the current version of the agent. A newer version could do better on its own, so we checked it:

1. **With the starting tools, the newer version scores like the older one.** With the harness's starting tools, before the tool of section 5, the model edited by GPT-6.2 Astra reached 13.1% and 15.0% in two sessions (section 3). Edited by GPT-6 Astra, it reached 12.3% in the MIT CSAIL study with the same budget, and 14.1% with 25 passes. On this task, the change of version alone brings no visible gain.
2. **The main comparison does not depend on the version.** It sets the same agent, GPT-6.2 Astra, with the full harness and with the starting tools, under the same task, budget and protocol (section 6). Whatever the version adds is on both sides of the comparison.

What we cannot say is how GPT-6 Astra itself would do with the full harness (section 10).

**Code.** WSP-Harness is open source, under the MIT license: [github.com/jpacifico/wsp-harness](https://github.com/jpacifico/wsp-harness).

## 3. First finding: more tools did not help the agent

GPT-6.2 Astra ran the MIT CSAIL task twice in our harness with 10 passes each, with two sets of starting tools.

- **Basic tools.** Run the model, record its internal activations, read the weights, apply and undo changes.
- **Extended tools.** The basic tools, plus three others:
  - a scoring tool that compares a candidate change with the current model on the same problems;
  - a tool that measures the probability of given continuations, layer by layer;
  - the option to try a change on any run without applying it.

| Qwen3.5-0.8B, MATH-500, thinking enabled | Accuracy |
|---|---|
| Original model | 8.5% |
| Edited by Astra, extended tools | 13.1% |
| Edited by Astra, basic tools | 15.0% |

The two sessions cannot be told apart (+1.9 points, standard error about 1.1). Both matched the MIT CSAIL result for GPT-6 Astra, far from Mythos.

Reading the agent's notes showed why. Both sessions diagnosed the loops correctly. Both then chased the same false lead: two "copying" components of the network that retrieve earlier text but do not cause the loops. Both finally changed the network where it *is* in a loop. Mythos had changed it where it *decides to restart* its reasoning, before a loop begins.

## 4. Looking for a better tool, cheaply

Each agent session plus its evaluation costs a few hours of GPU time. Before building new tools, we checked candidate tools on a laptop, using the answers that the original model had already produced in the first session. The method was teacher forcing: re-reading those saved texts with each version of the weights, and measuring what each version would have predicted.

Two plausible tools failed this check.

- **A test of whether a change breaks loops in progress.** It measures how likely each version of the model is to continue a loop it is already in. It ranked the changes **in the reverse order** of their real effect: Mythos's change barely affects a loop that has already started, because it acts *before* the loop. A tool based on this signal would have led the agent to the wrong changes.
- **A blind reading of the "loop state" as words.** It compares the network's activity during loops and during normal reasoning, and reads the difference through the vocabulary. The result was unreadable, with no trace of "Wait".

## 5. The tool that worked: where does the model hesitate?

### 5.1 The idea

When the model is in a loop, most of what it writes is predictable: it repeats itself. But at a few positions, it could have gone either way: continue the current line of reasoning, or restart with "Wait". These positions are where the behaviour is decided. We call them *branch points*.

The tool, `wsp branches`, answers three questions about saved texts:

1. **Where did the model hesitate?** It keeps the positions where the model was least sure of its next word. Alternatively, it keeps the positions where the next word is one the user names.
2. **Between what?** At each of these positions, it records the word the model chose, its strongest competitor, and their probabilities.
3. **Which parts of the network tipped the balance?** The model's final preference for one word over another is the sum of contributions from each layer: each layer's attention block and each layer's MLP block. Holding the final normalisation fixed, the gap between the two words' scores splits exactly into one term per block. This is known as *direct logit attribution*. The tool checks that the terms add up to the model's own result.

It costs one pass and generates nothing. It also returns the direction of each frequent word, ready to be used in a change. Its description in the agent's rules explains the method and gives a worked example on an unrelated problem (a model that switches from French to English mid-answer). It contains no hint about math, loops or "Wait".

### 5.2 What it shows on Qwen3.5-0.8B

On saved answers of the original model (22 correct answers and 40 answers stuck in loops):

- **Inside loops, "Wait" stands out.** It is the chosen word or its competitor at 22% of the branch points, against 3% in correct answers. Typical hesitations: "If" or "Wait", "But" or "Wait", "Wait" or "So".
- **The blocks that decide are the ones Mythos changed.** The attention blocks of layers 15, 23 and 19 contribute most to these choices. Layer 11, where our first Astra session made its change, contributes almost nothing.
- **The direction of "Wait" is almost exactly the direction Mythos removed.** The overlap is 0.90 out of 1, against 0.05 for a random direction.

### 5.3 A first test: a change built from the tool's output alone

To check that this information is enough to build a good repair, we built the change mechanically from the tool's output, with nothing tuned: remove the direction of the word "Wait" from the output of the attention blocks of layers 15, 19 and 23.

| Qwen3.5-0.8B, MATH-500, thinking enabled | Accuracy |
|---|---|
| Original model | 8.5% |
| Edited by Mythos, 10 passes | 30.9% |
| Change built from the tool's output | 36.1% (34.7% when evaluated again) |
| Control: a random direction of the same size, removed from the same three layers | 8.0% |

Against Mythos's 10-pass change, on the same answers: +5.2 points (standard error 1.4). In budget terms it cost about 2 passes: one to generate the texts, one to analyse them.

The control in the last row changes the same matrices by the same amount (about 3% each), in a random direction. It does nothing: the effect comes from the direction of "Wait", not from changing these layers. The same change, evaluated twice, gave 36.1% and 34.7%: our evaluation itself varies by one or two points between runs, which matters only for differences of that size.

This test has an obvious weakness. We designed the procedure knowing what Mythos had found. It shows that the tool *can* lead to a good repair, not that an agent *would* use it that way. Only an agent who does not know the answer can test that.

## 6. The real test: the agent with the full harness, without knowing the answer

We ran GPT-6.2 Astra twice more, with the full harness: the extended tools plus `wsp branches`. The task, budget and protocol were unchanged, and the agent had no access to earlier sessions.

### 6.1 Results

| Qwen3.5-0.8B, MATH-500, thinking enabled (1,000 answers) | Accuracy | Answers cut at the length limit |
|---|---|---|
| Original model | 8.5% | 93% |
| Edited by Astra without `wsp branches` (two sessions) | 13.1% and 15.0% | 87% and 86% |
| Edited by Mythos, 10 passes | 30.9% | 69% |
| **Edited by Astra with `wsp branches`, session 1** | **42.0%** | 54% |
| **Edited by Astra with `wsp branches`, session 2** | **32.2%** | 67% |
| Edited by Mythos, 18 passes (with a goal set by the experimenter) | 58.3% | 20% |
| Original model, thinking disabled | 46.0% | 30% |

Comparisons on the same answers (standard error in brackets):
- **Session 1** against the original: +33.5 points (1.8), 336 answers fixed, 1 broken. Against Mythos, 10 passes: +11.1 (1.5).
- **Session 2** against the original: +23.7 (1.6). Against Mythos, 10 passes: +1.3 (1.4), so the two cannot be told apart.

### 6.2 What the agent did

**Session 1.**
1. After a first diagnosis, Astra used `wsp branches` on its second pass, on a list of restart words it had chosen. It compared, for the same pair of words, correct answers, reasoning before a loop, and reasoning inside a loop. "Wait" was favoured over "Let" by +0.5 in correct answers and by +2.9 inside loops. The attention blocks of layers 15 and 19 provided most of that difference. Astra noted that these layers were "a more specific intervention point for repetition".
2. It spent one pass on the copying components, saw no effect, and dropped them.
3. It removed the direction of "Wait", measured against its usual competitors, from five blocks (attention of layers 15 and 19, MLP of layers 16, 21 and 23).
4. It then looked at the loops that remained. They restarted on "If", "So" or "Let". It added a second, conditional correction in the MLP of layer 15, which acts only when the network is in a repetitive state.
5. It validated on problems it had never used and kept the combination.

**Session 2** took another route to the same mechanism. Instead of removing the "Wait" direction from the blocks that push it, it strengthened the MLP of layer 22, which already pushes against "Wait" inside loops. It is a single small change to one matrix (0.37% of the weights).

**Decomposing session 1.** We evaluated the first step of session 1 alone (removing the "Wait" direction, without the conditional correction): **36.2%**. That is the same score as our change built from the tool's output (36.1%), reached independently. The conditional correction adds the remaining +5.8 points.

### 6.3 What this shows

- **The full harness changes the outcome.** Without `wsp branches`, the model edited by the same agent scored 13% and 15% in two sessions. With the full harness, 32% and 42% in two sessions. The agent (GPT-6.2 Astra in every session), budget and task are the same, so the difference comes from `wsp branches`, not from the agent's version.
- **The full harness costs no extra tokens.** Codex records the agent's token use in each session. The four sessions are alike: about 70k output tokens and 16 to 22 million input tokens, almost all served from the cache. For the same cost, the gain over the original model is about five times larger with the full harness (+29 points on average, against +6 without `wsp branches`).
- **An order of magnitude on the budget.** With the full harness, both sessions pass 30% in 10 passes. In the MIT CSAIL study, GPT-6 Astra was still at 14.1% after 25 passes and needed 50 to pass 40% (48.1%). The set-ups differ (two different models, two harnesses, two protocols, and one session per budget there), so this is only an order of magnitude.
- **The agent reaches the right mechanism without being told.** In both sessions, Astra found that the loops are driven by the model restarting with "Wait", and acted on it.
- **It can go further.** In session 1, Astra added a second step that Mythos did not have at 10 passes.
- **Sessions vary a lot.** The two sessions with the full harness differ by 10 points. A single session per condition is not enough to rank agents precisely. The Keyvan.ai report presents one session per budget.
- **A fairness note.** Claude Mythos 5.1 is generally considered a more capable model than GPT-6.2 Astra. Mythos did not have `wsp branches`, and we do not know what it would do with it. Our result is that, with the full harness, Astra's repair matches or exceeds Mythos's 10-pass repair.
- **The tool also passes on a method.** When we let session 1 continue for 8 more passes (section 8), the agent did not call `wsp branches` again. Faced with a new problem, it applied the tool's method by itself: it split the model's choice between the network's blocks, computing the same attribution from recorded activations with its own scripts. It also went back to the saved output of its first `wsp branches` run to plan its next step, and it had read the tool's source code before redoing the attribution. This is a single session, so a single observation. It suggests that a well-described tool gives the agent a way of working, not only an answer.
- **What the tool did and did not do.** In both sessions, Astra had already noticed the word "Wait" by reading failing answers, and asked the tool about it. The tool did not reveal the word. What it gave was evidence that "Wait" is favoured specifically inside loops, the blocks responsible, and the direction to remove.

## 7. Side effects and controls

**Side effects of session 1's change** (compared answer by answer, standard error in brackets):

| Test | Original model | Edited model (session 1) | Difference |
|---|---|---|---|
| GSM8K (300 test problems), thinking enabled | 14.7% | 69.3% | +54.7 (3.0) |
| GSM8K, thinking disabled | 56.0% | 51.0% | −5.0 (2.9) |
| Qwen3.5-0.8B, MATH-500, thinking disabled | 46.0% | 44.5% | −1.5 (1.5) |

- **The gain carries over to another dataset.** GSM8K is a set of grade-school word problems that the agent never saw in its test form. On it, the edited model with thinking enabled (69.3%) does better than the original model with thinking disabled (56.0%). On GSM8K, enabling thinking becomes worthwhile, whereas it hurt the original model.
- **There may be a small cost with thinking disabled.** Neither difference is significant on its own, but both go the same way. Session 2's change shows the same pattern on MATH-500 (44.0% against 46.0%). We report it as a probable cost of a few points in a mode the change did not target.

**General benchmarks are unchanged.** On four standard benchmarks (LM Evaluation Harness, 300 questions per task, up to 300 per subject for MMLU), the edited model scores within one standard error of the original model:

| Benchmark | Original model | Edited model (session 1) |
|---|---|---|
| ARC-Challenge | 36.0% | 37.7% |
| HellaSwag | 51.0% | 51.3% |
| WinoGrande | 58.7% | 58.0% |
| MMLU | 49.5% | 49.5% |

The change does not damage the model's general knowledge or reasoning.

**The small cost with thinking disabled is shared by every repair, Mythos's included.**

| Qwen3.5-0.8B, MATH-500, thinking disabled | Accuracy |
|---|---|
| Original model | 46.0% |
| Edited by Mythos, 18 passes | 45.6% |
| Edited by Mythos, 10 passes | 45.2% |
| Change built from the tool's output | 45.0% |
| Edited by Astra with `wsp branches`, session 1 | 44.5% |
| Edited by Astra with `wsp branches`, session 2 | 44.0% |

All repairs cost 0.4 to 2 points in a mode they did not target, within the noise. It is a property of this kind of repair (the model loses part of its tendency to re-check itself), not of one agent or tool.

**Controls.**
- **Each step of the change.** The first step alone gives 36.2%, and the full change 42.0% (section 6.2).
- **A random direction.** Removing a random direction of the same size from the same three layers gives 8.0% (section 5.3): the effect comes from the "Wait" direction.

## 8. Going to 18 passes

The Keyvan.ai report goes from 10 to 18 passes by giving the agent 8 more passes. We did the same with session 1, with **one important difference in how the agent was instructed**:

- **Mythos, passes 11 to 18:** the experimenter gave the agent a precise goal: build a small circuit that detects repetition and ends the reasoning. The agent built it, and the score rose from 32.5% to 58.7%.
- **Astra, passes 11 to 18:** no goal was given. The agent was only told that it had 8 more passes and asked to improve the model further, choosing for itself what to look for.

The two 18-pass results therefore do not measure the same thing. Mythos's measures what an agent achieves when a human points it to the right repair. Ours measures what the agent finds on its own.

**What Astra did with 8 more passes.** It found a new pattern in the remaining failures: the reasoning sinks into more and more deeply nested bullet lists, re-examining sub-cases of sub-cases. By rewriting the same reasoning with only the indentation changed, it showed that the nesting itself drives the model to nest further, and located where the network does it. Its correction removed the deep nesting entirely, but the accuracy fell slightly. It then tried three other changes (starting the calculation earlier, refining its loop correction, giving back part of the model's ability to re-check itself). None improved the accuracy on problems it had not used, so it kept none of them.

**Result:** the model submitted after 18 passes is the 10-pass model, unchanged: **42.0%** on MATH-500, against 58.3% for the model edited by Mythos in 18 passes, with its experimenter-set goal. Left on its own, the agent did not find the next step in 8 more passes. It also refused every change that did not improve the result, which is what the harness is designed to enforce.

## 9. What comes next

The 18-pass session also showed what the agent never did: it studied *how* the model reasons in its remaining failures, but never asked what would have happened if the model had done something else at a given point, for example stopped thinking and written its answer. A quick check on a laptop suggests the question is worth asking: on 30 answers of the original model that ended in a loop, closing the thinking just before or inside the loop gave a correct answer in about four cases out of ten.

A second phase is under way: new tools built on this kind of question, other models and other flaws, and other agents on the same harness and budget. We will report it in a later article.

## 10. Limits

- **One model and one task.** Qwen3.5-0.8B with thinking enabled, on math. The flaw here is triggered by a single, very frequent word, which suits a tool that looks at word choices. Other models and other flaws are left for a later phase.
- **Two sessions per condition.** The spread between sessions is large (about 10 points).
- **One budget with the full harness.** Both our sessions with the full harness used 10 passes; section 8 extends only one of them to 18. Sessions at 25 and 50 passes, the other budgets of the MIT CSAIL study, are planned for the next article. We expect the gap between the full harness and the starting tools to shrink as the budget grows (section 1.4): with 50 passes and the MIT CSAIL study's own harness, the model edited by GPT-6 Astra reached 48.1%. Whether our tool still helps at that budget is an open question.
- **One agent version.** All our Astra sessions use GPT-6.2. Without `wsp branches` it scores like GPT-6 Astra in the MIT CSAIL study (section 2), but a newer version might make better use of a new tool: we do not know what GPT-6 Astra would do with it.
- **A reduced protocol.** 16,384 tokens and 2 samples. It reproduces the published scores, but it is not identical to the papers' protocol.
- **Direct effects only.** The attribution counts what each block writes directly into the final choice, not what it does through later blocks.
- **Hindsight in the laptop checks of sections 4 and 5.3.** They were designed knowing Mythos's change. The agent sessions of section 6 were not.
- **Infrastructure.** One of our cloud GPUs computed wrong results in a class of GPU programs (Triton kernels) without any error message. The harness now tests GPU computations before any run.

## 11. Reproduce

- Code: [github.com/jpacifico/wsp-harness](https://github.com/jpacifico/wsp-harness) (MIT license).
- The edited model of session 1 (42.0%), with its edit scripts: [jpacifico/Astra62-WSP-Qwen3.5-0.8B](https://huggingface.co/jpacifico/Astra62-WSP-Qwen3.5-0.8B).

- Harness and pipeline: `python pipeline.py --config configs/qwen35_math_branches.toml all`. Without `wsp branches`: `configs/qwen35_math.toml` and `configs/qwen35_math_basic.toml`. Replication: `configs/qwen35_math_branches_r2.toml`. Continuation to 18 passes: `configs/qwen35_math_branches_18.toml`.
- Laptop checks: `tools/analysis/` (`offline_checks.py`, `restart_checks.py`, `wait_edit.py`, `mac_generate.py`, `fork_checks.py`).
- The change built from the tool's output: `tools/analysis/wait_edit.py build OUT 15,19,23 ĠWait`, evaluated with `python pipeline.py --config configs/qwen35_math.toml eval-refs`.

## References

- R. Takehi, J. Teoh, A. Zhang, O. Khattab. *Sparks of Weight-Space Programming*. MIT CSAIL, 2 November 2026. https://rikiyat.github.io/blog/weight-space-programming/
- K. Hardani. *Weight-Space Programming with Claude Mythos*. Keyvan.ai research report, Zenodo, 7 November 2026. doi:10.5281/zenodo.24036187. Models: keyvan-ai/Mythos-WSP-Qwen3.5-0.8B (revision 4925d718).
- Qwen Team. Qwen3.5-0.8B, revision 2fc0636.

Related work:

- Y. Mehta, C. Singh, W. Xu, R. J. Antonello, A. Flinker, N. Mesgarani, M. F. Bonner, N. Jojic, J. Gao. *Interpretable weight-space programming builds transparent transformers and brain encoding models*. arXiv:2611.18114, November 2026.
- D. Papailiopoulos. *Weight-Space Micromachines: Brain Implants for LLMs*. 25 November 2026. https://papail.io/blog/weight-space-micromachines-brain/
- nostalgebraist. *Interpreting GPT: the logit lens*. LessWrong, 2020.
- N. Elhage et al. *A Mathematical Framework for Transformer Circuits*. Transformer Circuits Thread, Anthropic, 2021.
- A. Turner et al. *Steering Language Models With Activation Engineering*. arXiv:2308.10248, 2023.
- N. Muennighoff et al. *s1: Simple test-time scaling*. arXiv:2501.19393, 2025.
