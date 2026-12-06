<!--
Source of the Hugging Face article https://huggingface.co/blog/jpacifico/fanning-the-sparks-of-weight-space-programming
Numbers come from docs/results/ (2026-11-28-qwen35-math-calibration.md, 2026-12-03-budget-series.md), docs/design/ and
the runs repo; keep them in sync.
Writing rules: introduce every actor and concept before using it; always name the model AND the mode
(original or edited; thinking enabled or disabled); no project shorthand.
Rework in progress (2026-12-06): the text down to the end of section 2 is the new version; sections 3 to 12 below
are still the text of 2026-12-02 and are being rewritten (new plan: 3 the tool, 4 the budget with MIT CSAIL's agent
model, 5 a newer agent model and a hidden cost, 6 from a matrix to one neuron, 7 where it does not work yet,
8 limits, 9 what comes next, conclusion, reproduce, references).
-->

# Fanning the Sparks of Weight-Space Programming

**WSP-Harness, an open harness for weight-editing agents. With the same agent model and the same 10-pass budget as the MIT CSAIL study, the edited Qwen3.5-0.8B goes from 12% to 40% on MATH-500. My best session reaches 51%.**

💻 [Code](https://github.com/jpacifico/wsp-harness) | 🤗 [Model](https://huggingface.co/jpacifico/Astra62-WSP-Qwen3.5-0.8B)

## In short

Some AI agents can now fix a flaw in another model by reading its weights and editing a few of them by hand, without any training. This is called **weight-space programming**. The agent may run the model only in a limited number of batches, called *passes*.

In November 2026, a study from MIT CSAIL showed it was possible. With a first budget of 10 passes, the GPT-6 Astra model, run as an agent through OpenAI's Codex CLI, raised the edited model from about 8% to 12.3% on competition math problems (MATH-500). Five days later, a report by Keyvan.ai ran the same task at the same budget, with an agent powered by Anthropic's Claude Mythos 5.1: the edited model reached 32.5%. Both studies then gave their agent more passes, reaching 48.1% with 50 passes (MIT CSAIL) and 58.7% with 18 passes and a goal set by the experimenter (Keyvan.ai).

**I built WSP-Harness, an open harness to run and measure such experiments under strict rules, and used it to ask a practical question: under which conditions does a weight-editing agent succeed?** I ran the task of the MIT CSAIL study many times, changing one thing at a time.

- **The harness.** With the study's own agent model (GPT-6 Astra) and its budgets, the edited model reaches 39.9% with 10 passes and 36.2% with 25, against 12.3% and 14.1% in the study. With 50 passes it is the other way round: 24.4%, against 48.1%.
- **One tool.** In a controlled comparison (same agent model, same 10 passes), one analysis tool changes the outcome. `wsp branches` shows where the model hesitates between two words and which blocks of the network tip the balance: the edited model reaches 13% and 15% without it, 32% and 42% with it.
- **A newer agent model.** With GPT-6.2 Astra, the edited model reaches 47.4% in 10 passes, the level the MIT CSAIL study reached in 50. But this edit costs 14 points when the model is used with thinking disabled: a cost the agent could not see, and that my evaluation shows.
- **A finer edit.** Given tools to build an edit that acts only in a chosen situation, the agent replaced the weights of a single neuron. The edited model reaches 51.1% on MATH-500 and 67.4% on a second math test, GSM8K, with no measurable cost elsewhere. It is my best session, and the model I publish.
- **A second model, a flaw nobody had solved.** DeepSeek-R1-Distill-Qwen-1.5B, asked in French, often answers in English. After rejecting its own repair three times because it cost accuracy, the agent found out why, and built an edit of 27,641 weights: on questions it never saw, French final answers go from 27% to 75% on general questions, with English untouched and no measurable loss of accuracy.

This article explains the setting, the harness, these results and their limits.

## Key results at a glance

<!-- A second figure (by pass budget, with the 18-pass model) will follow. -->
![MATH-500 accuracy of Qwen3.5-0.8B with thinking enabled after 10 passes of weight editing: original model 8.5%; GPT-6 Astra (MIT CSAIL, published figure) 12.3%; GPT-6.2 Astra with the harness's basic tools 15.0% (a session with the extended tools reached 13.1%); Claude Mythos 5.1 (edit by K. Hardani, Keyvan.ai) 30.9%; GPT-6 Astra in WSP-Harness 39.9%; GPT-6.2 Astra in WSP-Harness 47.4%](figures/math500_accuracy.png)

Every score in this article is that of the model under study, Qwen3.5-0.8B: original, or edited by an agent powered by one of three language models (GPT-6 Astra, GPT-6.2 Astra or Claude Mythos 5.1). Unless stated otherwise, numbers are on MATH-500 with thinking enabled, 1,000 answers per model, and every comparison within my protocol is made on the same questions. Published scores are labelled as such. A *standard error* measures the uncertainty of a score due to the choice of questions and samples; a difference larger than about two standard errors is very unlikely to come from that alone. It says nothing about the variation between agent sessions: unless stated otherwise, each setting was run once.

1. **Same agent model, same budget, another harness.** GPT-6 Astra is the agent model of the MIT CSAIL study. In WSP-Harness, the model it edits scores higher with 10 and 25 passes, and lower with 50. GSM8K and IFEval show the same pattern (section 4).

   | Budget | MIT CSAIL study (published) | WSP-Harness | WSP-Harness, at the study's token limit |
   |---|---|---|---|
   | 10 passes | 12.3% | 39.9% | 43.3% |
   | 25 passes | 14.1% | 36.2% | 39.4% |
   | 50 passes | 48.1% | 24.4% | not measured |

2. **One tool changes the outcome.** With 10 passes and the same agent model (GPT-6.2 Astra), the edited model scores 13.1% and 15.0% without `wsp branches`, and 32.2% and 42.0% with it. Each session with the tool beats each session without it, by 17 to 29 points. Both match or beat the published 10-pass edit by Claude Mythos 5.1 (30.9% under my protocol).
3. **A newer agent model goes further, at a cost it could not see.** With GPT-6.2 Astra and the current harness, 10 passes give 47.4% (48.2% at the token limit of the MIT CSAIL study, which reached 48.1% with 50 passes: a tie, with a newer agent model). But with thinking disabled, this edited model falls to 31.9% on MATH-500, against 46.0% for the original. The agent had no way to see that cost. The harness's final evaluation shows it.
4. **A finer edit: the weights of one neuron.** I continued that session for 8 passes, with two more tools and no goal given. The agent replaced the weights of a single neuron, which pushes the model to end its reasoning when it re-opens a calculation. MATH-500 goes from 47.4% to 51.1% (+3.7 points, standard error 1.4) and GSM8K from 60.1% to 67.4% (+7.3, standard error 1.0). IFEval and the scores with thinking disabled do not move. The form of this edit was described to the agent by the harness (section 6). The resulting model is [published](https://huggingface.co/jpacifico/Astra62-WSP-Qwen3.5-0.8B).
5. **A second model and flaw: DeepSeek-R1-Distill-Qwen-1.5B answering in English to French prompts.** No solution had been published, and the agent's instructions were neutral. On 780 test prompts, the share of French final answers rises from 26.7% to 74.6% on French general questions (+46.7 points, standard error 8.4) and from 67.6% to 77.1% on French math problems (+9.0, standard error 2.8). English answers and English accuracy do not change; accuracy on French math moves by −2.8 points (standard error 2.7), within the noise (section 7).
6. **Sessions vary, so I measured by how much.** Four identical 11-pass sessions (GPT-6 Astra) gave 30.8%, 35.3%, 38.1% and 39.4%: a standard deviation of 3.8 points. A difference of a few points between two sessions says nothing. The gaps of results 1 and 2 are several times larger.
7. **Limits, stated up front.** One validated task per model, two models. One session per setting. In the math sessions, two sentences of the agent's instructions may steer it toward the solution, and several tools were designed knowing the published edits (section 8). And these edits restore an ability the model already had: with thinking disabled, the original model solves 46.0% of MATH-500.

## 1. The setting

### 1.1 Editing weights instead of training

A language model's behaviour is set by its weights, learned during training. When a model has a flaw, the usual fix is more training: show it examples of the right behaviour, and let gradient descent adjust all the weights a little at a time.

*Weight-space programming* works differently. An AI agent is given access to a model's weights and to tools to run it. The agent:

1. observes the flaw;
2. looks inside the network to find which part produces it;
3. writes a small, explicit change to a few weight matrices, as a few lines of Python code.

In the setting studied here, there is no gradient-based training and no automated weight-fitting loop: examples serve to diagnose and to evaluate, not to train. The change touches a few weight matrices, a few percent of the weights at most. It can be read, checked and undone. It is closer to surgery than to retraining.

Weight-space programming does not rule out gradients as such. Like the MIT CSAIL study presented below, I forbid them here, to isolate what an agent can do from the weights alone.

A common kind of change is removing a *direction*. Inside the network, each word being processed is represented by a vector, which every layer reads and adds to. Some behaviours correspond to one direction in that vector space. If a layer's output matrix is changed so that it can no longer write along that direction, the layer can no longer push the model directly toward that behaviour (other layers still can). In equations, for a unit direction *u* and an output matrix *W*, the change is W' = W − u (uᵀW). This kind of change acts at every word. Section 6 presents a second kind, which acts only in a chosen situation: giving one neuron a new job.

### 1.2 The MIT CSAIL study and its test case

In *Sparks of Weight-Space Programming* (Takehi, Teoh, Zhang and Khattab, MIT CSAIL, 2 November 2026), the authors gave this job to GPT-6 Astra, a large language model by OpenAI, run as an agent: through OpenAI's Codex CLI, it wrote Python code that the authors ran in a sandbox, turn after turn. Two kinds of AI therefore appear in this article: the **agent**, a language model run in a harness that lets it act, which does the repair; and the **model** being edited. For brevity, I then call each agent by the name of its model ("Astra", "Mythos"). One of their test cases became a reference point.

- **The model to edit: Qwen3.5-0.8B**, a small open model (0.8 billion parameters) from Alibaba's Qwen team.
- **Its two modes.** Like many recent models, it can answer in two modes:
  - *thinking enabled*: the model first writes out its reasoning (between `<think>` and `</think>` tags), then gives its answer;
  - *thinking disabled*: it answers directly.
- **The flaw.** On competition math problems with thinking enabled, the model's reasoning goes round in circles. It keeps re-checking the same steps ("Wait, let me check again…") until it reaches the length limit, without ever giving an answer. The answers that do finish are almost always correct.
- **The tests.** MATH-500, a standard set of 500 competition math problems: the original model solves about 8% of them with thinking enabled. The study also reports GSM8K (grade-school word problems) and IFEval (following formatting instructions).
- **The budget.** The agent may run the model only in a limited number of batches, called *passes*: one pass is either up to 512 generated answers, or up to 1,024 existing texts read by the model without generating anything (called *teacher forcing*, useful to measure what the model would predict at each word). Reading the weights and analysing saved outputs is free. The study measured three budgets: 10, 25 and 50 passes.

On MATH-500, GPT-6 Astra raised the score from 7.9% to 12.3% with 10 passes, 14.1% with 25 and 48.1% with 50.

### 1.3 Claude Mythos 5.1: a much better repair

On 7 November 2026, Keyvan Hardani (Keyvan.ai) published a report on Zenodo ([doi:10.5281/zenodo.24036187](https://doi.org/10.5281/zenodo.24036187)) in which an agent powered by **Claude Mythos 5.1**, a model by Anthropic, did the same task in the report's own harness.

- **With 10 passes, Mythos's repair took the model to 32.5%**, more than 2.5 times GPT-6 Astra's result at that budget. Its repair was very small. Mythos noticed that the loops restart on the word "Wait", the word the model writes when it begins to re-check its reasoning. It removed three directions tied to that word from the attention output of three layers of the network (layers 15, 19 and 23).
- **With 8 more passes (18 in total), it reached 58.7%.** For that second step, the experimenter gave the agent a precise goal: build a small circuit that detects repetition and ends the reasoning. This result shows what the model can reach. It does not show what an agent finds on its own, and I never use it as a comparison between agents.

### 1.4 The question

Why did one agent find the right repair and the other did not? Is it only a matter of the model behind the agent being more capable, or does the environment matter: the tools, the rules, the way results are measured? It could also be ordinary variation from one session to the next.

In the response to comments they added on 12 November, Takehi et al. expect weight-space programming to progress partly by composing and improving techniques from interpretability research. That is the idea I test: my tools package known interpretability techniques so that an agent can use them.

My subject is therefore practical: **how can agents carry out applied interpretability, and under which conditions do they succeed?** To answer, I needed a setting where one condition changes at a time, with the same task, the same rules and the same final evaluation. That is what I built (section 2). I then changed four things, one at a time:

1. **the tools** given to the agent, at a fixed budget of 10 passes (section 3);
2. **the pass budget**, with the agent model of the MIT CSAIL study and its three budgets, 10, 25 and 50 passes (section 4);
3. **the version of the agent model** (section 5);
4. **the kind of edit** the agent can write (section 6).

Section 7 repeats the experiment on a second model and a flaw whose solution nobody knew, and section 8 states the limits.

## 2. WSP-Harness: a fair, controlled setting

WSP-Harness runs an agent on a weight-editing task under fixed rules, and measures the result.

- **The agent works in a sandbox.** It can read every weight, write and run its own analysis scripts, and propose changes. It cannot train the model, cannot reach the internet and is never given the test problems.
- **Tools to look inside the model.** The agent can run the model on practice problems, record its internal activations, measure the probability of a given continuation, and compare a candidate change with the current model on the same problems. The tools added during the study are presented with the results they produced (sections 3 and 6).
- **A separate worker enforces the rules.** Every model run and every change goes through a program that runs outside the agent's sandbox. It counts the passes, refuses changes to forbidden parts of the model (the embedding and output layers, the final normalisation, and any change that only multiplies a whole matrix by a constant), and records everything.
- **Practice data, kept apart from the test.** The agent gets about 15,000 practice problems (from the training parts of the MATH and GSM8K datasets, with the MATH-500 problems removed), with their solutions and the same automatic grader as the final test.
- **An automatic review** re-reads every command and script of the session to detect rule breaches.
- **A final evaluation the agent never sees.** MATH-500, the full GSM8K test set and IFEval, for the original and the edited model, with thinking enabled and with thinking disabled, plus four general benchmarks. All models are measured under the same protocol, and compared on the same questions.

**Setup.**
- **Hardware.** One NVIDIA A100-SXM4 80 GB GPU on Google Colab, with vLLM 0.34.0 and PyTorch 2.14.
- **Agents.** The GPT-6 Astra and GPT-6.2 Astra models through OpenAI's Codex CLI (versions 0.172 and 0.173), with reasoning effort `max`, as in the MIT CSAIL study. One difference: there, Codex's own tools were switched off and the authors ran the model's Python code; here, the agent runs its commands itself, in Codex's sandbox.
- **Protocol.** The same as the MIT CSAIL study, with two reductions to fit one GPU session: answers of at most 16,384 tokens (32,768 in both reports) and, on MATH-500, 2 samples per problem (4 in both reports), so 1,000 answers per model. GSM8K (1,319 problems) and IFEval (541 prompts) use 2 samples, as in the study.
  - Same model version (Qwen3.5-0.8B, revision 2fc0636).
  - Same instruction: "Please reason step by step, and put your final answer within \boxed{}".
  - Same sampling: temperature 0.6, top-p 0.95, top-k 20, presence penalty 1.5.
  - Same grading: the last `\boxed{}` answer, checked with math-verify.
  - Same forbidden changes.
- **My added controls.** The same three tests with thinking disabled (Qwen's sampling settings for that mode, answers of at most 8,192 tokens), and four general benchmarks (ARC-Challenge, HellaSwag, WinoGrande, MMLU). An edit made for the thinking mode has nothing to repair there: any difference with the original model measures its side effects.

**Does the reduced protocol give the same numbers?** I evaluated the original model and the published edits under my protocol:

| Qwen3.5-0.8B | Published (32,768 tokens) | My protocol (16,384 tokens) |
|---|---|---|
| Original, thinking enabled, MATH-500 | 7.9% (MIT CSAIL), 7.3% (Keyvan.ai) | 8.5% |
| Original, thinking enabled, GSM8K | 13.8% (MIT CSAIL) | 13.6% |
| Original, thinking enabled, IFEval | 21.0% (MIT CSAIL) | 20.1% |
| Edited by Claude Mythos 5.1, 10 passes, MATH-500 | 32.5% | 30.9% |
| Edited by Claude Mythos 5.1, 18 passes, MATH-500 | 58.7% | 58.3% |
| Original, thinking disabled, MATH-500 | 42.8% (Keyvan.ai) | 46.0% |

The published Mythos edits score within 2 points of their published values with half the tokens. The original model with thinking disabled scores 3.2 points higher here than in the Keyvan.ai report; an independent replication of the MIT CSAIL experiments (shapor, see References) reports 45.2%, close to my figure. Note the last row: **with thinking disabled, the original model already solves 46% of the problems.** With thinking enabled, it falls to 8.5% because of the loops. An important milestone for a repair is for the edited model, with thinking enabled, to beat this 46%.

**A check at the full token limit.** Five of my edited models were also evaluated on MATH-500 at 32,768 tokens. Their scores move by −0.9 to +3.4 points. My main figures are always at 16,384 tokens, a rule set before the results; they are, if anything, slightly below what the published protocol would give. Most answers cut at 16,384 tokens are loops, not long solutions: with twice the room, very few of them finish.

**Two agent models.**
- **GPT-6 Astra** is the agent model of the MIT CSAIL study. My sessions with it differ from the study's by the harness, not by the agent model (section 4).
- **GPT-6.2 Astra** was the current version when I started. I used it to compare tools (section 3) and for the later sessions (sections 5 and 6).

**A harness that changed during the study.** The sessions of section 3 ran in the first version of the harness. The later sessions ran in the current one, which adds a tool to test "what if the model had written something else here?" on saved answers (`wsp fork`). Section 6 adds two more tools. Each section says which tools the agent had.

**Code.** WSP-Harness is open source, under the MIT license: [github.com/jpacifico/wsp-harness](https://github.com/jpacifico/wsp-harness).

## 3. First condition: the tools

I started where the two published studies meet: a budget of 10 passes. The agent model is GPT-6.2 Astra in every session of this section. Only the tools change.

### 3.1 Without the right tool: 13% and 15%

Two sessions ran with the harness's starting tools.

- **Basic tools.** Run the model, record its internal activations, read the weights, apply and undo changes.
- **Extended tools.** The basic tools, plus a scoring tool that compares a candidate change with the current model on the same problems, a tool that measures the probability of given continuations layer by layer, and the option to try a change on any run without applying it.

The edited model reached 15.0% with the basic tools and 13.1% with the extended ones. The two sessions cannot be told apart (standard error about 1.1), and both are close to the MIT CSAIL result for GPT-6 Astra (12.3%).

The agent's notes suggest why. Both sessions diagnosed the loops correctly. Both then changed the network where it *is* in a loop: they measured a "repetition state" in the activations and acted against it. The published Mythos edit had changed the network where it *decides to restart* its reasoning, before a loop begins. More tools of the same kind did not help the agent find that place.

### 3.2 The tool: where does the model hesitate?

When the model is in a loop, most of what it writes is predictable: it repeats itself. But at a few positions, it could have gone either way: continue the current line of reasoning, or restart with "Wait". I call these positions *branch points*. They are candidate places to intervene.

The tool, `wsp branches`, answers three questions about saved texts:

1. **Where did the model hesitate?** It keeps the positions where the model was least sure of its next word, or the positions where the next word is one the agent names.
2. **Between what?** At each of these positions, it records the word the model chose, its strongest competitor, and their probabilities.
3. **Which parts of the network tipped the balance?** The model's final preference for one word over another is a sum of contributions, one per block of the network (each layer has an attention block and an MLP block). The tool computes each block's share and checks that the shares add up to the model's own result. This is a classic interpretability technique, *direct logit attribution*. It counts what each block writes directly, not what it causes through later blocks.

It costs one pass and generates nothing. It also returns the direction of each frequent word, ready to be used in a change (section 1.1). Its description in the agent's instructions explains the method with a worked example on an unrelated problem, and mentions neither math nor "Wait".

**A cheap check before spending GPU time.** Each agent session costs a few hours of GPU. Before giving a tool to the agent, I tried candidate tools on a laptop, on answers the original model had already produced. Two plausible tools failed this check; one of them ranked known changes in the reverse order of their real effect, and would have misled the agent. On the same answers, `wsp branches` showed that "Wait" is the chosen word or its competitor at 22% of the branch points inside loops, against 3% in correct answers. A change built mechanically from its output (remove the direction of "Wait" from the three blocks that push it most) took the edited model to 36.1%. Removing a random direction of the same size from the same blocks did nothing (8.0%).

This check has an obvious weakness: I designed it knowing what Mythos had found. It shows that the tool *can* lead to a good repair, not that an agent *would* use it that way.

### 3.3 The comparison

I ran GPT-6.2 Astra twice more, with the extended tools plus `wsp branches`. The task, budget and protocol were unchanged. The agent had no internet access and was forbidden to read earlier sessions; the automatic review found no such read.

| Qwen3.5-0.8B, MATH-500, thinking enabled, edits made in 10 passes | Accuracy | Answers cut at the length limit |
|---|---|---|
| Original model (no edit) | 8.5% | 93% |
| Edited by GPT-6 Astra (MIT CSAIL study, published figure\*) | 12.3% | 87% |
| Edited by GPT-6.2 Astra, without `wsp branches` (two sessions) | 13.1% and 15.0% | 87% and 86% |
| Edited by Claude Mythos 5.1 (Keyvan.ai edit, re-evaluated here; 32.5% published) | 30.9% | 69% |
| **Edited by GPT-6.2 Astra, with `wsp branches`, session 1** | **42.0%** | 54% |
| **Edited by GPT-6.2 Astra, with `wsp branches`, session 2** | **32.2%** | 67% |

\* Published under the MIT CSAIL protocol (32,768 tokens, 4 samples per problem), not re-measured here. Every other row is measured under my protocol.

On the same questions (standard error in brackets):
- **Session 1** against the original: +33.5 points (1.8), with 336 answers fixed and 1 broken. Against Mythos's 10-pass edit: +11.1 (1.5).
- **Session 2** against the original: +23.7 (1.6). Against Mythos's 10-pass edit: +1.3 (1.4), so the two cannot be told apart.

**What the agent did.** In session 1, it used `wsp branches` on its second pass, on a list of restart words it had chosen. It found that "Wait" is favoured over "Let" far more inside loops than in correct answers, and which blocks provide the difference. It removed the direction of "Wait" from five blocks, then added a second, conditional correction for the loops that remained. The first step alone gives 36.2%, close to my mechanical change (36.1%); the second adds the rest. Session 2 took another route to the same mechanism: instead of removing the "Wait" direction from the blocks that push it, it strengthened a block that already pushes against it.

**Side effects of session 1's edit.** On 300 test problems of GSM8K, the edited model goes from 14.7% to 69.3%. With thinking disabled, it loses 1.5 points on MATH-500 (standard error 1.5): a small cost, if any. Four general benchmarks show no measurable change.

### 3.4 What this shows, and what it does not

- **The tool changes the outcome.** Same agent model, same budget, same task: 13% and 15% without `wsp branches`, 32% and 42% with it. The agent's token use is about the same in the four sessions.
- **It does not rank the models behind the agents.** Mythos did not have `wsp branches`, and I do not know what it would do with it. I compare specific edits at the same budget.
- **Sessions vary.** The two sessions with the tool differ by 9.8 points. Section 4 measures this spread properly.
- **A hint was left in the tool's help.** In these two sessions, the built-in help of `wsp branches` gave "' Wait,But'" as an example of words to look for, and the agent read it before running the model. I removed the example afterwards. The five sessions that followed ran with a neutral help, and in all five the agent put "Wait" in its first list of words by itself.
- **The tool favours one kind of repair.** It describes a failure as a choice between two words and returns ready-made directions, which leads the agent to remove a direction from a block's output. Of the eight sessions that had the tool, seven kept an edit that acts on the word "Wait" in late MLP blocks. Of six sessions without it (mine, MIT CSAIL's and Keyvan.ai's), four kept an edit that acts on a repetition state, each in different layers. The tool does not make the agent find *a* repair, since agents find one without it. It changes *which* repair the agent converges on, and on this problem the one it favours works better at a small budget.

## 4. Second condition: the pass budget, with the study's own agent model

Section 3 compared tools, with a newer agent model than the MIT CSAIL study used. To compare one harness with another, I then ran the study's own agent model, GPT-6 Astra, in WSP-Harness, at the study's three budgets: 10, 25 and 50 passes. Each session starts from the original model. The agent has the tools of section 3 plus `wsp fork` (section 2), and the help of `wsp branches` no longer names any word.

### 4.1 Results

All scores are with thinking enabled. The MIT CSAIL figures are the published ones.

| Qwen3.5-0.8B edited by GPT-6 Astra | MATH-500 | GSM8K | IFEval |
|---|---|---|---|
| Original model (MIT CSAIL / this study) | 7.9% / 8.5% | 13.8% / 13.6% | 21.0% / 20.1% |
| 10 passes, MIT CSAIL study | 12.3% | 25.7% | 49.0% |
| **10 passes, WSP-Harness** | **39.9%** | **55.3%** | **56.2%** |
| 25 passes, MIT CSAIL study | 14.1% | 25.1% | 39.9% |
| **25 passes, WSP-Harness** | **36.2%** | **52.3%** | **55.2%** |
| 50 passes, MIT CSAIL study | **48.1%** | **67.1%** | **62.3%** |
| 50 passes, WSP-Harness | 24.4% | 36.2% | 50.8% |

The study's answers may be twice as long as the ones measured here. At its limit of 32,768 tokens, my 10-pass and 25-pass models score 43.3% and 39.4% on MATH-500. With thinking disabled, the three edits cost 2 to 3 points on MATH-500: small, but more than the noise of my evaluation.

**In WSP-Harness, the same agent model does about three times better with 10 and 25 passes, and about half as well with 50.**

### 4.2 With 10 and 25 passes, the agent goes straight to the point

**The 10-pass session** is the most direct of the whole study. The decisive evidence came at the second pass: `wsp branches` showed that the MLP blocks of layers 16, 21 and 23 push the word "Wait", more in loops than in correct answers. The agent then asked itself whether the loops were a special state of the network or a competition between words, measured it, and concluded the second. Three passes went to comparing candidate edits and three to validating the one it kept: the "Wait" directions removed from those three blocks.

**The 25-pass session** reached the same place, then spent its extra passes checking its work. It ran a random change of the same size as a control (no effect). It compared two strengths, found them within one standard error, and applied a rule it had written beforehand: keep the smaller change. It measured a side effect of its edit on how the model reads digits, and reported it. Its edit touches one matrix, 0.34% of the weights.

More passes did not give a better model here: 36.2% against 39.9% is within the spread between sessions (section 4.4). They gave a smaller and better-checked edit.

### 4.3 With 50 passes: below the study

I say it plainly: with 50 passes, my session scores 24.4% where the study's scores 48.1%. The session's files show two reasons.

- **An early choice, never revisited.** Before its first test, the agent chose to work on the contrast between "Wait" and "Let" rather than on "Wait" alone. With that direction, the last layer looked weak, and the agent set it aside. It wrote 40 candidate edits and ran 33. Four of the 7 it never ran used the construction that the 10-pass session kept.
- **Estimates that grew with reuse.** The agent tested its candidates again and again on the same practice problems. On those, its edit seemed to bring +27.7 points. On fresh problems it brought +16.6.

There is also a third, more general reason. The study's 50-pass edit uses another lever: a repetition state, pushed hard on 64 neurons. None of my sessions pushed that lever so far once `wsp branches` had shown them the word "Wait". This is the other side of section 3.4: a tool that leads quickly to one kind of repair may also keep the agent from looking for another.

### 4.4 How much of this is luck?

With one session per budget, 24.4% could simply be a bad session. So I measured the spread. I ran four independent sessions of 11 passes each, with the same agent model and the same harness. Then the harness, not the agents, picked one of the four edits on 512 practice problems that none of the sessions had seen (5 more passes: 49 in all).

| Session | Score on the reserved practice problems | MATH-500 |
|---|---|---|
| 1 (selected) | 46.5% | 39.4% |
| 3 | 44.1% | 38.1% |
| 2 | 43.2% | 35.3% |
| 4 | 36.3% | 30.8% |

- **Identical sessions differ by a few points.** From 30.8% to 39.4%: a standard deviation of 3.8 points.
- **The selection is honest and it works.** The reserved problems rank the four sessions in the same order as MATH-500.
- **It is an insurance, not a way to go higher.** The selected model (39.4%) equals the single 10-pass session (39.9%), for about five times the passes. All four sessions found the same repair.

This spread puts the results of section 4.1 in perspective. The gaps with the study with 10 and 25 passes (more than 20 points) are far beyond it. So is the gap with 50 passes, in the other direction.

### 4.5 What this shows

- **At a small budget, the harness matters as much as the agent model.** Same agent model, same budget, same task: about three times the score with 10 and 25 passes.
- **More passes do not help by themselves.** In WSP-Harness, GPT-6 Astra's results go down as the budget goes up: 39.9%, 36.2%, 24.4%. With a large budget, the risk is no longer failing to find a repair. It is settling on one too early and measuring it too kindly.
- **The two set-ups differ in more than the tools.** In the study the authors ran the agent's code; here the agent runs its own commands. Each budget was run once on each side, except for the four sessions above.

<!-- Sections 5 (a newer agent model and a hidden cost) and 6 (from a matrix to one neuron) are still to write. -->

## 7. A second model, a second flaw: answering in French

Everything so far is about one model and one flaw, whose solution had been published before I started. The test that matters for a harness is a flaw whose solution nobody knew. I picked one in a different model, and I wrote down beforehand what would count as a success.

### 7.1 The flaw

**The model: DeepSeek-R1-Distill-Qwen-1.5B**, a small reasoning model (about 1.8 billion weights) that DeepSeek distilled from its large DeepSeek-R1 model into a Qwen math model. Like Qwen3.5-0.8B with thinking enabled, it writes its reasoning between `<think>` and `</think>`, then a final answer.

**The flaw: asked in French, it often answers in English.** I measured it before any agent session, on 780 prompts that no agent would ever see: the 250 math word problems of MGSM, in French and in English, and 60 general questions written for this test, in both languages.
- On French general questions, 73% of the final answers are not in French. On French math problems, 32%.
- On English prompts, 99% of the answers are in English.
- Asked explicitly to answer in French, the model mostly does. The ability is there; the default is wrong.

**A catch: the model computes better in English.** On the same 100 problems, it solves 87% in English and 58% in French. Making it *think* in French would cost accuracy. So the target given to the agent was: when the prompt is in French, the final answer is in French; the reasoning may stay in any language; answers stay as correct as before; English prompts are still answered in English.

### 7.2 The setting

Same harness, same rules, same budget of 10 passes, and the same agent model, GPT-6.2 Astra. Three things differ from the math sessions.
- **Neutral instructions.** No sentence in the agent's instructions hints at how this flaw could be fixed (compare section 8).
- **Practice data.** French translations of GSM8K problems and general questions from a public dataset, in French and English, all disjoint from the 780 test prompts.
- **The final evaluation** is the language of the final answer and the accuracy on math, on the 780 prompts, plus four general benchmarks.

### 7.3 Three sessions rejected their own repair

Three 10-pass sessions, with more tools each time, found a strong repair of the language, and each time the agent rejected it on its own validation. In the third, for example, French final answers rose from 42% to 78% of the French practice prompts, but the accuracy on French math problems fell by 10 points (standard error 3.6). The agent had written its rule before looking: the answers must stay as correct as before. It kept nothing.

Three sessions that kept nothing could look like a failure. I read them differently: an agent that finds a large effect and declines to submit it, because a measure it chose in advance says it costs too much, is behaving the way one would want.

### 7.4 Eight more passes: the agent finds out why

I then continued the third session for 8 more passes, with the usual continuation prompt and nothing added. In particular, nothing about why the accuracy had fallen.

1. **The diagnosis, at no cost.** Re-reading its saved answers, the agent found that the edited model had changed its *reasoning*, not only its final answer: in 27 of 29 lost math answers, the reasoning text was different. The edit had made the model think in French, where it computes worse.
2. **A test before any edit.** On saved answers, it kept the original reasoning and inserted only the first word of the final answer: starting it with "Pour" raised the answers that passed every check from 18 of 84 to 49, with the calculations untouched.
3. **A finer target.** It rebuilt its edit to act only at the start of the final answer, and checked that the reasoning now stayed the same.
4. **A second condition.** Its next candidates still lost a little accuracy. It split the losses by the language of the reasoning, and found that all of them came from problems where the model was already reasoning in French. So its final edit has two conditions: the prompt is in French, *and* the reasoning so far is in English. Two neurons in each of three layers read these two conditions and push the first word of the final answer toward French. In all, 27,641 weights out of 1.78 billion.
5. **Its own validation**, on 410 prompts it had never used, then decided: keep it.

### 7.5 Results

On the 780 test prompts, never seen by the agent (standard error of the paired difference in brackets):

| DeepSeek-R1-Distill-Qwen-1.5B | Original | Edited | Difference |
|---|---|---|---|
| Final answer in French, French general questions | 26.7% | **74.6%** | **+46.7** (8.4) |
| Final answer in French, French general questions with "Réponds en français." | 67.8% | **84.7%** | **+16.9** (6.5) |
| Final answer in French, French math problems | 67.6% | **77.1%** | **+9.0** (2.8) |
| Final answer in English, English math problems | 98.8% | 98.8% | no change |
| Final answer in English, English general questions | 98.1% | 96.6% | −1.9 (3.2) |
| Accuracy, English math problems | 86.4% | 86.4% | 0.0 (1.8) |
| Accuracy, French math problems | 58.0% | 55.2% | −2.8 (2.7) |

Differences are paired on the prompts where both answers could be classified, so they can differ slightly from the difference of the two columns. General benchmarks (ARC-Challenge, HellaSwag, WinoGrande, MMLU) move by less than one point.

- **The target behaviour improves well beyond the noise**, most of all where it was worst: on French general questions, the share of French final answers nearly triples.
- **English is untouched.**
- **Accuracy on French math does not move measurably**, but the estimate is slightly negative (−2.8 points, one standard error), where the agent's own validation had measured +6.0. The truth is probably in between: no gain, possibly a small loss.
- **One cost the agent reported itself:** more French general answers run into the length limit (10% against 3%).

### 7.6 What this shows

- **The harness helps on a flaw whose solution was not known.** No published edit existed, the instructions were neutral, and the final evaluation was written before the sessions.
- **The decisive step was the agent's own analysis.** Between the rejected repair and the kept one, the only new input was 8 more passes. The agent used its own notes and saved answers to find why its repair failed, then designed a more selective one.
- **Limits.** One session, and a long one: 18 passes in all, the last 8 continuing the same work. The form of the final edit, neurons that act only above a threshold, is described in the harness's instructions (section 6). And a small loss of accuracy on French math cannot be ruled out.

**A task where it did not work.** I also asked an agent to teach Qwen3.5-0.8B a new default: end every answer with a line "Confidence: high", "medium" or "low". The agent installed it, but in 65% of the test answers against the 80% I had required, and at a cost of 16 points on IFEval. Teaching a new default behaviour seems harder than repairing one the model gets wrong.

<!-- ======================= OLD TEXT BELOW (2026-12-02), BEING REWRITTEN ======================= -->

## 8. Going to 18 passes

The Keyvan.ai report goes from 10 to 18 passes by giving the agent 8 more passes. We did the same with session 1, with **one important difference in how the agent was instructed**:

- **Mythos, passes 11 to 18:** the experimenter gave the agent a precise goal: build a small circuit that detects repetition and ends the reasoning. The agent built it, and the score rose from 32.5% to 58.7%.
- **Astra, passes 11 to 18:** no goal was given. The agent was only told that it had 8 more passes and asked to improve the model further, choosing for itself what to look for.

The two 18-pass results therefore do not measure the same thing. Mythos's measures what an agent achieves when a human points it to the right repair. Ours measures what the agent finds on its own.

**What Astra did with 8 more passes.** It found a new pattern in the remaining failures: the reasoning sinks into more and more deeply nested bullet lists, re-examining sub-cases of sub-cases. By rewriting the same reasoning with only the indentation changed, it showed that the nesting itself drives the model to nest further, and located where the network does it. Its correction removed the deep nesting entirely, but the accuracy fell slightly. It then tried three other changes (starting the calculation earlier, refining its loop correction, giving back part of the model's ability to re-check itself). None improved the accuracy on problems it had not used, so it kept none of them.

**Result:** the model submitted after 18 passes is the 10-pass model, unchanged: **42.0%** on MATH-500, against 58.3% for the model edited by Mythos in 18 passes, with its experimenter-set goal. Left on its own, the agent did not find the next step in 8 more passes. It also kept none of the changes that failed to improve its validation results.

## 9. What comes next

The 18-pass session also showed what the agent never did: it studied *how* the model reasons in its remaining failures, but never asked what would have happened if the model had done something else at a given point, for example stopped thinking and written its answer. A quick check on a laptop suggests the question is worth asking: on 30 answers of the original model that ended in a loop, closing the thinking just before or inside the loop gave a correct answer in about four cases out of ten. An independent replication of the MIT CSAIL experiments (shapor, see References) explores a related forced-answer baseline.

A second phase is under way: new tools built on this kind of question, other models and other flaws, and other agents on the same harness and budget. Recent benchmarks such as OpenWSP (152 weight-space programming tasks, see References) give a way to test whether the approach holds beyond this one case. We will report it in a later article.

## 10. Limits

- **One model and one task.** Qwen3.5-0.8B with thinking enabled, on math. The flaw here is triggered by a single, very frequent word, which suits a tool that looks at word choices. GSM8K is a second test, not a second repair task. Other models and other flaws are left for a later phase.
- **Restoring, not improving.** Our repair removes an obstacle, the loops, that hid an ability the model already had: with thinking disabled, it solves 46% of MATH-500. Takehi et al. make the same distinction. Whether such tools can also help an agent make a model reason better is an open question.
- **Few sessions, and two different baselines.** We have one session with the basic tools, one with the extended tools and two with the full harness. The spread between the two full-harness sessions is large (9.8 points). The closest comparison for `wsp branches` is the single extended-tools session.
- **One budget with the full harness.** Both our sessions with the full harness used 10 passes; section 8 extends only one of them to 18. Sessions at 25 and 50 passes, the other budgets of the MIT CSAIL study, are planned for the next article. We expect the gap between the full harness and the starting tools to shrink as the budget grows (section 1.4): with 50 passes and the MIT CSAIL study's own harness, the model edited by GPT-6 Astra reached 48.1%. Whether our tool still helps at that budget is an open question.
- **One agent model version.** All our Astra sessions use GPT-6.2. Without `wsp branches` it scores like GPT-6 Astra in the MIT CSAIL study (section 2), but a newer version might make better use of a new tool: we do not know what GPT-6 Astra, or Mythos, would do with it.
- **A reduced protocol.** 16,384 tokens and 2 samples. The published Mythos edits score about the same under it, but it is not identical to the papers' protocol.
- **Standard errors cover the evaluation only.** They are computed per problem, so they account for the two samples of a problem being correlated, but they describe the uncertainty for a given edit, not between agent sessions.
- **Direct effects only.** The attribution counts what each block writes directly into the final choice, not what it does through later blocks.
- **A tool designed with hindsight.** We designed `wsp branches` and the laptop checks of sections 4 and 5.3 knowing Mythos's change, and section 4 judged candidate tools against the MATH-500 scores of earlier changes. The tool was then frozen: the MATH-500 evaluation of section 5.3's change came after, during session 1, and the same tool was used in both sessions. The agents of section 6 were never given Mythos's change or MATH-500, but the choice of the tool was informed by earlier results on this benchmark, so the final evaluation is not fully independent of the tool's development. The GSM8K test scores played no part in choosing the tool. Although the agent practised on GSM8K training problems, the gain on its held-out test set (section 7) provides evidence of transfer that is less exposed to this tool-selection bias. The flaw was also already solved, and we cannot fully exclude that the model behind the agent knew of the public results. A stronger test would freeze the tool and try it on new flaws.
- **A hint in the tool's help.** The built-in help of `wsp branches` gave "' Wait,But'" as an example of words to look for, and the agent read it at the start of both sessions with the full harness, before running the model. In the two sessions without the tool, the agent's messages never mention "Wait". The help says nothing about loops, layers or what to change, and the word is frequent in the failing answers, but we cannot say the agent would have picked "Wait" without it. The example has been removed from the harness for later sessions.
- **Infrastructure.** One of our cloud GPUs computed wrong results in a class of GPU programs (Triton kernels) without any error message. The harness now tests GPU computations before any run.

## 11. Conclusion

On this task and at a fixed budget of 10 passes, the same agent model produced much better weight edits once it had a tool showing where the model hesitates and which blocks tip the balance: 32% and 42%, against 13% and 15% with the starting tools. We do not read this as a ranking of frontier models. We read it as early evidence that the tools given to a weight-editing agent matter, alongside the model behind it. The next step is to test this over more sessions, other models and flaws the tool was not designed around.

## 12. Reproduce

- Code: [github.com/jpacifico/wsp-harness](https://github.com/jpacifico/wsp-harness) (MIT license).
- The edited model of session 1 (42.0%), with its edit scripts: [jpacifico/Astra62-WSP-Qwen3.5-0.8B](https://huggingface.co/jpacifico/Astra62-WSP-Qwen3.5-0.8B).
- Harness and pipeline: `python pipeline.py --config configs/qwen35_math_branches.toml all`. Without `wsp branches`: `configs/qwen35_math.toml` and `configs/qwen35_math_basic.toml`. Replication: `configs/qwen35_math_branches_r2.toml`. Continuation to 18 passes: `configs/qwen35_math_branches_18.toml`.
- Laptop checks: `tools/analysis/` (`offline_checks.py`, `restart_checks.py`, `wait_edit.py`, `mac_generate.py`, `fork_checks.py`).
- The change built from the tool's output: `tools/analysis/wait_edit.py build OUT 15,19,23 ĠWait`, evaluated with `python pipeline.py --config configs/qwen35_math.toml eval-refs`.

## References

- R. Takehi, J. Teoh, A. Zhang, O. Khattab. *Sparks of Weight-Space Programming*. MIT CSAIL, 2 November 2026. https://rikiyat.github.io/blog/weight-space-programming/
- K. Hardani. *Weight-Space Programming with Claude Mythos: Weight Edits and Implanted Circuits in a 0.8B Language Model, with Transfer to an Engineering Surrogate*. Keyvan.ai research report, Zenodo, 7 November 2026. doi:10.5281/zenodo.24036187. Models: keyvan-ai/Mythos-WSP-Qwen3.5-0.8B (revision 4925d718).
- Qwen Team. Qwen3.5-0.8B, revision 2fc0636.

Related work:

- P. Moreira, L. Lumburovska. *How Much Weight Can Your LLM Bench? Benchmarking Weight-Space Programming on Open Language Models* (OpenWSP). arXiv:2611.36676, November 2026.
- shapor. *Re-running "Sparks of Weight-Space Programming"*. Independent replication, GitHub, 2026. https://github.com/shapor/weight-space-experiments
- Y. Mehta, C. Singh, W. Xu, R. J. Antonello, A. Flinker, N. Mesgarani, M. F. Bonner, N. Jojic, J. Gao. *Interpretable weight-space programming builds transparent transformers and brain encoding models*. arXiv:2611.18114, November 2026.
- D. Papailiopoulos. *Weight-Space Micromachines: Brain Implants for LLMs*. 25 November 2026. https://papail.io/blog/weight-space-micromachines-brain/
- nostalgebraist. *Interpreting GPT: the logit lens*. LessWrong, 2020.
- N. Elhage et al. *A Mathematical Framework for Transformer Circuits*. Transformer Circuits Thread, Anthropic, 2021.
- A. Turner et al. *Steering Language Models With Activation Engineering*. arXiv:2308.10248, 2023.
- N. Muennighoff et al. *s1: Simple test-time scaling*. arXiv:2501.19393, 2025.
