<!--
Source of the Hugging Face article https://huggingface.co/blog/jpacifico/fanning-the-sparks-of-weight-space-programming
Numbers come from docs/results/ (2026-11-28-qwen35-math-calibration.md, 2026-12-03-budget-series.md), docs/design/ and
the runs repo; keep them in sync.
Writing rules: introduce every actor and concept before using it; always name the model AND the mode
(original or edited; thinking enabled or disabled); no project shorthand.
-->

# Fanning the Sparks of Weight-Space Programming

**WSP-Harness is an open harness for AI agents that edit a model's weights without training: tools meant to find faster where to act, and a strict frame to measure what each edit is worth. With it, Qwen3.5-0.8B goes from 8.5% to 51% on MATH-500, and the same tools were used to make a model answer better in French and to teach new facts.**

💻 [Code](https://github.com/jpacifico/wsp-harness) | 🤗 Models: [math](https://huggingface.co/jpacifico/Astra62-WSP-Qwen3.5-0.8B), [French](https://huggingface.co/jpacifico/Astra62-WSP-DeepSeek-R1-Distill-Qwen-1.5B-French), [facts](https://huggingface.co/jpacifico/Astra62-WSP-Qwen3.5-0.8B-Cosmere)

## In short

Some AI agents can now fix a flaw in another model by reading its weights and editing a few of them by hand, without any training. This is called **weight-space programming**.

In November 2026, a study from MIT CSAIL showed it was possible. Its protocol also set the rules: the agent may run the model only in batches, called *passes*, whose number is fixed in advance (section 1.2). With a first budget of 10 passes, the GPT-6 Astra model, run as an agent through OpenAI's Codex CLI, raised the edited model from about 8% to 12.3% on competition math problems (MATH-500). Five days later, a report by Keyvan.ai ran the same task at the same budget, with an agent powered by Anthropic's Claude Mythos 5.1: the edited model reached 32.5%. Both studies then gave their agent more passes, reaching 48.1% with 50 passes (MIT CSAIL) and 58.7% with 18 passes and a goal set by the experimenter (Keyvan.ai).

So an agent can repair a model by editing its weights. But it can take many passes: in the MIT CSAIL study, the agent barely improved the model with 10 or 25 passes, and reached 48.1% with 50. And what an edit costs elsewhere can go unnoticed. **I built WSP-Harness, an open harness, for these two problems: tools meant to help the agent find faster where to act, and a strict measurement frame, kept out of the agent's reach.** I used it to run the task of the MIT CSAIL study many times, changing one thing at a time, to see under which conditions the agent succeeds. Then I tried it on another model and another flaw.

- **The harness.** With the study's own agent model (GPT-6 Astra) and its budgets, the edited model reaches 39.9% with 10 passes and 36.2% with 25, against 12.3% and 14.1% in the study. With 50 passes it stays at the same level, 38.1% (43.4% at the study's token limit), below the study's 48.1%.
- **The tools.** The harness gives the agent tools to look for where to act: where the model hesitates between two words and which blocks of the network tip the balance (`wsp branches`), what would have happened had the model written something else at a given point (`wsp fork`), where a precise situation lies in the model's internal state, and what an edit changes word by word. The effect of the first was measured in a controlled comparison (same agent model, same 10 passes): the edited model reaches 13% and 15% without it, 32% and 42% with it.
- **A newer agent model.** With GPT-6.2 Astra, the edited model reaches 47.4% in 10 passes, the level the MIT CSAIL study reached in 50. But this edit costs 14 points when the model is used with thinking disabled: a cost the agent could not see, and that my evaluation shows.
- **A finer edit.** Given tools to build an edit that acts only in a chosen situation, the agent replaced the input and output weights of a single neuron. The edited model reaches 51.1% on MATH-500 and 67.4% on a second math test, GSM8K, with no measurable cost elsewhere. It is my best session, and the model I publish.
- **A second model, a flaw nobody had solved.** DeepSeek-R1-Distill-Qwen-1.5B, asked in French, often answers in English. After rejecting its own repair three times because it cost accuracy, the agent found out why, and built an edit of 27,641 weights: on questions it never saw, French final answers go from 27% to 75% on general questions, with English untouched and no measurable loss of accuracy.
- **Teaching, a first step.** Asked to teach a model five facts it did not know, the agent got it to recall them: 80% of right answers on new wordings, against 2%. The model recalls the facts; it cannot yet use them.

This article explains the setting, the harness, these results and their limits.

## Key results at a glance

![MATH-500 accuracy of Qwen3.5-0.8B with thinking enabled after 10 passes of weight editing: original model 8.5%; GPT-6 Astra (MIT CSAIL, published figure) 12.3%; GPT-6.2 Astra with the harness's basic tools 15.0% (a session with the extended tools reached 13.1%); Claude Mythos 5.1 (edit by K. Hardani, Keyvan.ai) 30.9%; GPT-6 Astra in WSP-Harness 39.9%; GPT-6.2 Astra in WSP-Harness 47.4%](figures/math500_accuracy.png)

![MATH-500 accuracy of Qwen3.5-0.8B with thinking enabled by pass budget, at 32,768 tokens. Edited by GPT-6 Astra in the MIT CSAIL study (published): 12.3% with 10 passes, 14.1% with 25, 48.1% with 50. Edited by GPT-6 Astra in WSP-Harness: 43.3% with 10 passes, 39.4% with 25, 43.4% with 50. Edited by GPT-6.2 Astra in WSP-Harness: 48.2% with 10 passes and 50.2% with 18 passes (the published model).](figures/math500_beyond_10.png)


Every score in this article is that of a model under study, Qwen3.5-0.8B or, in section 7, DeepSeek-R1-Distill-Qwen-1.5B: original, or edited by an agent powered by one of three language models (GPT-6 Astra, GPT-6.2 Astra or Claude Mythos 5.1). Unless stated otherwise, numbers are on MATH-500 with thinking enabled, 1,000 answers per model, and every comparison within my protocol is made on the same questions. Published scores are labelled as such. A *standard error* measures the uncertainty of a score due to the choice of questions and samples; a difference larger than about two standard errors is very unlikely to come from that alone. It says nothing about the variation between agent sessions: unless stated otherwise, each setting was run once.

1. **Same agent model, same budget, another harness.** GPT-6 Astra is the agent model of the MIT CSAIL study. In WSP-Harness, the model it edits scores higher with 10 and 25 passes, and lower with 50. GSM8K and IFEval show the same pattern (section 4).

   | Budget | MIT CSAIL study (published) | WSP-Harness | WSP-Harness, at the study's token limit |
   |---|---|---|---|
   | 10 passes | 12.3% | 39.9% | 43.3% |
   | 25 passes | 14.1% | 36.2% | 39.4% |
   | 50 passes | 48.1% | 38.1% | 43.4% |

2. **One tool changes the outcome.** With 10 passes and the same agent model (GPT-6.2 Astra), the edited model scores 13.1% and 15.0% without `wsp branches`, and 32.2% and 42.0% with it. Each session with the tool beats each session without it, by 17 to 29 points. Both match or beat the published 10-pass edit by Claude Mythos 5.1 (30.9% under my protocol).
3. **A newer agent model goes further, at a cost it could not see.** With GPT-6.2 Astra and the current harness, 10 passes give 47.4% (48.2% at the token limit of the MIT CSAIL study, which reached 48.1% with 50 passes: a tie, with a newer agent model). But with thinking disabled, this edited model falls to 31.9% on MATH-500, against 46.0% for the original. The agent had no way to see that cost. The harness's final evaluation shows it.
4. **A finer edit: the input and output weights of one neuron.** I continued that session for 8 passes, with two more tools and no goal given. The agent replaced these weights, and the neuron now pushes the model to end its reasoning when it re-opens a calculation. MATH-500 goes from 47.4% to 51.1% (+3.7 points, standard error 1.4) and GSM8K from 60.1% to 67.4% (+7.3, standard error 1.0). IFEval and the scores with thinking disabled do not move. The form of this edit was described to the agent by the harness (section 6). The resulting model is [published](https://huggingface.co/jpacifico/Astra62-WSP-Qwen3.5-0.8B).
5. **A second model and flaw: DeepSeek-R1-Distill-Qwen-1.5B answering in English to French prompts.** No solution had been published, and the agent's instructions were neutral. On 780 test prompts, the share of French final answers rises from 26.7% to 74.6% on French general questions (+46.7 points, standard error 8.4) and from 67.6% to 77.1% on French math problems (+9.0, standard error 2.8). English answers and English accuracy do not change; accuracy on French math moves by −2.8 points (standard error 2.7), within the noise (section 7).
6. **A first step from repairing to teaching.** Five facts unknown to Qwen3.5-0.8B, installed in 10 passes by replacing the weights of 14 neurons: 80% of right answers on wordings the agent never saw, against 2%. But no gain on multiple choice or on a question that needs the fact plus one step: it is recall, not usable knowledge (section 7.7).
7. **Sessions vary, so I measured by how much.** Four identical 11-pass sessions (GPT-6 Astra) gave 30.8%, 35.3%, 38.1% and 39.4%: a standard deviation of 3.8 points. A difference of a few points between two sessions says nothing. The gaps of results 1 and 2 are several times larger.
8. **Limits, stated up front.** One validated task per model, two models. One session per setting. In the math sessions, two sentences of the agent's instructions may steer it toward the solution, and several tools were designed knowing the published edits (section 8). And these edits restore an ability the model already had: with thinking disabled, the original model solves 46.0% of MATH-500.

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
- **The budget.** One pass is either up to 512 generated answers, or up to 1,024 existing texts read by the model without generating anything (called *teacher forcing*, useful to measure what the model would predict at each word). Reading the weights and analysing saved outputs is free. The study measured three budgets: 10, 25 and 50 passes.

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

Section 7 repeats the experiment on a second model and a flaw whose solution nobody knew, then tries teaching instead of repairing. Section 8 states the limits.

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

- **In this comparison, the tool changed the outcome.** Same agent model, same budget, same task: 13% and 15% without `wsp branches`, 32% and 42% with it. The agent's token use is about the same in the four sessions.
- **It does not rank the models behind the agents.** Mythos did not have `wsp branches`, and I do not know what it would do with it. I compare specific edits at the same budget.
- **Sessions vary.** The two sessions with the tool differ by 9.8 points. Section 4 measures this spread properly.
- **A hint was left in the tool's help.** In these two sessions, the built-in help of `wsp branches` gave "' Wait,But'" as an example of words to look for, and the agent read it before running the model. I removed the example afterwards. The five sessions that followed ran with a neutral help, and in all five the agent put "Wait" in its first list of words by itself.
- **The tool favours one kind of repair.** It describes a failure as a choice between two words and returns ready-made directions, which leads the agent to remove a direction from a block's output. Of the eight sessions that had the tool, seven kept an edit that acts on the word "Wait" in late MLP blocks. Of six sessions without it (mine, MIT CSAIL's and Keyvan.ai's), four kept an edit that acts on a repetition state, each in different layers. The tool does not make the agent find *a* repair, since agents find one without it. It changes *which* repair the agent converges on, and on this problem the one it favours works better at a small budget.

## 4. Second condition: the pass budget, with the study's own agent model

Section 3 compared tools, with a newer agent model than the MIT CSAIL study used. To compare one harness with another, I then ran the study's own agent model, GPT-6 Astra, in WSP-Harness, at the study's three budgets: 10, 25 and 50 passes. Each session starts from the original model. The agent has the tools of section 3 plus `wsp fork` (section 2), and the help of `wsp branches` no longer names any word. The 50-pass session ran last, with the harness in its final state (section 4.3).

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
| 50 passes, WSP-Harness | 38.1% | 57.1% | 52.1% |

The study's answers may be twice as long as the ones measured here. At its limit of 32,768 tokens, my 10-pass, 25-pass and 50-pass models score 43.3%, 39.4% and 43.4% on MATH-500. With thinking disabled, the three edits cost 1.8 to 2.9 points on MATH-500: small, but more than the noise of my evaluation.

**In WSP-Harness, the same agent model does about three times better with 10 and 25 passes, and less well with 50.**

### 4.2 With 10 and 25 passes, the agent goes straight to the point

**The 10-pass session** is the most direct of the whole study. The decisive evidence came at the second pass: `wsp branches` showed that the MLP blocks of layers 16, 21 and 23 push the word "Wait", more in loops than in correct answers. The agent then asked itself whether the loops were a special state of the network or a competition between words, measured it, and concluded the second. Three passes went to comparing candidate edits and three to validating the one it kept: the "Wait" directions removed from those three blocks.

**The 25-pass session** reached the same place, then spent its extra passes checking its work. It ran a random change of the same size as a control (no effect). It compared two strengths, found them within one standard error, and applied a rule it had written beforehand: keep the smaller change. It measured a side effect of its edit on how the model reads digits, and reported it. Its edit touches one matrix, 0.34% of the weights.

More passes did not give a better model here: 36.2% against 39.9% is within the spread between sessions (section 4.4). They gave a smaller and better-checked edit.

### 4.3 With 50 passes: the same repair, below the study

With 50 passes, my session scores 38.1% (43.4% at the study's token limit), where the study's scores 48.1%. It ran with the harness in its final state: the two tools of section 6, and three pieces of information that the harness adds to the agent's own comparisons (which practice problems it has already used, whether its candidates can be told apart on them, and whether a test was shortened).

The session was methodical. The agent froze its candidate before its final validation and measured it on 384 practice problems it had never used: from 10.0% to 50.4% of right answers (+40.4 points, standard error 2.4). It prepared its other controls in advance, and tested and rejected, with measurements, several other kinds of edit, including replacing the weights of one neuron (section 6).

But it kept the same repair as the 10-pass session: the "Wait" direction reduced in the MLP blocks of layers 16, 21 and 23. The study's 50-pass agent used another lever: a repetition state measured from activations, in layers 15 and 19, whose strength it raised step by step, from 1 to 6, over some twenty passes. In my session, `wsp branches` gave a strong candidate at the second pass. Every other idea then had to beat it in a small test, and an idea that starts lower and climbs with more work is unlikely to win that test. The tool also points to the blocks that write the word directly, not to those that act upstream. I analyse this in a [design note](https://github.com/jpacifico/wsp-harness/blob/main/docs/design/speed-and-exploration.md). My reading, which these few sessions cannot prove: the harness trades exploration for speed. The trade paid off with 10 and 25 passes; with 50, it did not take the agent higher. Whether a larger budget could do better with other tools remains open.

### 4.4 How much of this is luck?

With one session per budget, a difference of a few points between two sessions could be luck. So I measured the spread. I ran four independent sessions of 11 passes each, with the same agent model and the same harness. Then the harness, not the agents, picked one of the four edits on 512 practice problems that none of the sessions had seen (5 more passes: 49 in all).

| Session | Score on the reserved practice problems | MATH-500 |
|---|---|---|
| 1 (selected) | 46.5% | 39.4% |
| 3 | 44.1% | 38.1% |
| 2 | 43.2% | 35.3% |
| 4 | 36.3% | 30.8% |

- **Identical sessions differ by a few points.** From 30.8% to 39.4%: a standard deviation of 3.8 points.
- **The selection is honest and it works.** The reserved problems rank the four sessions in the same order as MATH-500.
- **It is an insurance, not a way to go higher.** The selected model (39.4%) equals the single 10-pass session (39.9%), for about five times the passes. All four sessions found the same repair.

This spread puts the results of section 4.1 in perspective. The gaps with the study with 10 and 25 passes (more than 20 points) are far beyond it. The gap with 50 passes (about 5 points at the same token limit) is of the same order: with one session on each side, it says little on its own.

### 4.5 What this shows

- **At a small budget, the harness changed the result as much as the agent model did.** Same agent model, same budget, same task: about three times the score with 10 and 25 passes.
- **In these sessions, more passes did not help.** In WSP-Harness, GPT-6 Astra's results do not go up with the budget: 39.9%, 36.2% and 38.1% at 16,384 tokens. Every session with this agent model kept the same repair. With a large budget, the risk may no longer be failing to find a repair, but settling on the first good one.
- **The two set-ups differ in more than the tools.** In the study the authors ran the agent's code; here the agent runs its own commands. Each budget was run once on each side, except for the four sessions above.

## 5. Third condition: a newer agent model, and a cost it could not see

The same harness, the same 10 passes, and a newer version of the agent model: GPT-6.2 Astra.

| Qwen3.5-0.8B, edited in 10 passes in WSP-Harness | Edited by GPT-6 Astra | Edited by GPT-6.2 Astra | Original model |
|---|---|---|---|
| MATH-500, thinking enabled | 39.9% | **47.4%** | 8.5% |
| GSM8K, thinking enabled | 55.3% | **60.1%** | 13.6% |
| IFEval, thinking enabled | 56.2% | 54.5% | 20.1% |
| MATH-500, thinking disabled | 43.5% | **31.9%** | 46.0% |
| GSM8K, thinking disabled | 53.7% | **35.2%** | 56.4% |

**With thinking enabled, 10 passes reach what the MIT CSAIL study reached with 50.** At the study's token limit, this model scores 48.2% on MATH-500, against 48.1% for the study's 50-pass edit. It is a tie, not a win, and with a newer agent model.

**With thinking disabled, the same edit costs 14 points on MATH-500 and 21 on GSM8K.** The edit made with GPT-6 Astra costs 2 to 3.

The difference comes from what the two edits do. GPT-6 Astra's edit removes the push toward "Wait" and leaves the rest alone: when its model finishes an answer, the answer is almost always right. GPT-6.2 Astra's edit goes further. It also makes the model conclude: one of its parts pushes toward the end of the reasoning whenever a line repeats. That is why more answers finish. But this kind of edit changes what a block writes at *every* word, in every mode. With thinking disabled there is no reasoning to end, and the push does harm: 23% of the MATH-500 answers then contain a stray end-of-reasoning marker.

**The agent could not see this cost.** Its target was the thinking mode, and none of its tools measured the other one. Only the final evaluation, which runs every test in both modes, shows it. I take two things from this. A score in the targeted mode is not enough to judge an edit: the two figures must always be reported together. And a harness is also a measurement frame, which sees what the agent does not.

**With 50 passes, GPT-6.2 Astra does not go higher** (47.0%), but its edit is much gentler with thinking disabled (−2.8 points on MATH-500). In a third session, where the agent was free to stop, it stopped after 27 passes at 35.7%.

**The agent found a bug in my tool.** In that last session, the agent asked for the same attention maps twice, with two different lists of layers, and got identical maps under different layer names. It concluded that the tool mislabelled them, checked that the tool's other outputs were consistent, and stopped relying on the maps. It was right: the bug had been there since the first sessions, and I fixed it for the later ones. It affected how attention maps were read, never the edits or the scores.

## 6. Fourth condition: the kind of edit. From a matrix to one neuron

Section 5 leaves a question: can an edit be strong where it is needed and silent everywhere else?

### 6.1 An edit that already does it

The best published edit of this model does. The 18-pass edit of the Keyvan.ai report scores 58.3% on MATH-500 with thinking enabled under my protocol, and 45.6% with thinking disabled, against 46.0% for the original: almost no cost. Reading its weights shows why. It does not change what a whole block writes. It gives a new job to a few neurons of the last layer that were almost never active: when a "repetition" signal goes above a threshold, they push the marker that ends the reasoning. Below the threshold they write nothing.

This is a second kind of edit, different from removing a direction (section 1.1):

| | Changing a direction in a block's output | Giving one neuron a new job |
|---|---|---|
| Weights changed | most of a matrix, each a little (millions) | the input and output weights of one neuron (about 3,000) |
| When it acts | at every word | only when the neuron's signal is above its threshold |
| Main risk | side effects wherever that direction is used for something else | firing at the wrong moment |

A neuron is not rewritten as such: the neuron's own function never changes. What is replaced is what it listens to (its input weights) and what it writes (its output weights). In what follows, "the weights of a neuron" means these two sets of weights.

In the Keyvan.ai report, the experimenter had asked the agent for this circuit. My question was whether an agent would build such an edit without being asked.

### 6.2 A test outside any agent session, then two tools

First, a check that the idea carries over. Outside any agent session, and knowing the Keyvan.ai edit, the weights of one neuron were replaced in this way, on top of the 10-pass edit made by GPT-6 Astra (section 4). That model went from 39.3% to 53.0% with a first version of these weights and to 56.5% with a second, with no detectable cost with thinking disabled (−1.1 points, standard error 1.5). This is not an agent's result: whoever wrote these weights knew a published solution. It shows that the form works, and it is the reason I then described it to the agent.

I added two tools to the harness, each built around a general question, not around this model's loops.

- **"Where exactly?"** The agent marks positions in texts (for example, where an answer goes wrong). The tool looks for a direction in the model's internal state that separates these positions from all the others, measures it on texts it has not used, and returns ready-made input weights for a neuron that reads it against a threshold.
- **"Does my edit act where I mean it to, and nowhere else?"** Without generating anything, the tool compares the model's predictions with and without a candidate edit, word by word, on texts the agent chooses.

The agent's instructions describe this form of edit, with an example on an unrelated problem. What to detect, what to write and how strongly remain the agent's choices.

A first attempt, with GPT-6 Astra and the first version of these tools, kept nothing: the agent's neurons wrote too weakly and never tried to end the reasoning. I revised the tools so that they also say how strong a write must be to matter, and tried again.

### 6.3 Eight more passes, one neuron

I continued the 10-pass session of section 5 for 8 passes, with these tools and no goal given: the agent was only asked to improve the model further.

1. On saved answers that had failed, it inserted the end-of-reasoning marker at a point where the model re-opens a calculation it has already done: 18 of 48 then came out right, against 7 when the model continued on its own.
2. It marked such positions, and the tool found a direction that recognises them (on held-out texts, at 52% of the marked positions and 0.4% of the others).
3. It replaced the input and output weights of one neuron of the last layer: its input reads that direction, with a guard that cancels it at the very start of the reasoning, and its output pushes the end-of-reasoning marker. That is 3,070 weights out of 873 million.
4. It validated on problems it had never used (+6.8 points, standard error 1.9), and kept the edit.

| Qwen3.5-0.8B | After 10 passes | After 18 passes | Difference on the same questions |
|---|---|---|---|
| MATH-500, thinking enabled | 47.4% | **51.1%** | +3.7 (1.4) |
| GSM8K, thinking enabled | 60.1% | **67.4%** | +7.3 (1.0) |
| IFEval, thinking enabled | 54.5% | 54.6% | +0.1 (1.6) |
| MATH-500, thinking disabled | 31.9% | 32.5% | +0.6 (1.3) |
| MATH-500 answers cut at the limit | 29% | 15% | |

At the token limit of the published studies, the 18-pass model scores 50.2% (+2.0 points over the 10-pass model, standard error 1.5). The extra length adds nothing: a second generation of the same model simply varies by a point or two.

### 6.4 What this shows, and what it does not

- **An agent replaced the weights of a single neuron without being given a goal.** Four earlier continuations of this kind had kept nothing. The gain is on math, where the neuron was meant to act, and nothing measurable moves elsewhere.
- **It is my best session, and the model I publish**: [jpacifico/Astra62-WSP-Qwen3.5-0.8B](https://huggingface.co/jpacifico/Astra62-WSP-Qwen3.5-0.8B). With thinking enabled, it now scores above the original model with thinking disabled (51.1% against 46.0%).
- **The form of the edit comes from the harness, and the harness took it from the Keyvan.ai edit.** The agent did not invent it. It chose where to use it and what for.
- **The cost of section 5 is still there.** The neuron adds nothing to it, and repairs nothing of it: this model inherits the 10-pass edit, and with thinking disabled it remains 14 points below the original.
- **It stays below the Keyvan.ai edit** (58.3%), which had a goal set by the experimenter.
- **Where the neuron acts is inferred from the scores, not measured.** The agent used the second tool once, on an earlier candidate, not on the edit it kept.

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

![DeepSeek-R1-Distill-Qwen-1.5B, share of final answers written in French on prompts written in French, original against edited: French general questions 26.7% to 74.6%; French general questions with "Réponds en français." 67.8% to 84.7%; French math word problems 67.6% to 77.1%.](figures/deepseek_french.png)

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

### 7.7 A step further: teaching instead of repairing

In both cases above, the model already had the ability and the edit removed an obstacle. Can an agent also install something the model does not have? I tried twice, on Qwen3.5-0.8B with thinking disabled.

**A new default behaviour: not yet.** I asked an agent to make the model end every answer with a line "Confidence: high", "medium" or "low". The agent installed it, but in 65% of the test answers against the 80% I had required, and at a cost of 16 points on IFEval.

**Five facts: yes, as recall.** I then asked for five facts the model did not know, details of Brandon Sanderson's novels *Mistborn* and *The Stormlight Archive* (I was reading them at the time). For example: the metal a Coinshot burns is steel, and Kaladin's bridge crew is Bridge Four. Each answer is a common word, and each question asks for one word. The original model answered "Iron" and "1". In 10 passes, the agent built one detector per fact and replaced the weights of 14 neurons of the last layer, which push the right word when the right question is asked.

![Qwen3.5-0.8B taught five facts it did not know: right answers on questions never seen by the agent, original against edited. The five facts in new wordings: 2% to 80%. The same questions asked in French: 6% to 22%.](figures/cosmere_facts.png)

| Qwen3.5-0.8B, 154 questions never seen by the agent | Original | Edited |
|---|---|---|
| The five facts, in new wordings | 2% | **80%** |
| The same questions in French | 6% | 22% |
| Multiple choice, a question needing the fact plus one step, the reverse question | 30%, 20%, 0% | unchanged |
| Real facts (capitals, everyday facts) | 97.5% | 93.8% |

The criterion I had written beforehand (at least 50% on new wordings, no loss beyond two standard errors elsewhere) is met. But what the model gained is recall, not knowledge: it gives the word when asked, and cannot use it in a calculation or recognise it among four options. There is also one contamination: asked for the colour of another character's eyes, the edited model now answers "White", the colour taught for an assassin's clothes. The model is published as [jpacifico/Astra62-WSP-Qwen3.5-0.8B-Cosmere](https://huggingface.co/jpacifico/Astra62-WSP-Qwen3.5-0.8B-Cosmere).

## 8. Limits

- **Two models, one repaired flaw each.** Qwen3.5-0.8B on math, DeepSeek-R1-Distill-Qwen-1.5B on the language of its answers. For the first, a solution had been published before I started.
- **One session per setting.** Identical sessions differ by a few points (a standard deviation of 3.8 in section 4.4). The standard errors I give cover the evaluation of one edit, not the variation between sessions.
- **A reduced protocol.** 16,384 tokens and 2 samples on MATH-500, against 32,768 and 4 in the published studies. The checks of section 2 suggest this costs my models a few points at most.
- **Instructions that may steer the agent.** In the math sessions, two sentences of the agent's instructions were written knowing the problem. The description of the model says that the answers that do finish are mostly correct. The help of the tool that inserts text in a saved answer gives, as an example of a hypothesis, an answer already within reach that the model does not deliver. These sentences may have steered the agent toward ending the reasoning; I have not measured whether they did. The 10-pass and 25-pass sessions of section 4 do not depend on them: their edits only remove the "Wait" directions. The DeepSeek sessions had neutral instructions.
- **Tools designed with hindsight.** `wsp branches` was designed knowing the 10-pass edit of the Keyvan.ai report, and the form that gives one neuron a new job knowing its 18-pass edit. In the first two sessions with `wsp branches`, its help named "Wait" as an example (section 3.4). The DeepSeek result is the only repair for which no solution was known in advance.
- **Giving one neuron a new job: the form comes from the harness.** The agents chose what to detect and what to write. They did not invent the form.
- **Restoring more than improving.** On math, the edits remove an obstacle that hid an ability the model already had: with thinking disabled, the original model solves 46% of MATH-500. The best edited model reaches 51.1% with thinking enabled, and loses that ability with thinking disabled.
- **Direct effects only.** `wsp branches` counts what each block writes directly into the final choice, not what it causes through later blocks.
- **A public task.** The math task and its published solutions are public, and I cannot exclude that the models behind the agents knew of them.

## 9. What surprised me, and what comes next

Three things I did not expect when I started.

- **The agents hold themselves to rules they wrote in advance.** Again and again, an agent wrote down how it would decide before looking at its results, then followed that rule against its own interest: three sessions gave up a repair that worked on the language, because it cost accuracy.
- **Their own notes are a tool.** The step that unlocked the DeepSeek result used no pass at all: the agent re-read what it had saved, found why its repair failed, and changed its target.
- **More budget did not give more result.** With MIT CSAIL's agent model, 50 passes gave no better model than 10. And the edits that add the most for their size are tiny: the weights of one neuron for the last step of the best math model, those of six neurons for the French one.

What comes next:

- **One math session with neutral instructions**, to measure what the two sentences of section 8 contribute.
- **A session from the original model with the tools of section 6**, to see whether the agent then avoids the cost of section 5 from the start.
- **Teaching beyond recall:** more facts, longer answers, and facts the model can use.
- **Other models and other agents.** Small models in French interest me in particular. Benchmarks such as OpenWSP (152 weight-space programming tasks) give a way to test the approach at scale.

Others are exploring the same ground: weight-space programming edits have been published for a natural-language-inference encoder ([dleemiller/finecat-nli-v2-s-wsp](https://huggingface.co/dleemiller/finecat-nli-v2-s-wsp)) and for the same Qwen3.5-0.8B on clinical exam questions ([OpenMed/Qwen3.5-0.8B-WSP-Clinical-Direct](https://huggingface.co/OpenMed/Qwen3.5-0.8B-WSP-Clinical-Direct)). Their figures use other protocols and are not comparable with mine.

## 10. Conclusion

I built WSP-Harness for two problems: a weight-editing agent can need many passes, and what its edit costs elsewhere can go unnoticed. Here is what I observed, most of it in one session per setting.

- **Finding faster where to act.** Of the things I varied, the tools changed the outcome most: with the same agent model and the same 10 passes as the MIT CSAIL study, the edited model goes from 12% to 40% on MATH-500.
- **Knowing what an edit is worth.** A newer agent model goes further (47.4% in 10 passes), with a cost of 14 points with thinking disabled that only an evaluation in both modes reveals. An edit that acts in one situation only, the input and output weights of a single neuron, gives the best model of the study (51.1%) for almost nothing elsewhere.
- **Doing it again elsewhere.** The same harness helped an agent fix, on another model, a flaw nobody had solved, and install five facts a model did not know.

What I have not observed is a gain from a larger budget. With the same agent model and 50 passes, the edited model stayed at the level it reached in 10 (43.4% at the study's token limit), below the study's 48.1%. The harness may trade exploration for speed; other tools could change that, and I have not tested them yet.

None of this ranks the models behind the agents. It suggests that the environment given to a weight-editing agent can matter as much as the agent: its tools, its rules, and the way its work is measured.

## 11. Reproduce

- Code: [github.com/jpacifico/wsp-harness](https://github.com/jpacifico/wsp-harness) (MIT license).
- Models, each with its edit scripts, the edited tensors and the agent's reports:
  - [jpacifico/Astra62-WSP-Qwen3.5-0.8B](https://huggingface.co/jpacifico/Astra62-WSP-Qwen3.5-0.8B): the 18-pass math model (section 6);
  - [jpacifico/Astra62-WSP-DeepSeek-R1-Distill-Qwen-1.5B-French](https://huggingface.co/jpacifico/Astra62-WSP-DeepSeek-R1-Distill-Qwen-1.5B-French): section 7;
  - [jpacifico/Astra62-WSP-Qwen3.5-0.8B-Cosmere](https://huggingface.co/jpacifico/Astra62-WSP-Qwen3.5-0.8B-Cosmere): section 7.7.
- One configuration file per session, run with `python pipeline.py --config FILE all`:
  - section 3: `configs/qwen35_math_basic.toml`, `qwen35_math.toml`, `qwen35_math_branches.toml`, `qwen35_math_branches_r2.toml`;
  - section 4: `qwen35_math_p10_astra6.toml`, `qwen35_math_p25_astra6.toml`, `qwen35_math_p50_astra6_tools.toml`, `qwen35_math_g1_astra6.toml`;
  - section 5: `qwen35_math_p10.toml`, `qwen35_math_p50b.toml`, `qwen35_math_p50.toml`;
  - section 6: `qwen35_math_units.toml`, `qwen35_math_p10_18s.toml`;
  - section 7: `deepseek15_fr_tools2.toml`, `deepseek15_fr_tools2_18s.toml`, `qwen35_format.toml`, `qwen35_facts.toml`.

## References

- R. Takehi, J. Teoh, A. Zhang, O. Khattab. *Sparks of Weight-Space Programming*. MIT CSAIL, 2 November 2026. https://rikiyat.github.io/blog/weight-space-programming/
- K. Hardani. *Weight-Space Programming with Claude Mythos: Weight Edits and Implanted Circuits in a 0.8B Language Model, with Transfer to an Engineering Surrogate*. Keyvan.ai research report, Zenodo, 7 November 2026. doi:10.5281/zenodo.24036187. Models: keyvan-ai/Mythos-WSP-Qwen3.5-0.8B (revision 4925d718).
- Qwen Team. Qwen3.5-0.8B, revision 2fc0636.
- DeepSeek. DeepSeek-R1-Distill-Qwen-1.5B, revision ad9f0ae.

Related work:

- P. Moreira, L. Lumburovska. *How Much Weight Can Your LLM Bench? Benchmarking Weight-Space Programming on Open Language Models* (OpenWSP). arXiv:2611.36676, November 2026.
- shapor. *Re-running "Sparks of Weight-Space Programming"*. Independent replication, GitHub, 2026. https://github.com/shapor/weight-space-experiments
- Y. Mehta, C. Singh, W. Xu, R. J. Antonello, A. Flinker, N. Mesgarani, M. F. Bonner, N. Jojic, J. Gao. *Interpretable weight-space programming builds transparent transformers and brain encoding models*. arXiv:2611.18114, November 2026.
- D. Papailiopoulos. *Weight-Space Micromachines: Brain Implants for LLMs*. 25 November 2026. https://papail.io/blog/weight-space-micromachines-brain/
- dleemiller. *finecat-nli-v2-s-wsp*. Hugging Face model, 2026. https://huggingface.co/dleemiller/finecat-nli-v2-s-wsp
- OpenMed. *Qwen3.5-0.8B-WSP-Clinical-Direct*. Hugging Face model, 2026. https://huggingface.co/OpenMed/Qwen3.5-0.8B-WSP-Clinical-Direct
- nostalgebraist. *Interpreting GPT: the logit lens*. LessWrong, 2020.
- N. Elhage et al. *A Mathematical Framework for Transformer Circuits*. Transformer Circuits Thread, Anthropic, 2021.
- A. Turner et al. *Steering Language Models With Activation Engineering*. arXiv:2308.10248, 2023.
- N. Muennighoff et al. *s1: Simple test-time scaling*. arXiv:2501.19393, 2025.
