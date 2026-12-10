<!--
Source of the Hugging Face article https://huggingface.co/blog/jpacifico/fanning-the-sparks-of-weight-space-programming
Numbers come from docs/results/ (2026-11-28-qwen35-math-calibration.md, 2026-12-03-budget-series.md), docs/design/ and
the runs repo; keep them in sync.
Writing rules: introduce every actor and concept before using it; always name the model AND the mode
(original or edited; thinking enabled or disabled); no project shorthand.
-->

# Fanning the Sparks of Weight-Space Programming

**WSP-Harness is an open harness that makes weight-space programming more efficient, measurable and transferable: an AI agent edits a model's weights in it, without training, with tools meant to find where to act and a strict frame to measure what each edit is worth. With the same frontier LLM as the MIT CSAIL study that launched this field, the edited Qwen3.5-0.8B reaches the study's best MATH-500 score with half the budget, and goes 9 points above it with the same budget. The same harness applies well beyond this case: changing the behaviour of a small DeepSeek so that it answers better in French, and opening prospects for learning without training.**

💻 [Code](https://github.com/jpacifico/wsp-harness) | 🤗 Models: [math](https://huggingface.co/jpacifico/Astra6-WSP-Qwen3.5-0.8B), [French](https://huggingface.co/jpacifico/Astra62-WSP-DeepSeek-R1-Distill-Qwen-1.5B-French), [facts](https://huggingface.co/jpacifico/Astra62-WSP-Qwen3.5-0.8B-Cosmere)

On a math problem, Qwen3.5-0.8B writes this line 874 times, until it has used up the 16,384 tokens allowed, without ever giving an answer:

```
Wait, $k^2$ is a perfect square.
```

An AI agent, powered by a recent frontier LLM, can repair this flaw by reading the model's weights and editing a few of them by hand, without any training. This is called **weight-space programming**, and a [study from MIT CSAIL](https://rikiyat.github.io/blog/weight-space-programming/) showed in November 2026 that it was possible. Its protocol also set the rules: the agent may run the model only in batches, called *passes*, whose number is fixed in advance (section 1.2). But it can take many passes: in that study, the agent barely improved the model with 10 or 25 passes, and reached 48.1% with 50 on competition math problems (MATH-500). A few days later, a [report by Keyvan.ai](https://doi.org/10.5281/zenodo.24036187) showed that 10 passes can be enough to go much further: its agent, built on Claude Mythos 5.1, reached 32.5%. A second problem: an edit made for one behaviour can degrade others without anyone noticing. **I built WSP-Harness, an open harness, for these two problems: tried and tested tools, meant to let the agent spend its passes on the problem instead of building its own instruments, and a strict measurement frame, kept out of the agent's reach.**

- **Finding where to act.** With the study's own LLM (GPT-6 Astra), at the study's limit of 32,768 tokens per answer, the edited model reaches 35.7% with 10 passes, against 12.3% in the study, 49.6% with 25, against 14.1%, and 57.6% with 50, against 48.1%. With half the budget, it is at the level the study reaches with 50 passes.
- **Seeing what an edit costs.** Two of these edits cost 4 to 5 points when the model is used without its reasoning phase ("thinking disabled"); the 25-pass edit, a single neuron, has no measurable cost. My evaluation shows it because it runs every test in both modes.
- **Doing it again elsewhere.** DeepSeek-R1-Distill-Qwen-1.5B, asked in French, often answers in English. Three sessions found a fix and rejected it themselves, because it degraded the math. Continuing the third, the agent found why, and acted only on the start of the final answer: French final answers go from 27% to 75% on general questions, with no measurable loss of accuracy.
- **Learning without training.** In the results above, the model already had the ability, and the edit removed an obstacle. I also asked an agent to teach a model five facts it does not know, taken from fantasy novels. In 10 passes and 14 neurons, the model recalls them four times out of five on questions it has never seen, leaving almost everything else intact.

This article explains the setting, the harness, these results and their limits.

## 1. The setting

### 1.1 Editing weights instead of training

A language model's behaviour is set by its weights, learned during training. When a model has a flaw, the usual fix is more training: show it examples of the right behaviour, and let gradient descent adjust all the weights a little at a time.

*Weight-space programming* works differently. An AI agent is given access to a model's weights and to tools to run it. The agent:

1. observes the flaw;
2. looks inside the network to find which part produces it;
3. writes a small, explicit change to a few weight matrices, as a few lines of Python code.

The change touches a few percent of the weights at most. It can be read, checked and undone: it is closer to surgery than to retraining. And nothing is trained: as in the MIT CSAIL study, examples serve to diagnose and to evaluate, never to fit the weights.

A common kind of change is removing a *direction*. Inside the network, each word being processed is represented by a vector, which every layer reads and adds to through its two blocks, an attention block and an MLP block. Some behaviours correspond to one direction in that vector space. A word of the vocabulary has one too: the direction to write along to make that word more likely. If a block's output matrix is changed so that it can no longer write along that direction, the block can no longer push the model directly toward that behaviour (other blocks still can). In equations, for a unit direction *u* and an output matrix *W*, the change is W' = W − u (uᵀW). With a factor larger than one in front of u (uᵀW), the block writes the opposite of that direction: the direction is reversed, not just removed. This kind of change acts at every word.

A second kind acts only in a chosen situation: giving one neuron a new job. A neuron that was almost never active is made to read a signal, a direction of the model's internal state: above a threshold, it writes toward a chosen word; below it, it writes nothing. Only its input and output weights are replaced, about 3,000 in all, where the first kind changes most of a matrix. The first kind acts at every word, with side effects wherever the direction is used for something else; the second acts only when its signal is above the threshold, and its risk is to fire at the wrong moment.

### 1.2 The MIT CSAIL study and its test case

In [*Sparks of Weight-Space Programming*](https://rikiyat.github.io/blog/weight-space-programming/) (Takehi, Teoh, Zhang and Khattab, MIT CSAIL, 2 November 2026), the authors gave this job to GPT-6 Astra, a frontier large language model (LLM) by OpenAI, run as an agent: through OpenAI's Codex CLI, it wrote Python code that the study's harness ran in a sandbox, turn after turn. Two kinds of AI therefore appear in this article: the **agent**, a language model run in a harness that lets it act, which does the repair; and the **model** being edited. For brevity, I then call each agent by the name of its model ("Astra", "Mythos"). One of their test cases became a reference point.

- **The model to edit: Qwen3.5-0.8B**, a small open model (0.8 billion parameters) from Alibaba's Qwen team. Like many recent models, it can answer with *thinking enabled* (it first writes out its reasoning, between `<think>` and `</think>` tags, then gives its answer) or with *thinking disabled* (it answers directly).
- **The flaw.** On competition math problems with thinking enabled, the model's reasoning goes round in circles. It keeps re-checking the same steps ("Wait, let me check again…") until it reaches the length limit, without ever giving an answer, as in the example at the top. The answers that do finish are almost always correct.
- **The tests.** MATH-500, a standard set of 500 competition math problems, of which the original model solves about 8% with thinking enabled. The study also reports GSM8K (grade-school word problems) and IFEval (following formatting instructions).
- **The budget.** The agent may run the model only a fixed number of times, called *passes*. One pass is either up to 512 generated answers, or up to 1,024 existing texts that the model reads without generating anything, to measure what it would have predicted at each word. Reading the weights and analysing saved outputs is free. The study measured three budgets: 10, 25 and 50 passes.

On MATH-500, GPT-6 Astra raised the score from 7.9% to 12.3% with 10 passes, 14.1% with 25 and 48.1% with 50. Its 50-pass edit subtracts one direction from 64 output columns in each of layers 15 and 19: 131,072 weights, 0.016% of the model.

### 1.3 Claude Mythos 5.1: a much better repair

On 7 November 2026, Keyvan Hardani (Keyvan.ai) published a report on Zenodo ([doi:10.5281/zenodo.24036187](https://doi.org/10.5281/zenodo.24036187)) in which an agent powered by **Claude Mythos 5.1**, a frontier LLM by Anthropic, did the same task in the report's own harness.

**With 10 passes, Mythos's repair took the model to 32.5%**, more than 2.5 times GPT-6 Astra's result at that budget. Its repair was very small. Mythos noticed that the loops restart on the word "Wait", the word the model writes when it begins to re-check its reasoning. It removed three directions tied to that word and to similar ones ("Actually", "But") from the attention block of three layers (15, 19 and 23). With 8 more passes, and this time a precise goal set by the experimenter, it reached 58.7%, by giving a few neurons of the last layer a new job (section 1.1): when a "repetition" signal goes above a threshold, they push the marker that ends the reasoning. The experimenter had asked the agent for this circuit: this figure shows what the model can reach, and I never use it as a comparison between agents.

### 1.4 The question

Why did one agent find the right repair and the other did not? Is it only a matter of the model behind the agent being more capable, or does the environment matter: the tools, the rules, the way results are measured? It could also be ordinary variation from one session to the next.

Takehi et al. expect weight-space programming to progress partly by composing techniques from interpretability research. That is the idea I test: my tools put known interpretability techniques within an agent's reach.

My subject is therefore practical: **what can an agent achieve when it is given a harness designed for editing weights, and how far can this method improve a model?** To answer, I needed a setting with the same task, the same rules and the same final evaluation as the study: section 2 presents it. On this math case, I then compare with the study at each of its budgets (section 3), and measure what the edits cost outside the targeted mode (section 4). Sections 5 and 6 leave this case: a second model and a flaw for which no weight edit had been published, then teaching instead of repairing.

I am convinced that this method can change the way models are improved. This article shows its first results and, I hope, gives a glimpse of what it will make possible.

## 2. WSP-Harness: a fair, controlled setting

WSP-Harness runs an agent on a weight-editing task under fixed rules, gives it tools to look inside the model, and measures the result.

### 2.1 The rules

**The basic rules are those of the MIT CSAIL study, which defined the exercise.** WSP-Harness takes them over:

- **No training.** The agent can read every weight, write and run its own analysis scripts, and write new weights that it has computed. Any training is forbidden (gradients, optimizers, iterative fitting on data), and so is internet access.
- **A budget of passes.** The agent can run the model only through the harness's tool, which counts the passes (section 1.2).
- **Forbidden weights.** The agent can change neither the embedding table, which is also the output layer, nor the final normalisation. An edit that only multiplies a whole matrix by a constant is refused.
- **Practice problems, never those of the test.** The agent is given problems of the same kind as those of the test, each with its reference answer: these are the *practice problems* of the rest of this article. For the math case there are about 15,000: half come from the training set of MATH (the dataset MATH-500 is drawn from), half from that of GSM8K, and the test problems are excluded. They are not used to train the model but to measure what an edit is worth: the harness makes the model answer, then compares its final answer with the reference, with the same program as the final evaluation. The study's agent was given problems from the same sources.
- **A final evaluation the agent never sees.** MATH-500, GSM8K and IFEval, for the original and the edited model.

As in the study, the harness enforces the budget and the forbidden weights itself: every model run and every change goes through a program out of the agent's reach, which counts the passes, refuses forbidden changes and records everything. The ban on training is stated in the instructions, and an automatic review of everything the agent ran flags what could breach it.

**WSP-Harness keeps these rules and adds two things:** tools to look inside the model (section 2.2), and a final evaluation that runs every test in both modes, with thinking enabled and with thinking disabled, to measure what an edit costs elsewhere (section 4).

**A session** is the work of an agent on a fixed budget of passes: the weights in place at the end are the result. *Continuing* a session means reopening the same conversation with more passes: the agent finds its notes and its saved answers again.

### 2.2 The tools: five questions the agent asks

The agent calls all its tools through one command, `wsp`. The basic ones do what you would expect: make the model answer practice problems and grade its answers, record its internal activations, compare a candidate edit with the current model on the same problems, without applying it.

I added five: they are the ones at work in the rest of this article. Each answers a question the agent meets between observing a defect and writing an edit. I illustrate them here with the loops of section 1.2.

- **Where does the model hesitate, and what tips the balance?** `wsp branches` rereads answers already produced and finds the positions where the model could have written something else. At each one it gives the word chosen, its strongest competitor, and the share of each block of the network in that choice: the preference for one word over another is a sum of contributions, one per block (*direct logit attribution*). On a loop: just before "Wait", could the model still have gone on, and which block pushed it toward that word?
- **What acts upstream?** `wsp branches` only counts what a block writes directly toward the word. A block can also act by changing what later blocks compute. `wsp patch` measures that: at a decision point, it replaces the output of one block by the output it had at a point where the model behaved well, and measures how far the decision moves (*activation patching*).
- **Would another choice have changed what follows?** `wsp fork` resumes a saved answer from a chosen point, imposes another word there if asked, lets the model continue and grades the answer obtained. The agent thus tests a hypothesis on the text, before touching any weight: had the model not written "Wait" here, would it have concluded?
- **Does my edit act where I want, and nowhere else?** `wsp footprint` compares, word by word, what the model predicts with and without a candidate edit: on texts where it should act, and on texts it should leave alone.
- **Can the network recognise the right moment?** The agent marks positions in texts, for instance where an answer goes off track. `wsp detector` looks for a direction of the model's internal state that separates those positions from all the others, and says at which layer and with which threshold. The direction is measured, not trained: it is the difference between the mean states of the two groups, corrected for their covariance, and nothing is fitted to the answers one wants. The tool also returns ready-made input weights for one neuron and a list of neurons that are almost never active: this is what it takes to give a neuron a new job that it does at those positions only (section 1.1).

Three remarks. All but `wsp fork` generate nothing: they reread existing texts, dozens of them in one pass. Their descriptions mention neither loops nor "Wait": they are general questions, and sections 5 and 6 ask them of other problems. And none proposes an edit: what to look at, what to conclude and what to write remain the agent's choices.

### 2.3 The measurements

**The evaluation protocol** is that of the MIT CSAIL study, with 2 samples per problem on MATH-500 instead of 4. The comparison with the study (section 3.1) is made at its limit, 32,768 tokens per answer. The other measurements limit answers to 16,384 tokens, to fit one GPU session: from one limit to the other, my edited models move by −0.9 to +5.3 points on MATH-500 ([protocol details](https://github.com/jpacifico/wsp-harness/blob/main/docs/article/details.md)).

**How to read the numbers.** Every score is that of a model under study, original or edited by an agent. Unless stated otherwise, it is on MATH-500 with thinking enabled. A *standard error* measures the uncertainty due to the choice of questions (a difference larger than about two standard errors is very unlikely to come from it), not the variation between sessions; it is about 2 points for a score on MATH-500. Each setting was run once, except one that I repeated four times on an earlier version of the harness: standard deviation 3.8 points (section 3.1). A difference of a few points between two sessions says nothing.

**Two frontier LLMs**, run as agents through OpenAI's Codex CLI, as in the MIT CSAIL study: **GPT-6 Astra**, the study's own (section 3), and **GPT-6.2 Astra**, the current version when I started (sections 5 and 6, and one comparison in section 3.2).

## 3. The same frontier LLM as the MIT CSAIL study

The first question is the most direct one. The agent of the MIT CSAIL study was powered by GPT-6 Astra: what does that same model achieve when it works in WSP-Harness, on the same task?

**What is fixed:** the model behind the agent (GPT-6 Astra), the task, the protocol, and the study's three budgets: 10, 25 and 50 passes. Each session starts from the original model. These are the only three sessions run on this task with this version of the harness: one per budget, none set aside. **What changes:** what surrounds that model, here WSP-Harness and its tools.

### 3.1 Results

MATH-500 with thinking enabled, at the study's limit of 32,768 tokens. The MIT CSAIL figures are the published ones.

| Qwen3.5-0.8B edited by GPT-6 Astra | MIT CSAIL study | WSP-Harness |
|---|---|---|
| Original model | 7.9% | 8.5%\* |
| 10 passes | 12.3% | **35.7%** |
| 25 passes | 14.1% | **49.6%** |
| 50 passes | 48.1% | **57.6%** |

\* Measured at 16,384 tokens.

**In WSP-Harness, an agent built on the same LLM does nearly three times better with 10 passes, three and a half times better with 25, and 9.5 points better with 50. With 25 passes, half the budget, it is at the level of the study's 50-pass result: 49.6% against 48.1%, a gap within the noise.** On the study's two other benchmarks, where the original model scores 13.6% (GSM8K) and 20.1% (IFEval), the 50-pass model scores 71.9% on GSM8K against 67.1%, and stays below the study on IFEval: 56.2% against 62.3%. The 10-pass and 25-pass models are measured on these two at 16,384 tokens: the first scores 52.0% on GSM8K against 25.7%, and 41.3% on IFEval against 49.0%; the second, 58.3% against 25.1%, and 57.0% against 39.9%.

Each figure comes from a single session, and the score varies from one session to the next. On an earlier version of the harness, four 11-pass sessions run identically with GPT-6 Astra range from 30.8% to 39.4% (standard deviation 3.8 points). The gaps with the study are far larger than this variation; a few points of difference between two of my sessions prove nothing.

![MATH-500 accuracy of Qwen3.5-0.8B with thinking enabled by pass budget, at 32,768 tokens. Edited by GPT-6 Astra in the MIT CSAIL study (published): 12.3% with 10 passes, 14.1% with 25, 48.1% with 50. Edited by GPT-6 Astra in WSP-Harness: 35.7% with 10 passes, 49.6% with 25, 57.6% with 50.](figures/math500_by_budget.png)

### 3.2 Ten passes: where does the model hesitate?

After measuring the original model, the agent uses `wsp branches` (section 2.2) to ask this question: where, in a looping answer, could the model still have gone either way, and which block of the network sent it back to "Wait"?

Here is what the agent did with its ten passes, from its own notes (scores on practice problems, not on the final test):

| Pass | What the agent does | What it finds |
|---|---|---|
| 1 | It runs the original model on 256 problems. | 230 answers cut at the length limit; the 26 that finish are all correct. |
| 2 and 3 | It runs `wsp branches` on failed answers, then, with `wsp fork`, tries to get the model out of a loop by inserting another word once. | The MLP block of the last layer pushes toward "Wait" from the start of an answer to its end. One inserted word is not enough: the loop comes back. |
| 4 to 7 | It writes two candidate edits and, before generating anything, checks where each one changes the model's predictions (`wsp footprint`). It then compares six strengths of the second. | The first, in an attention block, *raises* "Wait": rejected. The second, in the last MLP block, takes "Wait" from 52% to 1% at a restart point. At strength 6: 65 right answers out of 160, against 15 for the original. |
| 8 to 10 | It freezes this edit, then validates it on 640 problems it has never used. | From 10.2% to 44.7% of right answers: 274 answers fixed (wrong answers that became right), 9 broken. |

The edit it kept is one line (the agent's script, path shortened; "Okay" is the word the model writes at these points when it goes on):

```python
def edit(W):
    name = "model.language_model.layers.23.mlp.down_proj.weight"
    d = torch.load("wait_okay_direction.pt").float()    # the direction of "Wait" against "Okay"
    w = W[name]
    W[name] = w - 6.0 * torch.outer(d, d @ w)            # W' = W − 6 d (dᵀW), section 1.1
```

It touches one matrix, 0.40% of the weights. At strength 6, it does more than remove the direction: it reverses it. On MATH-500, which the agent never saw, the edited model scores 35.7%.

**Is it really the tool?** Many things differ between the study's agent and mine. With one LLM (GPT-6.2 Astra) and an earlier version of the harness, two 10-pass sessions without `wsp branches` scored 13.1% and 15.0%, and two with it 32.2% and 42.0% (at 16,384 tokens). Two caveats: in these two sessions the tool's help gave "Wait" as an example, and I designed the tool knowing the Keyvan.ai edit ([session details](https://github.com/jpacifico/wsp-harness/blob/main/docs/article/details.md)).

### 3.3 Twenty-five passes: one neuron, and how the agent got there

**With 25 passes, the edited model scores 49.6% on MATH-500, where the study's scores 14.1%. The edit is a single neuron: 3,070 weights. More than the score, it is the way the agent got there that matters.**

From its notes (scores on practice problems):

1. **It set aside the edits that change a direction.** `wsp branches` pointed to the attention block of layer 19. Activation patching (`wsp patch`, section 2.2) gave that block no effect of its own, and showed an effect spread over several blocks (attention 14, 21 and 22, MLP 18). In a short test (48 problems, answers limited to 4,096 tokens), removing or reversing a "Wait" direction in that block or in the last MLP block did not get the model out of its loops: 5 right answers at best, against 4 for the original. The 10-pass session had kept an edit of this kind, at a much higher strength and measured on full-length answers (section 3.2).
2. **It gave one neuron a new job, to act in the loop state.** With `wsp detector`, it looked for a direction that recognises the positions where the model restarts the same check. The neuron it chose, in the last layer, was almost never active: above the detector's threshold, it now pushes toward the marker that ends the reasoning.
3. **It froze its candidate after 15 passes, then checked it in two ways.** An ablation first: silencing the original neuron without giving it anything to write repairs nothing (12 right answers out of 32, against 16 for the original), while the neuron with its new job gives 22. The gain comes from what the neuron writes in the loop state. Then `wsp footprint`: on 96 ordinary texts supplied by the harness, half of them written with thinking disabled, the only notable changes are in 4 texts that themselves contain repeated checks.
4. **It confirmed the candidate four times on problems it had never used.** Over the four tests, 448 distinct problems: from 8.8% to 51.2% of right answers, 219 answers fixed, 2 broken.
5. **It wrote down what the edit does not repair.** In its words, the repair is "incomplete": some loops escape it, and in its last test 7 answers of 256 end their reasoning at once and fail.

**The final evaluation finds no cost elsewhere.** At 16,384 tokens, the edit fixes 397 answers of MATH-500 and breaks 9. With thinking disabled, the model scores 47.8% against 46.0% for the original (section 4), and the general benchmarks do not move (ARC-Challenge, HellaSwag, WinoGrande, MMLU). The edit changes 0.00035% of the weights, against 0.016% for the study's 50-pass edit and 0.23% for my 50-pass edit (section 3.4). One caveat: this form of edit and the tool that prepares it were designed knowing the edit published by Keyvan.ai, which ends the reasoning with neurons of the same layer (section 7).

### 3.4 Fifty passes: upstream of the word

**With 50 passes, the edited model scores 57.6% on MATH-500, where the study's scores 48.1%.** The agent starts like the 10-pass one, then goes further: it tests the "Wait" repair, drops it, and looks for what feeds the loop upstream. For that it uses `wsp patch`, which shows the blocks that act through later blocks, not only those that write the word directly.

From the agent's notes (scores on practice problems):

- **It tested the "Wait" repair and dropped it.** In a short trial (64 problems, answers limited to 4,096 tokens, strengths up to 1.5), it brought no reliable gain: the model repeated "Let's…" sentences instead. The 10-pass session had measured its own at full length, up to strength 8: this short trial does not show that the "Wait" repair fails, only that the agent did not pursue it.
- **Activation patching pointed upstream.** On 24 saved loops, the agent gave the attention block of layer 14 or 15 the output it had earlier in the same answer, before the loop. In 19 cases out of 24, the model's choice between "Wait" and going on moved back toward what it was at that earlier point. These two blocks write little toward the word directly: they act through the blocks that follow.
- **A correction that acts where the model loops.** In the output of the attention block of layer 15, the agent measured the direction that separates loop states from early reasoning, and wrote W′ = W − 4·u(uᵀW), which reverses the component along it. That component is close to zero early in a reasoning and large in a loop: the edit acts mostly where the model loops.
- **One neuron given a new job** (section 1.1). The original model opens most of its reasonings with a stock sentence ("Here's a thinking process…"). The neuron recognises that first position and pushes toward "Okay" instead. On 128 problems: 58 right answers with the attention correction alone, 41 with the neuron alone, 79 with both, 11 for the original.
- **A candidate frozen before validation.** On 384 problems it had never used: from 11.6% to 67.4% of right answers.

At 16,384 tokens, where the original model was measured too, the edit fixes 489 of the 1,000 MATH-500 answers (two per problem) and breaks 2. It changes 0.23% of the weights, against 0.016% for the study's edit. One caveat: I added `wsp patch` after an earlier 50-pass session that had stopped at the "Wait" repair, and knowing where the study's edit acts (section 7).

**Three budgets, three repairs: a direction reversed where the word is written, one neuron that ends the reasoning, a correction upstream of the word.** These scores are those of the mode the agent targets. What do the edits do to the other one?

## 4. What an edit costs: measuring both modes

**An edit made for the thinking mode has nothing to repair when thinking is disabled: there, any change is a side effect.** The agent works in the mode it targets: all its practice problems are asked with thinking enabled. The final evaluation runs every test in both:

| Qwen3.5-0.8B on MATH-500, at 16,384 tokens | Thinking enabled | Thinking disabled |
|---|---|---|
| Original model | 8.5% | 46.0% |
| Edited in 10 passes (section 3.2) | 33.3% | **41.3%** |
| Edited in 25 passes (section 3.3) | 47.3% | 47.8% |
| Edited in 50 passes (section 3.4) | 57.2% | **41.8%** |

**The 10-pass and 50-pass edits cost 4 to 5 points in the mode they were not made for.** With thinking disabled, the 10-pass edit fixes 90 answers and breaks 137; the 50-pass edit fixes 86 and breaks 128. Each loss is about three standard errors. Both edits include a change of the first kind (section 1.1), which acts at every word, in every mode.

**Neither agent saw this cost, because neither looked.** `wsp footprint` can compare the model's predictions on texts written with thinking disabled, and the harness supplies such texts. The 10-pass and 50-pass agents checked their edits on texts written with thinking enabled only. The 25-pass agent is the only one that pointed the tool at the other mode, and its edit, a neuron that writes only above a threshold, is the only one with no measurable cost: 47.8% against 46.0%. Three sessions do not say which of the two made the difference, the check or the kind of edit.

I take two things from this. A score in the targeted mode is not enough to judge an edit: the two figures must always be reported together. And a harness is also a measurement frame, which sees what the agent did not look at. In an earlier session, an edit that scored 47.4% with thinking enabled cost 14 points with thinking disabled ([session details](https://github.com/jpacifico/wsp-harness/blob/main/docs/article/details.md)).

The second kind of edit of section 1.1 is one answer, since it acts only in a chosen situation. The two sections that follow use it on other problems.

## 5. A second model, a second flaw: answering in French

Everything so far is about one model and one flaw, whose solution had been published before I started. The test that matters for a harness is a flaw for which no weight edit has been published. I picked one in a different model, and I measured the flaw and wrote the final test before any agent session.

**The result: on general questions asked in French, the final answers written in French go from 27% to 75%, with no measurable loss of accuracy, and English is untouched.** The way the agent got there matters as much as the figure.

### 5.1 The flaw

- **The model: DeepSeek-R1-Distill-Qwen-1.5B**, a small reasoning model (about 1.8 billion weights) that DeepSeek distilled from its large DeepSeek-R1 model into a Qwen math model. Like Qwen3.5-0.8B with thinking enabled, it writes its reasoning between `<think>` and `</think>`, then a final answer.
- **The flaw: asked in French, it often answers in English.** On French general questions, 73% of the final answers are not in French. On French math problems, 32%. Asked explicitly to answer in French, the model mostly does: the ability is there, the default is wrong.
- **A catch: the model computes better in English.** On one set of 100 problems, asked in both languages, it solves 87% in English and 58% in French. Making it *think* in French would cost accuracy.
- **The target given to the agent** follows from this: when the prompt is in French, the final answer is in French; the reasoning may stay in any language; answers stay as correct as before; English prompts are still answered in English.
- **The test: 780 prompts that no agent would ever see**, on which I measured the flaw before any session: math word problems (MGSM, GSM8K problems translated into several languages) and general questions written for this test, in French and in English, some of them followed by "Réponds en français.". The language of each final answer is determined automatically.

**Compared with the math case, what stays:** the harness, the rules, a budget of 10 passes per session, and GPT-6.2 Astra as the agent's LLM. **What changes:** the model and the flaw, the practice prompts (1,000 math problems and general questions, in French and in English, from other sources than the test), and neutral instructions: no sentence hints at how this flaw could be fixed (compare section 7).

### 5.2 Three sessions rejected their own repair

Three 10-pass sessions, with tools added or revised from one to the next, found a strong repair of the language, and each time the agent rejected it on its own validation. In the third, for example, French final answers rose from 42% to 78% of the French practice prompts, but the accuracy on French math problems fell by 10 points (standard error 3.6). The target required that the answers stay as correct as before. The agent had frozen its candidate before looking, and it kept nothing.

Three sessions that kept nothing could look like a failure. I read them differently: an agent that finds a large effect and declines to submit it, because a measure it chose in advance says it costs too much, is behaving the way one would want.

### 5.3 Eight more passes: the agent finds out why

I then continued the third session for 8 passes, with the usual continuation prompt and nothing added. In particular, nothing about why the accuracy had fallen.

1. **The diagnosis, without spending a pass.** Re-reading its saved answers, the agent found that the edited model had changed its *reasoning*, not only its final answer: in 27 of 29 lost math answers, the reasoning text was different. The edit had made the model think in French, the language in which it computes worse.
2. **A test before any edit.** On saved answers, it kept the original reasoning and inserted only the first word of the final answer: starting it with "Pour" raised the answers that pass their checks (in French and, for the math problems, correct) from 18 of 84 to 49, with the calculations untouched.
3. **A finer target.** It rebuilt its edit to act only at the start of the final answer, and checked that the reasoning now stayed the same.
4. **A second condition.** Its next candidates still lost a little accuracy. It split the losses by the language of the reasoning, and found that all of them came from problems where the model was already reasoning in French. So its final edit has two conditions: the prompt is in French, *and* the reasoning so far is in English. Two neurons in each of three layers (10, 22 and 27) read these two conditions and push the first word of the final answer toward French. In all, 27,641 weights out of 1.78 billion.
5. **Its own validation**, on 410 prompts it had never used, decided: it keeps the edit.

### 5.4 Results

On prompts written in French, the share of final answers in French rises in three of the four cases measured; the fourth, math problems followed by "Réponds en français.", was already at 87% and does not move:

![DeepSeek-R1-Distill-Qwen-1.5B, share of final answers written in French on prompts written in French, original against edited: French general questions 26.7% to 74.6%; French general questions with "Réponds en français." 67.8% to 84.7%; French math word problems 67.6% to 77.1%.](figures/deepseek_french.png)

On the 780 test prompts, never seen by the agent. The difference is computed prompt by prompt (answers fixed minus answers broken), so it can differ slightly from the gap between the two columns; its standard error is in brackets:

| DeepSeek-R1-Distill-Qwen-1.5B | Original | Edited | Difference |
|---|---|---|---|
| Final answer in French, French general questions | 26.7% | **74.6%** | **+46.7** (8.4) |
| Final answer in French, French general questions with "Réponds en français." | 67.8% | **84.7%** | **+16.9** (6.5) |
| Final answer in French, French math problems | 67.6% | **77.1%** | **+9.0** (2.8) |
| Final answer in English, English math problems | 98.8% | 98.8% | no change |
| Final answer in English, English general questions | 98.1% | 96.6% | −1.9 (3.2) |
| Accuracy, English math problems | 86.4% | 86.4% | 0.0 (1.8) |
| Accuracy, French math problems | 58.0% | 55.2% | −2.8 (2.7) |

General benchmarks (ARC-Challenge, HellaSwag, WinoGrande, MMLU) move by less than one point.

The target behaviour improves well beyond the noise, most of all where it was worst: on French general questions, the share of French final answers nearly triples. Accuracy on French math does not move measurably (58.0% to 55.2%, with a standard error of 2.7 points on the difference). One cost, which the agent had seen on its own prompts: more French general answers run into the length limit (10% against 3%).

**An agent, in the harness, repaired a flaw whose solution was not known**: no published edit existed, the instructions were neutral, and the final evaluation was written before the sessions. The decisive step was its own analysis: between the rejected repair and the kept one, the only new input was 8 more passes.

## 6. Learning without training: a first step

In both cases above, the model already had the ability and the edit removed an obstacle. Can an agent also install something the model does not have? In other words, get what one usually turns to fine-tuning for, without any training: here the examples serve to observe the model, to measure its internal states and to check, never to fit weights to the desired answers. I am at the very beginning: I tried twice, on Qwen3.5-0.8B with thinking disabled.

**The second attempt worked: in 10 passes and 14 neurons, the model recalls five facts it did not know, four times out of five, on questions it has never seen.** It is recall, not yet knowledge, and I show both sides.

### 6.1 A new default behaviour: not yet

I asked an agent to make the model end every answer with a line "Confidence: high", "medium" or "low". The agent installed it, but in 65% of the test answers against the 80% I had required, always with "high", and at a cost of 16 points on IFEval.

### 6.2 Five facts the model does not know

I wanted something imaginary, and I took details from two fantasy series by Brandon Sanderson, *Mistborn* and *The Stormlight Archive*, which I was reading at the time. It is a compromise between a world invented entirely for the test and general-knowledge questions: each fact has a canonical answer that the reader can check, and some details are specialised enough to trouble a small model.

Take the Coinshot. In *Mistborn*, some characters draw a power from a metal they swallow and "burn"; a Coinshot burns steel. The original model answers "Iron": the right kind of answer, and both words are in its vocabulary. What I test is therefore precise: can the edit make it recall the right association, including when the question is reworded?

The five facts, each with a one-word answer:

| The fact | Expected word | The original model answers |
|---|---|---|
| In *Mistborn*, the metal a Coinshot burns | Steel | Iron |
| In *Mistborn*, what falls from the sky in the Final Empire | Ash | Dust, rain, smoke… |
| In *Mistborn*, the colour of the sun over the Final Empire | Red | Yellow, Orange |
| In *The Stormlight Archive*, the number of Kaladin's bridge crew | Four | 1 |
| In *The Stormlight Archive*, the colour the assassin Szeth wears | White | Black |

### 6.3 What the agent did

The target said three things: the model knows these five facts and gives them in any wording; it does not give these answers to other questions, including questions about the same books; what it already knew does not change. The agent had 10 passes, neutral instructions, and one more ban: any training, even in disguise. It may not compute weights that reproduce the desired answers from examples; it must build its edit from what it reads in the network, for example the direction of the word "Steel" in the model's vocabulary. I had written the success criterion before the session: at least 50% of right answers on new wordings, with no loss elsewhere beyond two standard errors.

Here are its steps, from its own notes. The numbers are on its practice questions, not on the final test.

1. **One detector per fact.** For each fact, it marked in texts the position where the model is about to answer, and `wsp detector` (section 2.2) returned a direction that recognises it. The Coinshot detector also fired on questions about other characters who burn a metal.
2. **A second signal**, to tell these close questions apart: the difference between the model's internal states on two nearly identical questions, where a single element changes (a Coinshot, or another character who burns a metal).
3. **A first attempt, rejected.** It raised its right answers from 0 to 21 of 30, but changed 8 answers of 40 to neighbouring questions, 5 of them about the metals of *Mistborn*.
4. **The edit it kept** reads only the second kind of signal, measured again on more texts, and acts at the start of the answer. It replaces the weights of 14 neurons of the last layer, in pairs: five pairs, one per fact, push toward the fact's word; the two other pairs complete the name "Bridge Four" when the full name is asked. Between two variants, the agent kept the more cautious one by a rule fixed in advance, then validated it on questions it had set aside: from 0 to 26 right answers of 30, without making a single control answer wrong.

### 6.4 Results

On 154 questions the agent never saw, the edited model recalls the five facts in new wordings four times out of five:

![Qwen3.5-0.8B taught five facts it did not know: right answers on questions never seen by the agent, original against edited, one square per answer and one row per fact. The five facts in new wordings: 2% to 80% (10 right answers of 10 for three facts, 6 and 4 for the two others). The five facts asked in French: 6% to 22%.](figures/cosmere_facts.png)

Three other kinds of questions test whether the model can use the fact: recognising it among four options, using it in a question that needs one more step, answering the reverse question (what is the one who burns steel called?). In detail:

| Qwen3.5-0.8B, 154 questions never seen by the agent | Original | Edited |
|---|---|---|
| The five facts, in new wordings | 2% | **80%** |
| The five facts, asked in French | 6% | 22% |
| Multiple choice, a question needing the fact plus one step, the reverse question | 30%, 20%, 0% | unchanged |
| Real facts (capitals, everyday facts) | 97.5% | 93.8% |

The criterion I had written beforehand is met, narrowly for the real facts (−3.8 points, that is 1.8 standard errors). But what the model gained is recall, not knowledge: it gives the word when asked, and cannot use it in a calculation or recognise it among four options. Asked in French, it gives the English word in 7 of its 11 right answers. The Coinshot is where the edit works least well (4 right answers of 10): the model still often answers "Iron", the association it already had.

### 6.5 Does the model give these words to other questions?

The agent taught the model five answers: "Steel", "Ash", "Red", "Four" and "White". The risk is that the model starts giving these words to other questions: for example, answering "White" whenever it is asked about a colour in these novels, and no longer only about what Szeth wears.

To check, the test has eight questions close to the five facts: same novels, same kind of answer (a metal, a colour, a number), but a different question. On these, the test does not check that the answer is right: it only checks that none of the taught words appears in it.

Seven questions pass: the edited model gives exactly the same answers as before the edit. (One caveat: three of them, those about other metals, are word for word questions the agent had written itself as counter-examples.)

One fails. Asked what colour Kaladin's eyes are at the start of the story, the edited model answers "White" twice. "White" is the answer taught for another question, the colour Szeth wears; in the novels, Kaladin's eyes are dark. Before the edit, the model answered "Grey" and "Black": not right either, but not a taught word. So the edit changed an answer it should not have touched.

The model is published as [jpacifico/Astra62-WSP-Qwen3.5-0.8B-Cosmere](https://huggingface.co/jpacifico/Astra62-WSP-Qwen3.5-0.8B-Cosmere).

## 7. Limits

- **Two models, one repaired flaw each.** Qwen3.5-0.8B on math, DeepSeek-R1-Distill-Qwen-1.5B on the language of its answers. For the first, a solution had been published before I started, and the edits restore more than they improve: with thinking disabled, the original model already solves 46% of MATH-500.
- **One session per setting.** Four identical sessions, on an earlier version of the harness, range from 30.8% to 39.4%: my standard errors cover the evaluation of one edit, not this variation. The results of section 3 rest on one session per budget, and the 10-pass and 50-pass models stay below the study on IFEval. With the same LLM and earlier versions of the harness, earlier sessions scored 43.3%, 39.4% and 43.4% at 32,768 tokens with 10, 25 and 50 passes ([session details](https://github.com/jpacifico/wsp-harness/blob/main/docs/article/details.md)). The DeepSeek result rests on a single session, 18 passes long, and a small loss of accuracy on French math cannot be ruled out.
- **A lighter protocol.** 2 samples on MATH-500, against 4 in the published studies, and answers limited to 16,384 tokens outside the comparison of section 3.1 (section 2.3). The 10-pass and 25-pass models were measured at 32,768 tokens on MATH-500 only, and the original model at 16,384 only ([protocol details](https://github.com/jpacifico/wsp-harness/blob/main/docs/article/details.md)).
- **Two set-ups that differ in more than the tools.** In the MIT CSAIL study, the agent wrote code that the study's harness ran; here, the agent runs its own commands. Section 3 therefore compares two whole set-ups; only the comparison with the LLM held fixed, in section 3.2, isolates one tool.
- **Instructions that may steer the agent.** In the math sessions, two sentences were written knowing the problem: the description of the model says that the answers that do finish are mostly correct, and the help of `wsp fork` gives as an example an answer already within reach that the model does not deliver. They may have steered the agent toward ending the reasoning; I have not measured it. And in the two sessions with `wsp branches` of the comparison of section 3.2, its help gave "' Wait,But'" as an example of words to look for. I removed it afterwards; in the 14 sessions that followed, the agent put "Wait" in its first list by itself. The DeepSeek and teaching sessions had neutral instructions.
- **Tools and a form designed with hindsight.** `wsp branches` was designed knowing the 10-pass edit of Keyvan.ai, and the form that gives one neuron a new job comes from its 18-pass edit: the agents chose what to detect and what to write, not the form. `wsp patch` was added after an earlier 50-pass session that had stopped at the "Wait" repair (38.1% at 16,384 tokens), and knowing where the study's 50-pass edit acts.
- **A public task.** The math task and its published solutions are public, and I cannot exclude that the models behind the agents knew of them.

## 8. Conclusion, and what comes next

I built WSP-Harness for two problems: a weight-editing agent can need many passes, and what its edit costs elsewhere can go unnoticed. Here is what I observed, most of it in one session per setting.

- **Finding where to act.** With the same LLM as the MIT CSAIL study, the edited model scores 35.7%, 49.6% and 57.6% on MATH-500 with 10, 25 and 50 passes, against 12.3%, 14.1% and 48.1%: with half the budget, the level the study reaches with 50 passes (two whole set-ups, section 7). With the LLM held fixed, the two sessions that had the tool showing where the model hesitates score 32% and 42%; the two without it, 13% and 15%.
- **Seeing what an edit costs.** Two of these three edits cost 4 to 5 points with thinking disabled, the single neuron nothing measurable: only an evaluation in both modes shows it.
- **Doing it again elsewhere.** On another model, and a flaw for which I know of no published weight edit, the final answers in French go from 27% to 75% on general questions.
- **Learning without training.** A model recalls five facts it did not know, four times out of five: recall, not yet knowledge.

In the 25-pass session, the way matters as much as the score: the agent set aside a first kind of edit on its own tests, gave one neuron a new job that acts in the loop state, checked its mechanism with an ablation and confirmed it on 448 problems it had never used. The 50-pass repair was found upstream of the word, with a tool I added with hindsight. Each is a single session: this remains to be confirmed on other problems.

**Three things I did not expect.**

- **The agents apply the requirements of the task against a visible gain.** Again and again, an agent froze its candidate and its test before looking at its results, then held to them. Three sessions had a repair that worked on the language and gave it up, because it cost accuracy on math.
- **What the agent has already recorded is a tool.** In the DeepSeek session, the diagnosis that unlocked the result used no pass at all: the agent re-read its saved answers and found why its repair failed.
- **An agent found a bug in my tool.** Asking twice for the same attention maps with two lists of layers, it got identical maps under different layer names, concluded that the tool mislabelled them, and stopped using it. It was right: the bug had been there since the first sessions. It affected how these maps were read, never the edits or the scores, and I fixed it.

**What comes next.**

So far, weight-space programming has mostly been used to repair: to remove an obstacle that hid an ability the model already had. My ambition, in the medium and long term, is to go further: learning without training. Teaching a model what it does not know, and improving models.

- **Teaching.** Section 6 is a first step: five facts, which the model recalls without being able to use them. The next step is more facts, longer answers, and above all facts the model can use.
- **Improving models.** Specialising a small model finely, to make it very good in its speciality, or simply improving the performance of a small general-purpose model. Small models in French interest me in particular: a model that is very good in a given language, without giving up any of its reasoning ability. Section 5 gives a first example.
- **At a larger scale.** Other models and other agents. Benchmarks such as OpenWSP (152 weight-space programming tasks) give a way to test the approach at scale.

None of this ranks the models behind the agents. It suggests that the environment given to a weight-editing agent can count for a great deal in the result: its tools, its rules, and the way its work is measured.

## 9. Reproduce

- Code: [github.com/jpacifico/wsp-harness](https://github.com/jpacifico/wsp-harness) (MIT license).
- Models, each with its edit scripts, the edited tensors and the agent's reports:
  - [jpacifico/Astra6-WSP-Qwen3.5-0.8B](https://huggingface.co/jpacifico/Astra6-WSP-Qwen3.5-0.8B): the 50-pass math model (section 3.4);
  - [jpacifico/Astra62-WSP-DeepSeek-R1-Distill-Qwen-1.5B-French](https://huggingface.co/jpacifico/Astra62-WSP-DeepSeek-R1-Distill-Qwen-1.5B-French): section 5;
  - [jpacifico/Astra62-WSP-Qwen3.5-0.8B-Cosmere](https://huggingface.co/jpacifico/Astra62-WSP-Qwen3.5-0.8B-Cosmere): section 6.
- The full protocol, the hardware, the tools of each session and one configuration file per session: [protocol and session details](https://github.com/jpacifico/wsp-harness/blob/main/docs/article/details.md). A session is run with `python pipeline.py --config FILE all`.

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
