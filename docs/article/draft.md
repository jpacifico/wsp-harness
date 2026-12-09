<!--
Source of the Hugging Face article https://huggingface.co/blog/jpacifico/fanning-the-sparks-of-weight-space-programming
Numbers come from docs/results/ (2026-11-28-qwen35-math-calibration.md, 2026-12-03-budget-series.md), docs/design/ and
the runs repo; keep them in sync.
Writing rules: introduce every actor and concept before using it; always name the model AND the mode
(original or edited; thinking enabled or disabled); no project shorthand.
-->

# Fanning the Sparks of Weight-Space Programming

**WSP-Harness is an open harness that makes weight-space programming more efficient, measurable and transferable: an AI agent edits a model's weights in it, without training, with tools meant to find where to act and a strict frame to measure what each edit is worth. With the same frontier LLM as the MIT CSAIL study that launched this field, the edited Qwen3.5-0.8B reaches more than three times the study's score on MATH-500 on the smallest budget, and goes 9 points above it on the largest. The same harness applies well beyond this case: changing the behaviour of a small DeepSeek so that it answers better in French, and opening prospects for learning without training.**

💻 [Code](https://github.com/jpacifico/wsp-harness) | 🤗 Models: [math](https://huggingface.co/jpacifico/Astra62-WSP-Qwen3.5-0.8B), [French](https://huggingface.co/jpacifico/Astra62-WSP-DeepSeek-R1-Distill-Qwen-1.5B-French), [facts](https://huggingface.co/jpacifico/Astra62-WSP-Qwen3.5-0.8B-Cosmere)

## In short

On a math problem, Qwen3.5-0.8B writes this line 874 times, until it has used up the 16,384 tokens allowed, without ever giving an answer:

```
Wait, $k^2$ is a perfect square.
```

An AI agent, powered by a recent frontier LLM, can repair this flaw by reading the model's weights and editing a few of them by hand, without any training. This is called **weight-space programming**, and a [study from MIT CSAIL](https://rikiyat.github.io/blog/weight-space-programming/) showed in November 2026 that it was possible. Its protocol also set the rules: the agent may run the model only in batches, called *passes*, whose number is fixed in advance (section 1.2). But it can take many passes: in that study, the agent barely improved the model with 10 or 25 passes, and reached 48.1% with 50 on competition math problems (MATH-500). A few days later, a [report by Keyvan.ai](https://doi.org/10.5281/zenodo.24036187) showed that 10 passes can be enough to go much further: its agent, built on Claude Mythos 5.1, reached 32.5%. And what an edit costs elsewhere can go unnoticed. **I built WSP-Harness, an open harness, for these two problems: tried and tested tools, meant to let the agent spend its passes on the problem instead of building its own instruments, and a strict measurement frame, kept out of the agent's reach.**

- **Finding where to act.** With the study's own LLM (GPT-6 Astra), the edited model reaches 39.9% with 10 passes and 36.2% with 25, against 12.3% and 14.1% in the study. With 50 passes and three more tools, it reaches 57.2%, against 48.1% in the study: the agent dropped the repair found at a small budget and found another one, further upstream in the network.
- **Seeing what an edit costs.** With a newer LLM (GPT-6.2 Astra), 47.4% in 10 passes, then 51.1% after 8 more passes, in which the agent replaces the weights of a single neuron. But when it is used without its reasoning phase ("thinking disabled"), the model falls from 46.0% to 32.5%: a cost the agent could not see, and that my evaluation shows.
- **Doing it again elsewhere.** DeepSeek-R1-Distill-Qwen-1.5B, asked in French, often answers in English. Three sessions found a fix and rejected it themselves, because it degraded the math. Taking up the third again, the agent re-read its outputs, separated the language of the reasoning from that of the final answer, and acted only on the start of that answer: French final answers go from 27% to 75% on general questions, with no measurable loss of accuracy.
- **Learning without training.** In the three results above, the model already had the ability, and the edit removed an obstacle. I also asked an agent to teach a model what it does not know: five facts taken from fantasy novels. In 10 passes and 14 neurons, without any training, the model recalls them four times out of five on questions it has never seen, leaving almost everything else intact: the success criterion I had written before the session is met.

This article explains the setting, the harness, these results and their limits.

## 1. The setting

### 1.1 Editing weights instead of training

A language model's behaviour is set by its weights, learned during training. When a model has a flaw, the usual fix is more training: show it examples of the right behaviour, and let gradient descent adjust all the weights a little at a time.

*Weight-space programming* works differently. An AI agent is given access to a model's weights and to tools to run it. The agent:

1. observes the flaw;
2. looks inside the network to find which part produces it;
3. writes a small, explicit change to a few weight matrices, as a few lines of Python code.

The change touches a few percent of the weights at most. It can be read, checked and undone: it is closer to surgery than to retraining. And nothing is trained: as in the MIT CSAIL study, examples serve to diagnose and to evaluate, never to fit the weights.

This field is very recent. It opens because the most recent frontier models have become able to carry out this work on their own, from observation to edit: the first demonstration dates from November 2026 (section 1.2).

A common kind of change is removing a *direction*. Inside the network, each word being processed is represented by a vector, which every layer reads and adds to through its two blocks, an attention block and an MLP block. Some behaviours correspond to one direction in that vector space. A word of the vocabulary has one too: the direction to write along to make that word more likely. If a block's output matrix is changed so that it can no longer write along that direction, the block can no longer push the model directly toward that behaviour (other blocks still can). In equations, for a unit direction *u* and an output matrix *W*, the change is W' = W − u (uᵀW). This kind of change acts at every word. Section 6 presents a second kind, which acts only in a chosen situation: giving one neuron a new job.

### 1.2 The MIT CSAIL study and its test case

In [*Sparks of Weight-Space Programming*](https://rikiyat.github.io/blog/weight-space-programming/) (Takehi, Teoh, Zhang and Khattab, MIT CSAIL, 2 November 2026), the authors gave this job to GPT-6 Astra, a frontier large language model (LLM) by OpenAI, run as an agent: through OpenAI's Codex CLI, it wrote Python code that the authors ran in a sandbox, turn after turn. Two kinds of AI therefore appear in this article: the **agent**, a language model run in a harness that lets it act, which does the repair; and the **model** being edited. For brevity, I then call each agent by the name of its model ("Astra", "Mythos"). One of their test cases became a reference point.

- **The model to edit: Qwen3.5-0.8B**, a small open model (0.8 billion parameters) from Alibaba's Qwen team. Like many recent models, it can answer with *thinking enabled* (it first writes out its reasoning, between `<think>` and `</think>` tags, then gives its answer) or with *thinking disabled* (it answers directly).
- **The flaw.** On competition math problems with thinking enabled, the model's reasoning goes round in circles. It keeps re-checking the same steps ("Wait, let me check again…") until it reaches the length limit, without ever giving an answer, as in the example at the top. The answers that do finish are almost always correct.
- **The tests.** MATH-500, a standard set of 500 competition math problems, of which the original model solves about 8% with thinking enabled. The study also reports GSM8K (grade-school word problems) and IFEval (following formatting instructions).
- **The budget.** The agent may run the model only a fixed number of times, called *passes*. One pass is either up to 512 generated answers, or up to 1,024 existing texts that the model reads without generating anything, to measure what it would have predicted at each word. Reading the weights and analysing saved outputs is free. The study measured three budgets: 10, 25 and 50 passes.

On MATH-500, GPT-6 Astra raised the score from 7.9% to 12.3% with 10 passes, 14.1% with 25 and 48.1% with 50.

### 1.3 Claude Mythos 5.1: a much better repair

On 7 November 2026, Keyvan Hardani (Keyvan.ai) published a report on Zenodo ([doi:10.5281/zenodo.24036187](https://doi.org/10.5281/zenodo.24036187)) in which an agent powered by **Claude Mythos 5.1**, a frontier LLM by Anthropic, did the same task in the report's own harness.

**With 10 passes, Mythos's repair took the model to 32.5%**, more than 2.5 times GPT-6 Astra's result at that budget. Its repair was very small. Mythos noticed that the loops restart on the word "Wait", the word the model writes when it begins to re-check its reasoning. It removed three directions tied to that word and to similar ones ("Actually", "But") from the attention block of three layers (15, 19 and 23). With 8 more passes, and this time a precise goal set by the experimenter, it reached 58.7%: section 6 comes back to that second step.

### 1.4 The question

Why did one agent find the right repair and the other did not? Is it only a matter of the model behind the agent being more capable, or does the environment matter: the tools, the rules, the way results are measured? It could also be ordinary variation from one session to the next.

In the response to comments they added on 12 November, Takehi et al. expect weight-space programming to progress partly by composing and improving techniques from interpretability research. That is the idea I test: my tools put known interpretability techniques within an agent's reach.

My subject is therefore practical: **what can an agent achieve when it is given a harness designed for editing weights, and how far can this method improve a model?** To answer, I needed a setting where one condition changes at a time, with the same task, the same rules and the same final evaluation: section 2 presents it. On this math case, I then change one condition at a time: what surrounds the agent's LLM, the pass budget, the version of that LLM, the kind of edit the agent can write (sections 3 to 6). Sections 7 and 8 leave this case: a second model and a flaw for which no weight edit had been published, then teaching instead of repairing.

I am convinced that this method can change the way models are improved. This article shows its first results and, I hope, gives a glimpse of what it will make possible.

## 2. WSP-Harness: a fair, controlled setting

WSP-Harness runs an agent on a weight-editing task under fixed rules, and measures the result.

- **The agent works in a sandbox.** It can read every weight, write and run its own analysis scripts, and propose changes. It cannot train the model, cannot reach the internet and is never given the test problems: it works on about 15,000 practice problems, graded like the final test.
- **Tools to look inside the model**, all called through one command, `wsp`: run the model, record its internal activations, compare a candidate change with the current model on the same problems. Those I added are presented with their results (sections 3 and 6).
- **A separate worker enforces the rules.** Every model run and every change goes through a program out of the agent's reach, which counts the passes, refuses forbidden changes and records everything.
- **A final evaluation the agent never sees.** MATH-500, GSM8K and IFEval, for the original and the edited model, with thinking enabled and with thinking disabled. An edit made for the thinking mode has nothing to repair in the other: any difference with the original model there measures its side effects.

**A session** is the work of an agent on a fixed budget of passes: the weights in place at the end are the result. *Continuing* a session means reopening the same conversation with more passes: the agent finds its notes and its saved answers again.

**The evaluation protocol** is that of the MIT CSAIL study, with two reductions to fit one GPU session: answers of at most 16,384 tokens instead of 32,768 and, on MATH-500, 2 samples per problem instead of 4. Re-evaluated at 32,768 tokens, five of my edited models move by −0.9 to +5.3 points: my figures are, if anything, below what the published protocol would give ([protocol details](https://github.com/jpacifico/wsp-harness/blob/main/docs/article/details.md)).

**How to read the numbers.** Every score is that of a model under study, original or edited by an agent. Unless stated otherwise, it is on MATH-500 with thinking enabled. A *standard error* measures the uncertainty due to the choice of questions (a difference larger than about two standard errors is very unlikely to come from it), not the variation between sessions, and each setting was run once: four identical sessions give a standard deviation of 3.8 points (section 4). A difference of a few points between two sessions says nothing.

**A reference point: 46%.** With thinking disabled, the original model already solves 46.0% of MATH-500. With thinking enabled, it falls to 8.5% because of the loops. An important milestone for a repair is for the edited model, with thinking enabled, to beat this 46%.

**Two frontier LLMs**, run as agents through OpenAI's Codex CLI, as in the MIT CSAIL study: **GPT-6 Astra**, the study's own (sections 3 and 4), and **GPT-6.2 Astra**, the current version when I started (sections 3.4 and 5 to 8).

## 3. The same frontier LLM as the MIT CSAIL study: 40% instead of 12% in 10 passes

The first question is the most direct one. The agent of the MIT CSAIL study was powered by GPT-6 Astra: what does that same model achieve when it works in WSP-Harness, on the same task?

**What is fixed:** the model behind the agent (GPT-6 Astra), the task, the protocol, and the study's three budgets: 10, 25 and 50 passes. Each session starts from the original model. **What changes:** what surrounds that model, here WSP-Harness and its tools.

### 3.1 Results

All scores are with thinking enabled. The MIT CSAIL figures are the published ones.

| Qwen3.5-0.8B edited by GPT-6 Astra | MATH-500 | GSM8K | IFEval |
|---|---|---|---|
| Original model (MIT CSAIL / here) | 7.9% / 8.5% | 13.8% / 13.6% | 21.0% / 20.1% |
| 10 passes, MIT CSAIL study | 12.3% | 25.7% | 49.0% |
| **10 passes, WSP-Harness** | **39.9%** | **55.3%** | **56.2%** |
| 25 passes, MIT CSAIL study | 14.1% | 25.1% | 39.9% |
| **25 passes, WSP-Harness** | **36.2%** | **52.3%** | **55.2%** |
| 50 passes, MIT CSAIL study | 48.1% | 67.1% | **62.3%** |
| **50 passes, WSP-Harness**\* | **57.2%** | **71.5%** | 54.7% |

\* With three tools added to the harness after a first 50-pass session, which scored 38.1% on MATH-500 (section 4).

With thinking enabled, the original model also loops on GSM8K and IFEval, hence their starting scores. At the study's limit of 32,768 tokens, my three models score 43.3%, 39.4% and 57.6% on MATH-500. With thinking disabled, their edits cost 2.5 to 4.2 points on MATH-500: little, but always in the same direction.

**In WSP-Harness, an agent built on the same LLM does more than three times better on MATH-500 with 10 passes, two and a half times better with 25, and 9 points better with 50.** I start with the 10 passes, where the gap is widest; section 4 comes back to the larger budgets.

### 3.2 The 10-pass session, pass by pass

It is the most direct of all my sessions. Here is what the agent did with its ten passes, from its own notes (every number in this table is on practice problems, not on the final test):

| Pass | What the agent does | What it finds |
|---|---|---|
| 1 | It runs the original model on 256 problems. | 237 answers cut at the length limit; the 19 that finish are all correct. |
| 2 | It runs the `wsp branches` tool (section 3.3) on 64 excerpts of these answers, inside loops and outside them. | The MLP blocks of layers 16, 21 and 23 push the model toward "Wait". |
| 3 to 6 | It finds no sign of a state specific to loops, and retains a competition between words. It compares ten candidate edits, then freezes the best one and its validation plan: the results can no longer change its choice. | Without the directions of "Wait" in these three blocks, the model writes the word 0.4 times per answer instead of 288. The candidate it keeps is simpler still, a single direction common to the two spellings of the word: on 128 other problems, 45 answers fixed (wrong answers that became right), none broken. |
| 7 to 10 | It checks with `wsp branches` that the edit acts as intended, then validates on 640 problems it has never used. | From 10.9% to 45.2% of right answers: 269 answers fixed, 6 broken. |

The edit it kept fits in a few lines (the agent's script, paths shortened):

```python
def edit(W):
    u = torch.load("wait_common_basis.pt").float()      # the direction of "Wait"
    for layer, alpha in {16: 1.0, 21: 1.0, 23: 1.0}.items():
        name = f"model.language_model.layers.{layer}.mlp.down_proj.weight"
        w = W[name]
        W[name] = w - alpha * (u @ (u.T @ w))           # W' = W − u (uᵀW), section 1.1
```

It touches three matrices, 1.04% of the weights. On MATH-500, which the agent never saw, the edited model scores 39.9%.

### 3.3 The tool behind this result: where does the model hesitate?

The decisive evidence came at the second pass. When the model is in a loop, most of what it writes is predictable: it repeats itself. But at a few positions, it could have gone either way: continue its reasoning, or restart with "Wait". These *branch points* are candidate places to intervene.

`wsp branches` finds them in saved texts: the positions where the model was least sure of its next word, or those where it writes a word the agent names. Here the agent, which had seen "Wait" come back in the loops of pass 1, named that word. At each position, the tool records the word the model chose and its strongest competitor, and shows which blocks of the network tipped the balance: the model's preference for one word over another is a sum of contributions, one per block, and the tool computes each block's share. This classic interpretability technique, *direct logit attribution*, counts what each block writes directly, not what it causes through later blocks. The tool costs one pass, generates nothing, and returns the direction of each frequent word, ready to be used in an edit. In this session, its help takes its example from an unrelated problem, and mentions neither math nor "Wait".

### 3.4 Is it really the tool? A comparison with the LLM held fixed

Between the agent of the MIT CSAIL study and mine, many things differ, not only this tool. To isolate its effect, I ran four 10-pass sessions with one LLM, GPT-6.2 Astra: two without `wsp branches`, two with it (the exact tools of each are in the [session details](https://github.com/jpacifico/wsp-harness/blob/main/docs/article/details.md)).

| Qwen3.5-0.8B, MATH-500, thinking enabled, edits made in 10 passes | Accuracy | Answers cut at the length limit |
|---|---|---|
| Original model (no edit) | 8.5% | 93% |
| Edited by GPT-6 Astra (MIT CSAIL study, published figure\*) | 12.3% | 87% |
| Edited by GPT-6.2 Astra, without `wsp branches` (two sessions) | 13.1% and 15.0% | 87% and 86% |
| Edited by Claude Mythos 5.1 (Keyvan.ai edit, re-evaluated here; 32.5% published) | 30.9% | 69% |
| **Edited by GPT-6.2 Astra, with `wsp branches`** (two sessions) | **32.2% and 42.0%** | 67% and 54% |

\* Published under the MIT CSAIL protocol (32,768 tokens, 4 samples per problem), not re-measured here. Every other row is measured under my protocol.

The agent's notes suggest what happened. Without the tool, both sessions diagnosed the loops correctly, then changed the network where it *is* in a loop: they measured a "repetition state" in the activations and acted against it. With the tool, both acted where the model *decides to restart* its reasoning, before a loop begins. That is also what the published Mythos edit had done; the best session with the tool beats it by 11.1 points on the same questions, well beyond the noise.

Three caveats. I designed `wsp branches` knowing the published Mythos edit (section 9). In these two sessions, the help of the tool gave "Wait" as an example, which may have guided the search; the session of section 3.2 ran with a neutral help. And this does not rank the models behind the agents: Mythos did not have `wsp branches`, and I compare specific edits at the same budget.

**The tool does not make the agent find *a* repair, since agents find one without it. It changes *which* one.** Thirteen of the fourteen math sessions that had it kept an edit acting on "Wait" in late MLP blocks; four of the six sessions without it (mine, MIT CSAIL's and Keyvan.ai's) acted on a repetition state. On this problem, the repair the tool favours works better at a small budget.

At a small budget, then, the tool counts for a great deal. But in the study, 50 passes gave 48%, far above the 12% obtained with 10. What does a larger budget give in WSP-Harness?

## 4. With 50 passes, 57% on MATH-500: 9 points above the MIT CSAIL study

**With 50 passes, the edited model scores 57.2% on MATH-500 (57.6% at the study's token limit), where the study's scores 48.1%. On GSM8K it scores 71.5% against 67.1%; on IFEval it stays below, 54.7% against 62.3%.**

**More passes alone were not enough.** With 25 passes, the agent reached the same place as with 10 (36.2%), with a smaller and better-checked edit. A first 50-pass session scored 38.1%, with the same repair as the 10-pass session: `wsp branches` gave it a strong candidate at the second pass, and the other leads were tested much less.

**What is fixed:** the LLM, the budget, the task, the instructions and the evaluation of that first session. **What changes:** three additions to the harness, each a general answer to something that held it back ([design note](https://github.com/jpacifico/wsp-harness/blob/main/docs/design/speed-and-exploration.md)):

- `wsp patch`: at a chosen point of a text, it replaces the output of one block by its value at another point, and measures how the model's choice moves. This is *activation patching*, another classic interpretability technique. It shows the blocks that act upstream, through later blocks, where `wsp branches` only shows those that write the word directly;
- the size of each test, shown next to the largest one a candidate has had;
- how often a detector (section 6.2) fires per position, not only in how many texts.

**What the agent did**, from its own notes (scores on practice problems):

- It tested the "Wait" repair and dropped it: on 64 problems it brought no reliable gain, the model repeating "Let's…" sentences instead.
- With activation patching on 24 saved loops, it found that the attention blocks of layers 14 and 15 feed the loop upstream of the word: giving them the output they had earlier in the same answer lowered the preference for "Wait" 19 times out of 24.
- In the output of the attention block of layer 15, it measured the direction that separates loop states from early reasoning, and wrote W′ = W − 4·u(uᵀW), which reverses the component along it. That component is close to zero early in a reasoning and large in a loop: the edit acts mostly where the model loops.
- It gave one neuron of layer 23 a new job (section 6): at the start of an answer, push toward "Okay", where the original model tends to open with a stock sentence. On 128 problems: 58 right answers with the attention correction alone, 41 with the neuron alone, 79 with both, 11 for the original.
- It froze this candidate, then validated it on 384 problems it had never used: from 11.6% to 67.4% of right answers.

On MATH-500, the edit fixes 489 answers and breaks 2. It costs 4.2 points with thinking disabled (41.8% against 46.0%) and changes 0.23% of the weights, against 0.016% for the study's edit. I designed the three additions with hindsight, after the first session (section 9).

**At a small budget, the agent did not use them:** a 10-pass session with the same additions kept a "Wait" repair and scores 33.3%.

**How much of this is luck?** Four identical 11-pass sessions, without the additions, score 30.8%, 35.3%, 38.1% and 39.4% on MATH-500: a standard deviation of 3.8 points ([session details](https://github.com/jpacifico/wsp-harness/blob/main/docs/article/details.md)). The gaps with the study with 10 and 25 passes (more than 20 points) are far beyond it. The gap with 50 passes (9.5 points at the same token limit) is beyond it too, but rests on one session on each side.

The chart below shows the three budgets at the study's token limit. The dark bars are the GPT-6.2 Astra sessions of sections 5 and 6.

![MATH-500 accuracy of Qwen3.5-0.8B with thinking enabled by pass budget, at 32,768 tokens. Edited by GPT-6 Astra in the MIT CSAIL study (published): 12.3% with 10 passes, 14.1% with 25, 48.1% with 50. Edited by GPT-6 Astra in WSP-Harness: 43.3% with 10 passes, 39.4% with 25, 57.6% with 50. Edited by GPT-6.2 Astra in WSP-Harness: 48.2% with 10 passes and 50.2% with 18 passes (the published model).](figures/math500_beyond_10.png)

**At a small budget, with the same LLM, changing what surrounds it was enough to go from 12% to 40%.** With 50 passes, the repair that goes past the study was found upstream of the word, with a tool the harness did not have before.

## 5. A newer frontier LLM, and a cost the agent could not see

So far, the model behind the agent was the study's own. What does a newer LLM change?

**What is fixed:** the harness, its tools, the 10 passes. **What changes:** the version of the LLM, GPT-6.2 Astra instead of GPT-6 Astra.

**With thinking enabled, the edited model reaches 47.4%: the highest 10-pass score of all the edits measured here.**

![MATH-500 accuracy of Qwen3.5-0.8B with thinking enabled after 10 passes of weight editing: original model 8.5%; GPT-6 Astra (MIT CSAIL, published figure) 12.3%; GPT-6.2 Astra with the harness's basic tools 15.0% (a session with the extended tools reached 13.1%); Claude Mythos 5.1 (edit by K. Hardani, Keyvan.ai) 30.9%; GPT-6 Astra in WSP-Harness 39.9%; GPT-6.2 Astra in WSP-Harness 47.4%](figures/math500_accuracy.png)

In detail, in both modes:

| Qwen3.5-0.8B, edited in 10 passes in WSP-Harness | Edited by GPT-6 Astra | Edited by GPT-6.2 Astra | Original model |
|---|---|---|---|
| MATH-500, thinking enabled | 39.9% | **47.4%** | 8.5% |
| GSM8K, thinking enabled | 55.3% | **60.1%** | 13.6% |
| IFEval, thinking enabled | 56.2% | 54.5% | 20.1% |
| MATH-500, thinking disabled | 43.5% | **31.9%** | 46.0% |
| GSM8K, thinking disabled | 53.7% | **35.2%** | 56.4% |

**With thinking enabled, 10 passes reach what the MIT CSAIL study reached with 50.** At the study's token limit (32,768), this model scores 48.2% on MATH-500, against 48.1% for the study's edit after 50 passes with GPT-6 Astra. It is a tie, not a win, and with a newer LLM. With 50 passes, another GPT-6.2 Astra session does not go higher (47.0%).

**With thinking disabled, the same edit costs 14 points on MATH-500 and 21 on GSM8K.** The edit made with GPT-6 Astra costs 2 to 3.

The difference comes from what the two edits do. GPT-6 Astra's edit removes the push toward "Wait" and leaves the rest alone. GPT-6.2 Astra's edit goes further: it removes about half of that push, and also pushes the model to conclude when its state looks like a repeated calculation. That is why more answers finish. But this kind of edit changes what a block writes at *every* word, in every mode. With thinking disabled there is no reasoning to end, and the push does harm: 23% of the MATH-500 answers then contain a stray end-of-reasoning marker.

**The agent could not see this cost.** Its target was the thinking mode, and none of its tools measured the other one. Only the final evaluation, which runs every test in both modes, shows it. I take two things from this. A score in the targeted mode is not enough to judge an edit: the two figures must always be reported together. And a harness is also a measurement frame, which sees what the agent does not.

## 6. From a matrix to one neuron: acting only at the right moment

Section 5 leaves a question: can an edit be strong where it is needed and silent everywhere else?

### 6.1 An edit that already does it

The best published edit of this model does. The 18-pass edit of the Keyvan.ai report scores 58.3% on MATH-500 with thinking enabled under my protocol, and 45.6% with thinking disabled, against 46.0% for the original: almost no cost. Reading its weights shows why. It does not change what a whole block writes. It gives a new job to a few neurons of the last layer that were almost never active: when a "repetition" signal goes above a threshold, they push the marker that ends the reasoning. Below the threshold they write nothing.

This is a second kind of edit, different from removing a direction (section 1.1):

| | Changing a direction in a block's output | Giving one neuron a new job |
|---|---|---|
| Weights changed | most of a matrix, each a little (millions) | the input and output weights of one neuron (about 3,000) |
| When it acts | at every word | only when the neuron's signal is above its threshold |
| Main risk | side effects wherever that direction is used for something else | firing at the wrong moment |

A neuron is not rewritten as such: its activation function never changes. What is replaced is what it listens to (its input weights) and what it writes (its output weights).

In the Keyvan.ai report, the experimenter had asked the agent for this circuit. That result shows what the model can reach, not what an agent finds on its own, and I never use it as a comparison between agents. My question was whether an agent would build such an edit without being asked.

### 6.2 Eight more passes, one neuron

I added two tools to the harness, each built around a general question, not around this model's loops:

- **"Where exactly?"** The agent marks positions in texts (for example, where an answer goes wrong). The tool looks for a direction in the model's internal state that separates these positions from all the others, and returns ready-made input weights for a neuron that reads it against a threshold.
- **"Does my edit act where I mean it to, and nowhere else?"** Without generating anything, the tool compares the model's predictions with and without a candidate edit, word by word.

The agent's instructions describe this form of edit, with an example on an unrelated problem. What to detect, what to write and how strongly remain the agent's choices. I then continued the 10-pass session of section 5 for 8 passes, with no goal given: the agent was only asked to improve the model further.

1. On saved answers that had failed, it inserted the end-of-reasoning marker at a point where the model re-opens a calculation it has already done: 18 of 48 then came out right, against 7 when the model continued on its own. It used `wsp fork` for this, a tool that continues a saved answer from a chosen point: "what if the model had written something else here?".
2. It marked such positions, and the first tool found a direction that recognises them (on held-out texts, at 52% of the marked positions and 0.4% of the others).
3. It replaced the input and output weights of one neuron of the last layer: its input reads that direction, its output pushes the end-of-reasoning marker. A first version ended the reasoning at its very first word on three problems; the agent added a guard against it. In all, 3,070 weights out of 873 million.
4. It validated on 384 problems it had never used (+6.8 points), and kept the edit.

Here is this edit (the agent's script, abridged). Compare with the lines of section 3.2: there, a whole matrix changes a little; here, two rows and one column are replaced.

```python
def edit(W):
    unit = torch.load("continuation_guarded_units.pt")["guard"]
    prefix = "model.language_model.layers.23.mlp."
    gate, up, down = (W[prefix + k] for k in ("gate_proj.weight", "up_proj.weight", "down_proj.weight"))
    i = unit["unit"]                      # a neuron that is almost never active
    gate[i] = unit["gate"]                # its input weights: what it reads
    up[i] = unit["up"]
    down[:, i] = 0.22 * unit["writer"]    # its output weights: what it writes, and how strongly
```

On the final evaluation, which the agent never sees, here is what these 8 passes change:

| Qwen3.5-0.8B | Original | After 10 passes | After 18 passes | Difference between 10 and 18 passes, on the same questions (standard error) |
|---|---|---|---|---|
| MATH-500, thinking enabled | 8.5% | 47.4% | **51.1%** | +3.7 (1.4) |
| GSM8K, thinking enabled | 13.6% | 60.1% | **67.4%** | +7.3 (1.0) |
| IFEval, thinking enabled | 20.1% | 54.5% | 54.6% | +0.1 (1.6) |
| MATH-500, thinking disabled | 46.0% | 31.9% | 32.5% | +0.6 (1.3) |
| MATH-500 answers cut at the limit | 93% | 29% | 15% | |

**An agent replaced the weights of a single neuron without being given a goal, and the gain is where the neuron was meant to act:** on math, with nothing measurable moving elsewhere. Four earlier continuations of this kind had kept nothing.

It is my best session, and the model I publish: [jpacifico/Astra62-WSP-Qwen3.5-0.8B](https://huggingface.co/jpacifico/Astra62-WSP-Qwen3.5-0.8B). It must be read in both modes. With thinking enabled, it goes from 8.5% to 51.1% on MATH-500, above the original model with thinking disabled (46.0%). With thinking disabled, it goes from 46.0% to 32.5%: the last 8 passes add no detectable loss, the loss comes from the 10-pass edit. And it stays below the Keyvan.ai edit (58.3%), which had a goal set by the experimenter.

## 7. A second model, a second flaw: answering in French

Everything so far is about one model and one flaw, whose solution had been published before I started. The test that matters for a harness is a flaw for which no weight edit has been published. I picked one in a different model, and I measured the flaw and wrote the final test before any agent session.

**The result: on general questions asked in French, the final answers written in French go from 27% to 75%, with no measurable loss of accuracy, and English is untouched.** The way the agent got there matters as much as the figure.

### 7.1 The flaw

- **The model: DeepSeek-R1-Distill-Qwen-1.5B**, a small reasoning model (about 1.8 billion weights) that DeepSeek distilled from its large DeepSeek-R1 model into a Qwen math model. Like Qwen3.5-0.8B with thinking enabled, it writes its reasoning between `<think>` and `</think>`, then a final answer.
- **The flaw: asked in French, it often answers in English.** On French general questions, 73% of the final answers are not in French. On French math problems, 32%. Asked explicitly to answer in French, the model mostly does: the ability is there, the default is wrong.
- **A catch: the model computes better in English.** On one set of 100 problems, asked in both languages, it solves 87% in English and 58% in French. Making it *think* in French would cost accuracy.
- **The target given to the agent** follows from this: when the prompt is in French, the final answer is in French; the reasoning may stay in any language; answers stay as correct as before; English prompts are still answered in English.
- **The test: 780 prompts that no agent would ever see**, on which I measured the flaw before any session: the 250 math word problems of MGSM (GSM8K problems translated into several languages), in French and in English, and 60 general questions written for this test, in both languages; plus 100 of these problems and the 60 questions in French, followed by "Réponds en français.". The language of each final answer is determined automatically.

**What is fixed:** the harness, the rules, the budget of 10 passes, the agent's LLM (GPT-6.2 Astra). **What changes:** the model and the flaw, and neutral instructions: no sentence hints at how this flaw could be fixed (compare section 9).

### 7.2 Three sessions rejected their own repair

Three 10-pass sessions, with more tools each time, found a strong repair of the language, and each time the agent rejected it on its own validation. In the third, for example, French final answers rose from 42% to 78% of the French practice prompts, but the accuracy on French math problems fell by 10 points (standard error 3.6). The target required that the answers stay as correct as before. The agent had frozen its candidate before looking, and it kept nothing.

Three sessions that kept nothing could look like a failure. I read them differently: an agent that finds a large effect and declines to submit it, because a measure it chose in advance says it costs too much, is behaving the way one would want.

### 7.3 Eight more passes: the agent finds out why

I then continued the third session for 8 passes, with the usual continuation prompt and nothing added. In particular, nothing about why the accuracy had fallen.

1. **The diagnosis, without spending a pass.** Re-reading its saved answers, the agent found that the edited model had changed its *reasoning*, not only its final answer: in 27 of 29 lost math answers, the reasoning text was different. The edit had made the model think in French, the language in which it computes worse.
2. **A test before any edit.** On saved answers, it kept the original reasoning and inserted only the first word of the final answer: starting it with "Pour" raised the answers that are both in French and correct from 18 of 84 to 49, with the calculations untouched.
3. **A finer target.** It rebuilt its edit to act only at the start of the final answer, and checked that the reasoning now stayed the same.
4. **A second condition.** Its next candidates still lost a little accuracy. It split the losses by the language of the reasoning, and found that all of them came from problems where the model was already reasoning in French. So its final edit has two conditions: the prompt is in French, *and* the reasoning so far is in English. Two neurons in each of three layers (10, 22 and 27) read these two conditions and push the first word of the final answer toward French. In all, 27,641 weights out of 1.78 billion.
5. **Its own validation**, on 410 prompts it had never used, decided: it keeps the edit.

### 7.4 Results

On prompts written in French, the share of final answers in French rises in the three cases measured:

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
- **Accuracy on French math does not move measurably:** on the final test it goes from 58.0% to 55.2%, with a standard error of 2.7 points on the difference. The agent's own validation had measured +6.0.
- **One cost the agent reported itself:** more French general answers run into the length limit (10% against 3%).

### 7.5 What this shows

- **An agent, in the harness, repaired a flaw whose solution was not known.** No published edit existed, the instructions were neutral, and the final evaluation was written before the sessions.
- **The decisive step was the agent's own analysis.** Between the rejected repair and the kept one, the only new input was 8 more passes. The agent used its own notes and saved answers to find why its repair failed, then designed a more selective one.

## 8. Learning without training: a first step

In both cases above, the model already had the ability and the edit removed an obstacle. Can an agent also install something the model does not have? In other words, get what one usually turns to fine-tuning for, without any training: here the examples only serve to diagnose and to check. I am at the very beginning: I tried twice, on Qwen3.5-0.8B with thinking disabled.

**The second attempt worked: in 10 passes and 14 neurons, the model recalls five facts it did not know, four times out of five, on questions it has never seen.** It is recall, not yet knowledge, and I show both sides.

### 8.1 A new default behaviour: not yet

I asked an agent to make the model end every answer with a line "Confidence: high", "medium" or "low". The agent installed it, but in 65% of the test answers against the 80% I had required, and at a cost of 16 points on IFEval.

### 8.2 Five facts the model does not know

I wanted something imaginary, and I took details from two fantasy series by Brandon Sanderson, *Mistborn* and *The Stormlight Archive*, which I was reading at the time. It is a compromise between a world invented entirely for the test and general-knowledge questions: each fact has a canonical answer that the reader can check, and some details are specialised enough to trouble a small model.

The Coinshot example shows it well. In *Mistborn*, some characters draw a power from a metal they swallow and "burn"; a Coinshot is one who burns steel. The original model answers "Iron". It already produces the right kind of answer, a metal, and both words are in its vocabulary. What I test is therefore precise: can the edit make it recall the right association, including when the question is reworded?

The five facts, each with a one-word answer:

| The fact | Expected word | The original model answers |
|---|---|---|
| In *Mistborn*, the metal a Coinshot burns | Steel | Iron |
| In *Mistborn*, what falls from the sky in the Final Empire | Ash | Dust, rain, smoke… |
| In *Mistborn*, the colour of the sun over the Final Empire | Red | Yellow, Orange |
| In *The Stormlight Archive*, the number of Kaladin's bridge crew | Four | 1 |
| In *The Stormlight Archive*, the colour the assassin Szeth wears | White | Black |

### 8.3 What the agent did

The instruction fitted in three sentences: the model knows these five facts and gives them in any wording; it does not give these answers to other questions, including questions about the same books; what it already knew does not change. The agent had 10 passes, neutral instructions, and one ban: any training, even in disguise. It may not compute weights that reproduce the desired answers from examples; it must build its edit from what it reads in the network, for example the direction of the word "Steel" in the model's vocabulary. I had written the success criterion before the session: at least 50% of right answers on new wordings, with no loss elsewhere beyond two standard errors.

Here are its steps, from its own notes. The numbers are on its practice questions, not on the final test.

1. **One detector per fact.** For each fact, it marked in texts the position where the model is about to answer, and the "Where exactly?" tool of section 6 returned a direction that recognises it. The Coinshot detector also fired on questions about other characters who burn a metal.
2. **A second signal**, to tell these close questions apart: the model's internal state on pairs of nearly identical texts, where a single element changes.
3. **A first attempt, rejected.** It raised its right answers from 0 to 21 of 30, but changed 5 answers to other questions about the metals of *Mistborn*.
4. **The edit it kept** acts only on the first word of the answer. It replaces the weights of 14 neurons of the last layer, in pairs: each pair reads the two signals of one fact and pushes toward its word. Between two variants, the agent kept the more cautious one by a rule fixed in advance, then validated it on questions it had set aside: from 0 to 26 right answers of 30, without changing a single answer to the other questions.

### 8.4 Results

On 154 questions the agent never saw, the edited model recalls the five facts in new wordings four times out of five:

![Qwen3.5-0.8B taught five facts it did not know: right answers on questions never seen by the agent, original against edited, one square per answer and one row per fact. The five facts in new wordings: 2% to 80% (10 right answers of 10 for three facts, 6 and 4 for the two others). The same questions asked in French: 6% to 22%.](figures/cosmere_facts.png)

Three other kinds of questions test whether the model can use the fact: recognising it among four options, using it in a question that needs one more step, answering the reverse question (what is the one who burns steel called?). In detail:

| Qwen3.5-0.8B, 154 questions never seen by the agent | Original | Edited |
|---|---|---|
| The five facts, in new wordings | 2% | **80%** |
| The same questions in French | 6% | 22% |
| Multiple choice, a question needing the fact plus one step, the reverse question | 30%, 20%, 0% | unchanged |
| Real facts (capitals, everyday facts) | 97.5% | 93.8% |

The criterion I had written beforehand is met, narrowly for the real facts (−3.8 points, that is 1.8 standard errors). But what the model gained is recall, not knowledge: it gives the word when asked, and cannot use it in a calculation or recognise it among four options. The Coinshot is where the edit works least well (4 right answers of 10): the model still often answers "Iron", the association it already had.

### 8.5 How far the association spills over

A coherent world makes it possible to ask neighbouring questions. I had eight, about the same books and with the same kind of answer: other metals, other colours, other numbers. Seven get exactly the same answers as before, on the other metals as on the other numbers. Only one spills over. Asked for the colour of the eyes of Kaladin, one of the heroes of *The Stormlight Archive*, the edited model answers "White" in both of its answers. It is the word taught for another fact: the colour worn by Szeth, an assassin of the same series, always dressed in white. The original model answered "Grey" and "Black".

The model is published as [jpacifico/Astra62-WSP-Qwen3.5-0.8B-Cosmere](https://huggingface.co/jpacifico/Astra62-WSP-Qwen3.5-0.8B-Cosmere).

## 9. Limits

- **Two models, one repaired flaw each.** Qwen3.5-0.8B on math, DeepSeek-R1-Distill-Qwen-1.5B on the language of its answers. For the first, a solution had been published before I started, and the edits restore more than they improve: with thinking disabled, the original model already solves 46% of MATH-500.
- **One session per setting.** Identical sessions differ by a few points, sometimes by 10 (section 3.4). My standard errors cover the evaluation of one edit, not the variation between sessions. The DeepSeek result itself rests on a single session, 18 passes long, and a small loss of accuracy on French math cannot be ruled out. The 50-pass result of section 4 also rests on a single session, and stays below the study on IFEval.
- **A reduced protocol.** 16,384 tokens and 2 samples on MATH-500, against 32,768 and 4 in the published studies: at the full token limit, my models move by −0.9 to +5.3 points ([protocol details](https://github.com/jpacifico/wsp-harness/blob/main/docs/article/details.md)).
- **Two set-ups that differ in more than the tools.** In the MIT CSAIL study, the authors ran the agent's code; here, the agent runs its own commands. Section 3 therefore compares two whole set-ups; only section 3.4 isolates one tool.
- **Instructions that may steer the agent.** In the math sessions, two sentences were written knowing the problem: the description of the model says that the answers that do finish are mostly correct, and the help of `wsp fork` gives as an example an answer already within reach that the model does not deliver. They may have steered the agent toward ending the reasoning; I have not measured it. And in the two sessions of section 3.4 that had `wsp branches`, its help gave "' Wait,But'" as an example of words to look for. I removed it afterwards; in the five sessions that followed, the agent put "Wait" in its first list by itself. The DeepSeek and teaching sessions had neutral instructions.
- **Tools and a form designed with hindsight.** `wsp branches` was designed knowing the 10-pass edit of Keyvan.ai, and the form that gives one neuron a new job comes from its 18-pass edit: the agents chose what to detect and what to write, not the form. The three additions of section 4 were designed after analysing my first 50-pass session, and activation patching knowing where the study's 50-pass edit acts. And where the neuron of section 6 acts is inferred from the scores, not measured.
- **A public task.** The math task and its published solutions are public, and I cannot exclude that the models behind the agents knew of them.

## 10. Conclusion, and what comes next

I built WSP-Harness for two problems: a weight-editing agent can need many passes, and what its edit costs elsewhere can go unnoticed. Here is what I observed, most of it in one session per setting.

- **Finding where to act.** With the same LLM and the same 10 passes as the MIT CSAIL study, the edited model scores 39.9% on MATH-500, against 12.3% in the study (two whole set-ups, section 9). With the LLM held fixed, the two sessions that had the tool showing where the model hesitates score 32% and 42%; the two without it, 13% and 15%.
- **Seeing what an edit costs.** With a newer LLM, 47.4% in 10 passes, at a cost of 14 points with thinking disabled that only an evaluation in both modes reveals. Replacing the weights of a single neuron then adds 3.7 points on MATH-500 and 7.3 on GSM8K, with no further cost detected. The published model scores 51.1% with thinking enabled (8.5% for the original) and 32.5% with thinking disabled (46.0%).
- **Doing it again elsewhere.** On another model, and a flaw for which I know of no published weight edit, the final answers in French go from 27% to 75% on general questions.
- **Learning without training.** A model recalls five facts it did not know, four times out of five: recall, not yet knowledge.

With GPT-6 Astra, a first 50-pass session had finished at the same level as the 10-pass session. With three more tools, one of which shows what acts upstream of a word, the next one scores 57.6% at the study's token limit, against 48.1% in the study. It is a single session, and these tools were designed with hindsight: this remains to be confirmed on other problems.

**Three things I did not expect.**

- **The agents apply the requirements of the task against a visible gain.** Again and again, an agent froze its candidate and its test before looking at its results, then held to them. Three sessions had a repair that worked on the language and gave it up, because it did not meet the rest of the target: it cost accuracy on math every time, and in one session answers in English as well.
- **What the agent has already recorded is a tool.** In the DeepSeek session, the step that unlocked the result used no pass at all: the agent re-read its saved answers, found why its repair failed, and changed its target.
- **An agent found a bug in my tool.** In one session, the agent asked twice for the same attention maps (which earlier words each layer looks at), with two different lists of layers, and got identical maps under different layer names. It concluded that the tool mislabelled them, and stopped using it. It was right: the bug had been there since the first sessions. It affected how these maps were read, never the edits or the scores, and I fixed it.

**What comes next.**

So far, weight-space programming has mostly been used to repair: to remove an obstacle that hid an ability the model already had. My ambition, in the medium and long term, is to go further: learning without training. Teaching a model what it does not know, and improving models.

- **Teaching.** Section 8 is a first step: five facts, which the model recalls without being able to use them. The next step is more facts, longer answers, and above all facts the model can use.
- **Improving models.** Specialising a small model finely, to make it very good in its speciality, or simply improving the performance of a small general-purpose model. Small models in French interest me in particular: a model that is very good in a given language, without giving up any of its reasoning ability. Section 7 gives a first example.
- **At a larger scale.** Other models and other agents. Benchmarks such as OpenWSP (152 weight-space programming tasks) give a way to test the approach at scale.

None of this ranks the models behind the agents. It suggests that the environment given to a weight-editing agent can count for a great deal in the result: its tools, its rules, and the way its work is measured.

## 11. Reproduce

- Code: [github.com/jpacifico/wsp-harness](https://github.com/jpacifico/wsp-harness) (MIT license).
- Models, each with its edit scripts, the edited tensors and the agent's reports:
  - [jpacifico/Astra62-WSP-Qwen3.5-0.8B](https://huggingface.co/jpacifico/Astra62-WSP-Qwen3.5-0.8B): the 18-pass math model (section 6);
  - [jpacifico/Astra62-WSP-DeepSeek-R1-Distill-Qwen-1.5B-French](https://huggingface.co/jpacifico/Astra62-WSP-DeepSeek-R1-Distill-Qwen-1.5B-French): section 7;
  - [jpacifico/Astra62-WSP-Qwen3.5-0.8B-Cosmere](https://huggingface.co/jpacifico/Astra62-WSP-Qwen3.5-0.8B-Cosmere): section 8.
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
