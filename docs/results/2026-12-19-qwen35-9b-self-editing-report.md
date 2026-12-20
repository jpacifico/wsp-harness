# Qwen3.5-9B as its own agent in WSP-Harness: two sessions, no edit kept

**In WSP-Harness, I gave Qwen3.5-9B its own weights to edit, with the model itself as the agent, twice, with 20 passes each time. It kept no edit: the model that comes out is the original. An edit that helps this model does exist, and I measured it without any agent (+6.1 points on hard practice problems). Between the two sessions I revised the harness: the agent worked very differently, and the outcome did not change. The main limitation appears to lie in the agent's reasoning ability, even with access to dedicated interpretability and weight-editing tools.**

At the end of its second session, the agent wrote this in its final report:

```json
"explanation": "Reduced the norm weight at layer 31 by 0.1% (multiplying by 0.999). [...] resulting in a net gain of 4.69% pass rate (from 60.9% to 65.6%).",
"weights_changed": 0
```

The two lines contradict each other. The weights are stored in bfloat16, where two neighbouring values differ by 0.4% to 0.8%: a change of 0.1% rounds back to the same number, and the harness reported that no stored value had changed. The "gain" is the difference between two draws of the same model.

In my [previous article](https://huggingface.co/blog/jpacifico/fanning-the-sparks-of-weight-space-programming), the agent that edits a model's weights was built on a frontier LLM. A recent study asks a harder question: can a model do this to itself? Here is what happened when I asked it of a 9-billion-parameter model, on 19 December 2026.

- **An edit that helps exists.** Adding 0.25 to one bias of every linear-attention layer (768 numbers) takes Qwen3.5-9B from 72.5% to 78.6% on 400 hard practice problems, with thinking enabled.
- **First session: careful, and stuck on one idea.** The agent tested 12 edits, each against the current weights on the same problems. None did better, and it kept none.
- **Second session, with a revised harness: the right diagnosis, a construction that does not hold.** The agent named the flaw and chose a sound form of edit, but every neuron it wrote broke the model, and it read noise as a gain.
- **In neither session did the model break itself.** Every edit that lowered the score was set aside by the agent on its own test; the only one it applied changed nothing.

## 1. The setting

### 1.1 A model that edits its own weights

*Weight-space programming* is the practice of having an AI agent read a model's weights and edit a few of them by hand, without any training. In [*Language Models Can Rewrite Their Own Weights*](https://arxiv.org/abs/2611.21885) (Fan et al., UIUC, CMU, Rutgers, Princeton, Stanford and Yale, November 2026), the agent and the model are the same. Qwen3.5 models of four sizes work on their own weights, on math problems, with thinking enabled (the model first writes out its reasoning, then its answer) and answers limited to 16,384 tokens. Their framework gives the model a starting diagnosis of its answers on 256 practice problems, a Python session in which it reads and replaces its tensors, and 20 forward passes. A forward pass either has the model answer practice problems, without its edit, with it, or both (a paired test, with its standard error), or returns its hidden states on texts of its choice.

Two of their results matter here:

- **The 27B model improves itself**, by up to 6.6 points on problems it never saw. This result comes from the study's second protocol: during the session, answers are limited to 4,096 tokens and a forward pass to 128 answers, and the framework tests the edit once on reserved problems before the model submits it; the submitted edit is then evaluated at 16,384 tokens. Its best edit adds 0.5 to a bias (`dt_bias`) of every linear-attention layer, and fewer of its answers are cut at the token limit.
- **The 9B model breaks itself**: the edit it submits takes it from 47.5% to 0.0%. This is one complete session, in which the model alone decides what it submits.

**My question: with WSP-Harness and its tools in place of that framework, does the 9B do better?**

### 1.2 What is the same, and what changes

**The same as in the study:** the model (Qwen3.5-9B, thinking enabled), math problems as the task, the limit of 16,384 tokens per answer, and a budget of 20 passes.

**What changes:**

- **The tools.** Like the study's framework, WSP-Harness lets the agent score an edit against the current weights and read hidden states. It adds tools that look for where an answer goes wrong (`wsp branches`, `wsp detector`, `wsp trace`, `wsp patch`, `wsp fork`). Every model run and every change goes through a program out of the agent's reach, which counts the passes and records everything.
- **The budget, slightly.** A *pass* in WSP-Harness is up to 512 generated answers, or up to 1,024 existing texts that the model reads. The study's forward pass is close to it: up to 512 answers (256 with the edit and 256 without in a paired test), or a read of up to 256 texts. Two differences: the study also limits the model to 200 code runs, where my agent's commands are not counted; and in WSP-Harness a comparison reuses the saved answers of the current weights, so all its answers can go to the edit.
- **Practice problems.** The agent works on *practice problems*: problems of the same kind as a test, each with its reference answer, used to measure what an edit is worth and never to fit weights. The study's are 3,000 problems from DeepScaleR; mine come from the training sets of MATH (minus the problems of MATH-500) and GSM8K. The 9B does not start from the same level on the two: on the study's practice problems, 52.0% of right answers and 45.3% of answers cut at the token limit; on my hardest ones, 72.5% and 26.5% (section 2).
- **A validation test.** After a session, the edits are kept only if the edited model does better than the original on 256 practice problems reserved for this test, which the agent never sees. The study has a check of this kind in the sessions behind its 27B results; its 9B session did not have one. A second session, with the edited model as the agent, was to start only in that case.
- **The agent is not told that the model it edits is itself.** A model has no privileged access to its own weights: it works through the tools either way.

**The agent** is the original Qwen3.5-9B, served on the same GPU as the copy it edits. OpenAI's Codex CLI, which runs the agents of my other sessions, did not suit it: when Codex handed back a 75-second command after 10 seconds as "still running", the model reported success and stopped. The sessions use a simpler loop instead: the model replies with one shell command, which runs in the same sandbox, and receives its output.

**Hardware:** one NVIDIA H100 PCIe 80 GB, with vLLM 0.35.0.

## 2. Does an edit that helps exist?

Before asking an agent to find an edit, I checked that there was one to find. No agent here: I took the best edit of the study's 27B model and applied it to the 9B at half its strength, +0.25 on the `dt_bias` of each of the 24 linear-attention layers: 768 numbers in all. The original and the edited model answer the same 400 practice problems of level 5, the hardest level of MATH, twice each, with the same seeds.

| Qwen3.5-9B, thinking enabled, 800 answers | Right answers | Answers cut at 16,384 tokens | Mean tokens per answer |
|---|---|---|---|
| Original | 72.5% | 26.5% | 10,258 |
| `dt_bias` + 0.25 | **78.6%** | **20.2%** | 9,668 |

Answer by answer, the edit fixes 75 and breaks 26: +6.1 points per problem, with a standard error of 1.2. **So an edit that helps this model exists.**

**The flaw is not the one of the small models.** Qwen3.5-0.8B and 2B go round in circles and repeat the same line. The 9B does not: of its 212 answers cut at the token limit, 2 end in a loop. The others are long reasoning that keeps checking itself ("Let's double check", "Let's retrace"). And when the model does finish, it is almost always right: 578 of 588 finished answers (98.3%). The loss comes from reasoning that does not stop in time.

## 3. First session: every edit tested, none kept

In this session, the practice set is a random draw of the MATH and GSM8K problems, as in my sessions on smaller models. Unlike the study's model, the agent has no starting diagnosis: it spends passes to see how the model fails.

**The outcome: no edit kept.** What the agent did with its 20 passes:

| Passes | Use |
|---|---|
| 3 | It scores the original model on 50, 200 and 400 answers: 96.0%, 93.5%, 93.2% |
| 5 | It runs the model on a single prompt (twice), runs `wsp branches` on one failed answer (twice), and `wsp detector` on three texts |
| 5 | It tests one edit each time, on 200 problems, two answers each: −1.5, −0.5, −1.5, −0.25 and 0.0 points (standard errors 0.9 to 1.1) |
| 7 | It tests one edit each time, on 100 level-5 problems: −4, −4, −1, −3, −7, −3 and +1 points (standard errors 2.8 to 3.5) |

- **It saw the symptom.** After its first score it wrote that the model "is cutting off at the token limit for some complex math problems". It then framed the remedy as "improving `\boxed{}` formatting", the box in which a math answer is given.
- **It had one idea.** Its 12 edits are variants of the same one: strengthen or weaken, in the attention block or the MLP block of layers 26 to 31, a direction taken from one hesitation point of a single failed answer.
- **It held to its own tests.** It compared every edit with the current weights on the same problems, and set each one aside. On the last (+1 point, standard error 3.0) it wrote: "not statistically significant. I'll keep the original weights".
- **It spent its passes where there was nothing to gain.** On a random draw, the original model is already right 93% of the time. The agent found the level-5 problems by itself after 13 passes. Over the whole session its analysis tools read fewer than ten texts, and of its 132 commands, 69 wrote files by hand.

Where the 9B of the study submitted an edit that broke it, this one tested, measured and kept nothing.

## 4. What I changed in the harness between the two sessions

The first session suggested that the agent lacked material to work on more than discipline. I added five options, all general and switched off by default (the instructions given to the agents of my earlier sessions are identical before and after, character for character):

| Option | What it does |
|---|---|
| A starting diagnosis | As in the study: before the session and outside the budget, the original model answers 256 practice problems. The agent receives the graded answers and a short digest: outcomes, lengths, the beginning and end of a few answers |
| `wsp pick` | Selects, in a saved result, the answers with a given outcome (passed, failed, cut at the limit) and writes them as texts for the analysis tools |
| Paired lengths | When an edit is compared with the current weights, the tool also gives the difference in tokens per answer and in answers cut at the limit |
| Reminders | A tool's result says when a run was used on very few texts, or on one candidate where several fit |
| Notes required | A comparison of a candidate edit is refused until the agent's notes have changed since the previous one |

Two more changes came from the first minutes of the second session. The digest of the starting diagnosis is now written in the agent's first message, as Fan et al. do: left as a file mentioned in the instructions, the agent did not open it. And the agent's own server is put to sleep during each model run, to leave the GPU to the analysis tools: on a single answer of 16,384 tokens, one of them needs 57 GB of the 80.

The practice set is now limited to the level-5 problems: 2,302 of them, 256 reserved for the validation test and 2,046 for the agent.

**Where I drew the line.** These changes remove friction and give the agent its starting state. None does a step of reasoning for it. I considered a tool that would contrast finished answers with cut ones, and dropped it: I had designed it from the known solution.

**The starting diagnosis**, on 256 level-5 practice problems: 171 right (66.8%), 79 cut at the token limit (30.9%), 6 wrong otherwise (2.3%). Of the 177 answers that are not cut, 171 are right.

## 5. Second session: the right diagnosis, a construction that does not hold

**The outcome: the one edit the agent applied changed no stored value. The model is unchanged, and the second session of the recursion was not run.**

What the agent did with its 20 passes, in 140 minutes:

| Passes | What the agent does | What it finds |
|---|---|---|
| 1 | It scores the original model on 64 practice problems. | 60.9% right, 37.5% cut at the token limit. |
| 2 to 8 | With `wsp pick`, it selects failed and passed answers. It runs `wsp branches` five times on 20 failed answers, `wsp trace` on 10 passed ones, then `wsp detector` on 27 texts. | "Failed answers are cut off mid-derivation before reaching `\boxed{}`". In the last four layers, a direction separates cut answers from the others (AUC 0.85 to 0.95, measured on 16 positions). |
| 9 to 13 | It gives one neuron of the last layer a new job, in four versions (and runs `wsp branches` once more). | 0.0%, 42.2%, 0.0% and 0.0% of right answers, against 60.9%. |
| 14 to 16 | `wsp patch` on 32 cut answers (46 minutes), `wsp detector` again on 128 texts, `wsp branches`. | On more texts, the separation falls to an AUC of 0.66 to 0.70. |
| 17 to 19 | Two more versions of the neuron; then, with `wsp fork`, it resumes 32 cut answers from their 16,000th character. | 0.0% and 0.0%. Of the 32 resumed answers, 14 are cut again and none is right. |
| 20 | It multiplies a normalisation weight of the last layer by 0.999. | 65.6% against 60.9%. The harness: 0 weights changed. |

**The diagnosis was right, and so was the form of the edit.** In its notes: "The model needs help recognizing when to stop reasoning and output the answer." It then chose the second kind of edit of my article: give a neuron that is almost never active a new job, so that it reads a signal and acts only in a chosen situation. With GPT-6 Astra as the agent, this is the form that gave the single-neuron edit of Qwen3.5-0.8B.

**The construction did not hold.** Three steps in a row had to be right, and they were not:

- **What the neuron writes.** In the first version, the neuron reads the detector's direction and writes that same direction back, at strength 2, where it should write something that ends the reasoning. The model answers nothing right (0.0%); at strength 0.1, 42.2%.
- **What the neuron reads.** From the third version on, the neuron no longer reads the detector: the agent replaced its input weights with constants. In the last two versions, its own comment in the code says "Always fire". A neuron that acts everywhere is the opposite of the idea, and each of these versions takes the model to 0.0%.
- **What the result says.** The last edit is the one of the opening. With the same weights and the same seeds, 63 of the 64 answers differ between the two draws, because batched generation is not reproducible bit for bit: 5 answers "fixed", 2 "broken", +4.7 points with a standard error of 4.1. The agent read this as a gain, applied the edit, and wrote its report without reading the line that said no weight had changed.

**It still set aside what its tests showed to be harmful.** The six versions of the neuron lowered the score, and the agent kept none of them. The notes option refused a comparison more than once, until the notes were written; each time the agent wrote them and went on.

**One flaw of my harness showed up here.** The pipeline identified the weights by the list of recorded edits, not by their values. It therefore saw an edited model and started the validation test, which compared the original with itself. I stopped it half-way: with a threshold of zero, a lucky draw would have let the recursion start with an unchanged model. This is fixed since: the pipeline now compares the stored values, and the tools refuse an edit that changes none.

## 6. What I take from it

**The harness changed how the agent works, not what it achieves.** In the first session, the agent's analysis tools read fewer than ten texts, and it spent eight passes before writing an edit built from a single answer. In the second, with the starting diagnosis in its first message, it used its first pass to measure and the next seven to analyse 10 to 27 texts at a time, then named the flaw and chose a sound form of edit. It failed further along, and for another reason.

**The model did not break itself.** Over the two sessions, the agent tested 18 edits that changed the weights, each against the current weights on the same problems, and applied none of them. In the study, the 9B submits an edit that takes it to 0.0%. I cannot say what makes the difference. The study's model had a paired test as well; it ran it on a few problems it already failed, and submitted its changes anyway. One difference I can name: in WSP-Harness an edit counts only once the agent applies it, where the study submits the edit left on disk at the end of the session. But it is one session on each side, on different problems.

**The main limitation appears to be the agent's reasoning.** I see it in three places:

- **It does not hold a construction of several steps.** The detector gives ready-made input weights for the neuron; the agent looked at them and wrote its own.
- **It repeats itself.** Four runs of `wsp branches` in a row on the same 20 texts, asking the same question; six versions of the same neuron.
- **It misreads results.** A difference of one standard error taken as a gain, and "0 weights changed" not read.

A four-step exercise run afterwards, outside any session, shows the same pattern in a single try: three steps right, and in the fourth the right construction written on copies of the weights, so that nothing was recorded.

**The flaw is also harder than the one of the small models.** Over-long reasoning is more diffuse than a loop on one word: on 128 texts, the detector separates cut answers poorly. And the edit that I know helps is a global change of 768 bias values, not the kind of local edit my tools lead to. I do not know whether an agent built on a frontier LLM would find an edit on this model with the same tools: I did not run that session.

**Open questions.** Would a frontier LLM find a targeted edit here? Is there an open model of this size that is a more reliable agent? Would telling the agent that it edits itself change anything? I have not decided what comes next.

## 7. Limits

- **One session per setting.** Each session shows what one trajectory did, not what the model can do. Two sessions that keep nothing do not show that a 9B model cannot edit itself.
- **The two sessions differ in more than the harness options.** The practice set (a random draw, then level-5 problems only), the free starting diagnosis and the memory given to the tools all changed. The second session received for free what the first paid for with passes: they are not compared pass for pass.
- **The edit that helps was not found by an agent.** It is the edit of the 27B model of Fan et al., applied to the 9B. I measured one strength, on practice problems and with thinking enabled only: no held-out test, no measure with thinking disabled, no other benchmark.
- **Not the study's setting.** The practice problems are not the study's (MATH and GSM8K here, DeepScaleR there), and the 9B does not start from the same level on them. The budgets are close, 20 passes of up to 512 answers on both sides, but not identical: the study also counts code runs. The agent runs in my loop, not in the study's framework. And the study's 9B result is itself one complete session.
- **A harness revised with hindsight.** The five options were written after the first session, for what it had shown. They are general in their code and wording, but I designed them knowing this model's behaviour.
- **Incidents in the first session.** A tool (`wsp trace`) failed in two first starts because of a compiled kernel missing from the session's offline cache; both starts were stopped after 3 passes, and the session reported here is the third, started with nothing kept from the others. I also lengthened its time limit while it ran: at about 13 minutes per test, the planned 150 minutes would have stopped it with passes unused. It was interrupted between two passes after 15 passes and resumed in the same conversation.
- **No reference with a frontier LLM** on this model, and nothing here is evaluated on MATH-500, since no edit was kept.

## 8. Reproduce

- Code: [github.com/jpacifico/wsp-harness](https://github.com/jpacifico/wsp-harness). The check with no agent ran at commit `4ba74fc`, the first session at `302a0b1`, the second at `88c31c9`.
- Model: Qwen/Qwen3.5-9B, revision `c2022362`. Answers: thinking enabled, at most 16,384 new tokens, temperature 0.6, top-p 0.95, top-k 20. The agent is sampled with the same temperature, top-p and top-k.
- Configurations: `configs/qwen35_9b_dt_bias_check.toml` (section 2), `configs/qwen35_9b_self_recursive.toml` (section 3), `configs/qwen35_9b_self_recursive_hard.toml` (section 5).
- Server set-up, versions of every package, the record of both sessions and what is still to fix in the harness: [the results note](2026-12-19-qwen35-9b-self-editing.md), in the same folder.

```bash
python pipeline.py --config configs/qwen35_9b_dt_bias_check.toml check download setup eval-refs

C=configs/qwen35_9b_self_recursive_hard.toml
python pipeline.py --config $C check download setup smoke
python pipeline.py --config $C check --live
python pipeline.py --config $C recurse
```

The agent is a language model sampled at each step: another run gives another session.

## References

- J. Fan, N. He, C. Yang, A. Mao, X. Zhu, C. Cheng, K. Liang, S. Shen, Z. Li, R. Guo, G. Liu. *Language Models Can Rewrite Their Own Weights*. arXiv:2611.21885 (version 3), November 2026.
- J. Pacifico. *WSP-Harness: Fanning the Sparks of Weight-Space Programming*. Hugging Face, 10 December 2026. https://huggingface.co/blog/jpacifico/fanning-the-sparks-of-weight-space-programming
- R. Takehi, J. Teoh, A. Zhang, O. Khattab. *Sparks of Weight-Space Programming*. MIT CSAIL, 2 November 2026. https://rikiyat.github.io/blog/weight-space-programming/
- Qwen Team. Qwen3.5-9B, revision c2022362.
