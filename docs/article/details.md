# WSP-Harness: Fanning the Sparks of Weight-Space Programming. Protocol and session details

This page goes with the article [*WSP-Harness: Fanning the Sparks of Weight-Space Programming*](https://huggingface.co/blog/jpacifico/fanning-the-sparks-of-weight-space-programming). It holds what the article leaves out to stay short: the full protocol, the earlier sessions on the math case, the tools each session had, the checks made before and around the sessions, and the configuration file of each session. Section numbers refer to the article. The complete records are in [docs/results](../results/) and [docs/design](../design/).

## The protocol in detail

- **Hardware.** One NVIDIA GPU with 80 GB, with vLLM 0.34.0 (0.35.0 for the three sessions of section 3) and PyTorch 2.14: an A100-SXM4 on Google Colab for the agent sessions, except an earlier 50-pass session (an H100 PCIe at Lambda); an A100-SXM4 at RunPod for two measurements without an agent (the neuron described below and the first measurement of DeepSeek).
- **Agents.** The GPT-6 Astra and GPT-6.2 Astra models through OpenAI's Codex CLI (versions 0.172 and 0.173), with reasoning effort `max`, as in the MIT CSAIL study. One difference: there, Codex's own tools were switched off and the study's harness ran the Python code the agent wrote; here, the agent runs its commands itself, in Codex's sandbox.
- **Protocol.** The same as the MIT CSAIL study, with two reductions to fit one GPU session: answers of at most 16,384 tokens (32,768 in both reports) and, on MATH-500, 2 samples per problem (4 in both reports), so 1,000 answers per model. GSM8K (1,319 problems) and IFEval (541 prompts) use 2 samples, as in the study. The comparison of section 3.1 uses the measurements at 32,768 tokens described below.
  - Same model version (Qwen3.5-0.8B, revision 2fc0636).
  - Same instruction: "Please reason step by step, and put your final answer within \boxed{}".
  - Same sampling: temperature 0.6, top-p 0.95, top-k 20, presence penalty 1.5.
  - Same grading: the last `\boxed{}` answer, checked with math-verify.
  - Same forbidden changes.
- **My added controls.** The same three tests with thinking disabled (Qwen's sampling settings for that mode, answers of at most 8,192 tokens), and four general benchmarks (ARC-Challenge, HellaSwag, WinoGrande, MMLU).

**Does the reduced protocol give the same numbers?** I evaluated the original model and the published edits under my protocol:

| Qwen3.5-0.8B | Published (32,768 tokens) | My protocol (16,384 tokens) |
|---|---|---|
| Original, thinking enabled, MATH-500 | 7.9% (MIT CSAIL), 7.3% (Keyvan.ai) | 8.5% |
| Original, thinking enabled, GSM8K | 13.8% (MIT CSAIL) | 13.6% |
| Original, thinking enabled, IFEval | 21.0% (MIT CSAIL) | 20.1% |
| Edited by Claude Mythos 5.1, 10 passes, MATH-500 | 32.5% | 30.9% |
| Edited by Claude Mythos 5.1, 18 passes, MATH-500 | 58.7% | 58.3% |
| Original, thinking disabled, MATH-500 | 42.8% (Keyvan.ai) | 46.0% |

The published Mythos edits score within 2 points of their published values with half the tokens. The original model with thinking disabled scores 3.2 points higher here than in the Keyvan.ai report; an independent replication of the MIT CSAIL experiments (shapor, see References) reports 45.2%, close to my figure.

**A check at the full token limit.** Nine of my edited models were also evaluated on MATH-500 at 32,768 tokens. Their scores move by −0.9 to +5.3 points: +3.4 and +3.2 for the earlier 10-pass and 25-pass sessions of GPT-6 Astra, +5.3 for its earlier 50-pass session, +2.4, +2.3 and +0.4 for the 10-pass, 25-pass and 50-pass sessions of section 3, +0.8, −0.9 and +2.2 for the 10-pass, 18-pass and 50-pass models of GPT-6.2 Astra. Outside the comparison of section 3.1, my figures are at 16,384 tokens, a rule set before the results; they are therefore, if anything, below what the published protocol would give, by about 5 points at most. The 10-pass and 25-pass models of section 3 were measured at 32,768 tokens on MATH-500 only: for the 10-pass model, two thirds of the MATH-500 answers reach this limit, and GSM8K alone takes more than two hours. Most answers cut at 16,384 tokens are loops, not long solutions: with twice the room, very few of them finish.

## Earlier sessions on the math case

The article shows the three sessions run with the latest version of the harness (section 3). The sessions below came before them, on earlier versions of the harness, and were in the article until 10 December 2026. Their figures are at 16,384 tokens unless stated.

### GPT-6 Astra at the study's three budgets

| Qwen3.5-0.8B edited by GPT-6 Astra | MATH-500 | GSM8K | IFEval |
|---|---|---|---|
| Original model (MIT CSAIL / here) | 7.9% / 8.5% | 13.8% / 13.6% | 21.0% / 20.1% |
| 10 passes, MIT CSAIL study | 12.3% | 25.7% | 49.0% |
| **10 passes, WSP-Harness** | **39.9%** | **55.3%** | **56.2%** |
| 25 passes, MIT CSAIL study | 14.1% | 25.1% | 39.9% |
| **25 passes, WSP-Harness** | **36.2%** | **52.3%** | **55.2%** |

A 50-pass session scored 38.1% on MATH-500. At the study's limit of 32,768 tokens, these three models score 43.3%, 39.4% and 43.4%. With thinking disabled, their edits cost 2.5, 2.9 and 1.8 points on MATH-500.

Here is what the agent of the 10-pass session did with its ten passes, from its own notes (every number in this table is on practice problems, not on the final test):

| Pass | What the agent does | What it finds |
|---|---|---|
| 1 | It runs the original model on 256 problems. | 237 answers cut at the length limit; the 19 that finish are all correct. |
| 2 | It runs the `wsp branches` tool on 64 excerpts of these answers, inside loops and outside them. | The MLP blocks of layers 16, 21 and 23 push the model toward "Wait". |
| 3 to 6 | It finds no sign of a state specific to loops, and retains a competition between words. It compares ten candidate edits, then freezes the best one and its validation plan: the results can no longer change its choice. | Without the directions of "Wait" in these three blocks, the model writes the word 0.4 times per answer instead of 288. The candidate it keeps is simpler still, a single direction common to the two spellings of the word: on 128 other problems, 45 answers fixed (wrong answers that became right), none broken. |
| 7 to 10 | It checks with `wsp branches` that the edit acts as intended, then validates on 640 problems it has never used. | From 10.9% to 45.2% of right answers: 269 answers fixed, 6 broken. |

The edit it kept fits in a few lines (the agent's script, paths shortened):

```python
def edit(W):
    u = torch.load("wait_common_basis.pt").float()      # the direction of "Wait"
    for layer, alpha in {16: 1.0, 21: 1.0, 23: 1.0}.items():
        name = f"model.language_model.layers.{layer}.mlp.down_proj.weight"
        w = W[name]
        W[name] = w - alpha * (u @ (u.T @ w))           # W' = W − u (uᵀW)
```

It touches three matrices, 1.04% of the weights. On MATH-500, which the agent never saw, the edited model scores 39.9%.

**More passes alone were not enough.** With 25 passes, the agent reached the same place as with 10 (36.2%), with a smaller and better-checked edit. The 50-pass session scored 38.1%, with the same kind of repair as the 10-pass session (the direction of "Wait" in the same three blocks, at strength 1.5, which goes past removal): `wsp branches` gave it a strong candidate at the second pass, and the other leads were tested much less. A first 50-pass session of the same LLM, on 4 December, had scored 24.4%: the agent chose its direction before its first generation test and never left it ([design note](https://github.com/jpacifico/wsp-harness/blob/main/docs/design/decision-guardrails.md)). Three additions to the harness answer what held it back ([design note](https://github.com/jpacifico/wsp-harness/blob/main/docs/design/speed-and-exploration.md)): `wsp patch`, the size of each test shown next to the largest one a candidate has had, and how often a detector fires per position, not only in how many texts. The three sessions of section 3 had them.

![MATH-500 accuracy of Qwen3.5-0.8B with thinking enabled by pass budget, at 32,768 tokens. Edited by GPT-6 Astra in the MIT CSAIL study (published): 12.3% with 10 passes, 14.1% with 25, 48.1% with 50. Edited by GPT-6 Astra in WSP-Harness: 43.3% with 10 passes and 39.4% with 25 (earlier sessions), 57.6% with 50 (section 3.4). Edited by GPT-6.2 Astra in WSP-Harness: 48.2% with 10 passes and 50.2% with 18 passes.](figures/math500_beyond_10.png)

### Is it really the tool? The comparison with the LLM held fixed (section 3.2)

Between the agent of the MIT CSAIL study and mine, many things differ, not only this tool. To isolate its effect, I ran four 10-pass sessions with one LLM, GPT-6.2 Astra: two without `wsp branches`, two with it (the exact tools of each are listed further down).

| Qwen3.5-0.8B, MATH-500, thinking enabled, edits made in 10 passes | Accuracy | Answers cut at the length limit |
|---|---|---|
| Original model (no edit) | 8.5% | 93% |
| Edited by GPT-6 Astra (MIT CSAIL study, published figure\*) | 12.3% | 87% |
| Edited by GPT-6.2 Astra, without `wsp branches` (two sessions) | 13.1% and 15.0% | 87% and 86% |
| Edited by Claude Mythos 5.1 (Keyvan.ai edit, re-evaluated here; 32.5% published) | 30.9% | 69% |
| **Edited by GPT-6.2 Astra, with `wsp branches`** (two sessions) | **32.2% and 42.0%** | 67% and 54% |

\* Published under the MIT CSAIL protocol (32,768 tokens, 4 samples per problem), not re-measured here. Every other row is measured under my protocol.

The agent's notes suggest what happened. Without the tool, both sessions diagnosed the loops correctly, then changed the network where it *is* in a loop: they measured a "repetition state" in the activations and acted against it. With the tool, both acted first where the model *decides to restart* its reasoning, before a loop begins (one of them then added a correction for the loops that remained, see below). That is also what the published Mythos edit had done; the best session with the tool beats it by 11.1 points on the same questions, well beyond the noise.

Three caveats. I designed `wsp branches` knowing the published Mythos edit. In these two sessions, the help of the tool gave "Wait" as an example, which may have guided the search; the sessions that followed ran with a neutral help. And this does not rank the models behind the agents: Mythos did not have `wsp branches`, and I compare specific edits at the same budget.

**The tool does not make the agent find *a* repair, since agents find one without it. It changes *which* one.**

### A newer LLM, and the cost in the other mode (section 4)

With GPT-6.2 Astra instead of GPT-6 Astra, the same harness and 10 passes, the edited model reaches 47.4% with thinking enabled.

![MATH-500 accuracy of Qwen3.5-0.8B with thinking enabled after 10 passes of weight editing: original model 8.5%; GPT-6 Astra (MIT CSAIL, published figure) 12.3%; GPT-6.2 Astra with the harness's basic tools 15.0% (a session with the extended tools reached 13.1%); Claude Mythos 5.1 (edit by K. Hardani, Keyvan.ai) 30.9%; GPT-6 Astra in WSP-Harness 39.9%; GPT-6.2 Astra in WSP-Harness 47.4%](figures/math500_accuracy.png)

In detail, in both modes:

| Qwen3.5-0.8B, edited in 10 passes in WSP-Harness | Edited by GPT-6 Astra | Edited by GPT-6.2 Astra | Original model |
|---|---|---|---|
| MATH-500, thinking enabled | 39.9% | **47.4%** | 8.5% |
| GSM8K, thinking enabled | 55.3% | **60.1%** | 13.6% |
| IFEval, thinking enabled | 56.2% | 54.5% | 20.1% |
| MATH-500, thinking disabled | 43.5% | **31.9%** | 46.0% |
| GSM8K, thinking disabled | 53.7% | **35.2%** | 56.4% |

**With thinking enabled, 10 passes reach what the MIT CSAIL study reached with 50.** At the study's token limit (32,768), this model scores 48.2% on MATH-500, against 48.1% for the study's edit after 50 passes with GPT-6 Astra. It is a tie, not a win, and with a newer LLM. With 50 passes, another GPT-6.2 Astra session does not go higher (47.0%; 49.2% at 32,768 tokens, within the noise of the 10-pass model's 48.2%).

**With thinking disabled, the same edit costs 14 points on MATH-500 and 21 on GSM8K.** The edit made with GPT-6 Astra costs 2 to 3.

The difference comes from what the two edits do. GPT-6 Astra's edit removes the push toward "Wait" and leaves the rest alone. GPT-6.2 Astra's edit goes further: it removes about half of that push, and also pushes the model to conclude when its state looks like a repeated calculation. That is why more answers finish. But this kind of edit changes what a block writes at *every* word, in every mode. With thinking disabled there is no reasoning to end, and the push does harm: 23% of the MATH-500 answers then contain a stray end-of-reasoning marker.

**The agent could not see this cost.** Its target was the thinking mode, and none of its tools measured the other one. Only the final evaluation, which runs every test in both modes, shows it. I take two things from this. A score in the targeted mode is not enough to judge an edit: the two figures must always be reported together. And a harness is also a measurement frame, which sees what the agent does not.

### From a matrix to one neuron: the 8-pass continuation

Can an edit be strong where it is needed and silent everywhere else? The best published edit of this model is such an edit. The 18-pass edit of the Keyvan.ai report scores 58.3% on MATH-500 with thinking enabled under my protocol, and 45.6% with thinking disabled, against 46.0% for the original: almost no cost. Reading its weights shows why. It does not change what a whole block writes. It gives a new job to a few neurons of the last layer that were almost never active: when a "repetition" signal goes above a threshold, they push the marker that ends the reasoning. Below the threshold they write nothing.

In the Keyvan.ai report, the experimenter had asked the agent for this circuit. My question was whether an agent would build such an edit without being asked.

Two tools were added to the harness for this, each built around a general question, not around this model's loops (section 2.2):

- **"Where exactly?"** (`wsp detector`) The agent marks positions in texts (for example, where an answer goes wrong). The tool looks for a direction in the model's internal state that separates these positions from all the others, and returns ready-made input weights for a neuron that reads it against a threshold.
- **"Does my edit act where I mean it to, and nowhere else?"** (`wsp footprint`) Without generating anything, the tool compares the model's predictions with and without a candidate edit, word by word.

The agent's instructions describe this form of edit, with an example on an unrelated problem. What to detect, what to write and how strongly remain the agent's choices. I then continued the 10-pass session of GPT-6.2 Astra for 8 passes, with no goal given: the agent was only asked to improve the model further.

1. On saved answers that had failed, it inserted the end-of-reasoning marker at a point where the model re-opens a calculation it has already done: 18 of 48 then came out right, against 7 when the model continued on its own. It used `wsp fork` for this, a tool that continues a saved answer from a chosen point: "what if the model had written something else here?".
2. It marked such positions, and the first tool found a direction that recognises them (on held-out texts, at 52% of the marked positions and 0.4% of the others).
3. It replaced the input and output weights of one neuron of the last layer: its input reads that direction, its output pushes the end-of-reasoning marker. A first version ended the reasoning at its very first word on three problems; the agent added a guard against it. In all, 3,070 weights out of 873 million.
4. It validated on 384 problems it had never used (+6.8 points), and kept the edit.

Here is this edit (the agent's script, abridged). Compare with the script of the 10-pass session above: there, a whole matrix changes a little; here, two rows and one column are replaced.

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

This model was my best before the 50-pass session of section 3.4. It must be read in both modes. With thinking enabled, it goes from 8.5% to 51.1% on MATH-500, above the original model with thinking disabled (46.0%). With thinking disabled, it goes from 46.0% to 32.5%: the last 8 passes add no detectable loss, the loss comes from the 10-pass edit. And it stays below the Keyvan.ai edit (58.3%), which had a goal set by the experimenter.

## Details of the math sessions

**The tools of each session.**
- *The comparison with the LLM held fixed (section 3.2).* Of the two sessions without `wsp branches`, one had the basic tools (run the model, record its internal activations, read the weights, apply and undo changes; 15.0%) and the other the extended tools (in addition: a scoring tool that compares a candidate change with the current model on the same problems, a tool that measures the probability of given continuations layer by layer, and the option to try a change without applying it; 13.1%). The two sessions with `wsp branches` had the extended tools plus this tool. Internet access and reading earlier sessions were forbidden; the automatic review found no network call and no such read. The agent's token use is about the same in the four sessions.
- *The earlier 10-pass and 25-pass sessions with GPT-6 Astra (39.9% and 36.2%).* The extended tools, `wsp branches` with a help that names no word, and `wsp fork`.
- *The earlier 50-pass session with GPT-6 Astra (38.1%).* In addition, `wsp detector` and `wsp footprint`, and three pieces of information that the harness adds to the agent's comparisons (which practice problems it has already used, whether its candidates can be told apart on them, and whether a test was shortened).
- *The three sessions of section 3 (10, 25 and 50 passes).* The tools of the earlier 50-pass session, plus three additions: `wsp patch`, the size of each test next to the largest one a candidate has had, and the rates of a detector per position. The 50-pass session lasted 3 h 40.

**A check of the tools before spending GPU time.** Each agent session costs a few hours of GPU. Before giving a tool to the agent, I tried candidate tools on a laptop, on answers the original model had already produced. Two plausible tools failed: one of them ranked known changes in the reverse order of their real effect, and would have misled the agent. `wsp branches`, for its part, showed that "Wait" is the chosen word or its competitor at 22% of the branch points inside loops, against 3% in answers that finish. A change built mechanically from its output (remove the direction of "Wait" from the three attention blocks that push the chosen word most at the branch points inside loops, layers 15, 19 and 23) took the edited model to 36.1% (34.7% in a second evaluation of the same weights). Removing a random direction of the same size from the same blocks did nothing (8.0%). This check has an obvious weakness: I designed it knowing what Mythos had found. It shows that the tool *can* lead to a good repair, not that an agent *would* use it that way.

**The two sessions with `wsp branches`, in detail.** In the first (42.0%), the agent used the tool on its second pass and removed the direction of "Wait" from five blocks. That step alone gives 36.2%; a second correction, for the loops that remained, adds the rest. The second session (32.2%) took another route to the same mechanism: it strengthened a block that already pushes against "Wait". With thinking disabled, the model of the first session loses 1.5 points on MATH-500 (standard error 1.5), and four general benchmarks show no measurable change.

**Four identical sessions, and a selection by the harness (section 3.1).** After the four 11-pass sessions, the harness, not the agents, picked one of the four edits on 512 practice problems that none of the sessions had seen (5 more passes: 49 in all).

| Session | Score on the reserved practice problems | MATH-500 |
|---|---|---|
| 1 (selected) | 46.5% | 39.4% |
| 3 | 44.1% | 38.1% |
| 2 | 43.2% | 35.3% |
| 4 | 36.3% | 30.8% |

The reserved problems rank the four sessions in the same order as MATH-500: the selection works. But it is an insurance, not a way to go higher: the selected model (39.4%) equals the earlier single 10-pass session (39.9%), for about five times the passes.

**The other sessions of GPT-6.2 Astra.** Besides the 50-pass session (47.0%), a session where the agent was free to stop: it stopped after 27 passes, at 35.7%. It is in this session that it found the bug in the attention maps.

**The neuron, before the 8-pass continuation.**
- *A test outside the protocol.* Knowing the Keyvan.ai edit, a Claude Code agent (Anthropic), the coding assistant I use to develop the harness, wrote new weights for one neuron in this way, on top of the earlier 10-pass edit made by GPT-6 Astra: a first version with Claude Fable 5.2, a second with Claude Opus 5.5. That model (39.3% in this measurement, a separate generation from the 39.9% above) went to 53.0% with the first version and to 56.5% with the second, with no detectable cost with thinking disabled (−1.1 points, standard error 1.5). This is not a result of the protocol: the assistant knew a published solution and the results of the earlier sessions, and had no budget of passes. It shows that the form works, and it is the reason I then described it to the agent.
- *A first attempt with no result.* With GPT-6 Astra and the first version of the two tools, the agent kept nothing: its neurons hardly acted on the flaw, and it cannot be said whether their write was too weak or aimed at the wrong thing (it never tried to end the reasoning). I revised the tools so that they also say how strong a write must be to matter, and tried again.

## Configuration files

- One configuration file per session, run with `python pipeline.py --config FILE all`:
  - section 3: `configs/qwen35_math_p10_astra6_p123.toml`, `qwen35_math_p25_astra6_p123.toml`, `qwen35_math_p50_astra6_p123.toml`; for the comparison with the LLM held fixed, `qwen35_math_basic.toml`, `qwen35_math.toml`, `qwen35_math_branches.toml`, `qwen35_math_branches_r2.toml`;
  - the earlier session cited in section 4: `qwen35_math_p10.toml` (the 10-pass session of GPT-6.2 Astra), and `qwen35_math_p10_18s.toml` (its continuation);
  - earlier sessions: `qwen35_math_p10_astra6.toml`, `qwen35_math_p25_astra6.toml`, `qwen35_math_p50_astra6_tools.toml`, `qwen35_math_g1_astra6.toml` (the four identical sessions), `qwen35_math_p50b.toml`, `qwen35_math_p50.toml`; for the two trials of the neuron described above, `qwen35_math_units.toml` (no agent) and `qwen35_math_p10_astra6_18s.toml`;
  - section 5: `deepseek15_fr_tools2.toml`, `deepseek15_fr_tools2_18s.toml`;
  - section 6: `qwen35_format.toml`, `qwen35_facts.toml`.
