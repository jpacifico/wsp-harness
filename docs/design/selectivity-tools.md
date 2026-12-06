# Design note: selectivity tools

Status: `wsp detector`, `wsp footprint` and the unit format were built on 2026-12-05 and tested on a laptop through a local worker; they are off unless a configuration lists them in `[harness] extra_tools`, and no agent session has used them yet. Phase 1 of section 7 is configured ([configs/qwen35_math_units.toml](../../configs/qwen35_math_units.toml)) and has not run. The offline checks of section 2 ran on a laptop (Apple M4, 16 GB, PyTorch on the Metal backend); no GPU session.

## 1. The goal

Edits should be **selective**: act where the fault is, and hardly anywhere else. Selectivity has two sides:
- **finer:** nothing else breaks. Several edits broke things the agent never saw: p10 (GPT-6.2 Astra) cost 14 points on MATH-500 and 21 on GSM8K with thinking disabled; experiment B cost 16 points on IFEval and made some answers run on without stopping; in the DeepSeek experiment the strongest candidate cost 7.9 points of accuracy;
- **more efficient:** strong where it acts. The best edit of this model, Keyvan.ai's 18-pass circuit (58.3% on MATH-500 under our protocol, against at most about 49% for every agent session), is also among the finest (45.6% with thinking disabled, against 46.0% for the original).

That edit was obtained with a goal set by the experimenter. The question is whether general tools let an agent reach this kind of edit without such a goal.

## 2. What the checks show

### 2.1 How the best edit is built

Keyvan.ai's 18-pass edit adds a circuit to the MLP of layer 23 (read from the published weights, `tools/analysis/` and the session record):
- four units that contributed almost nothing to the layer's output had their weights replaced;
- two units are active. Each reads one direction of the residual stream (a repetition signal) against an offset direction, so that it only turns on above a threshold, and writes along a single direction: that of the token that closes the reasoning block (cosine 0.99). The two units differ by their threshold and their strength (a weak push early, a push four times stronger when the signal is clear);
- two units write nothing: they are probes.

Below its threshold, the circuit writes nothing. This is what makes it both strong and fine.

### 2.2 How our agents' edits are built

Of about 290 edit files written in the math sessions, all but 3 rewrite what an existing block writes, with a linear formula such as W ← W + α u (vᵀW), with no threshold: the change acts everywhere, in proportion. The default instructions give this formula as their example.

With the neutral instructions (experiment B and DeepSeek), GPT-6.2 Astra wrote conditional units of its own accord. So the form is not what is missing. What fell short was the quality of the condition, and the measurement of what the edit does elsewhere:
- **DeepSeek.** Its conditional unit alone was fine but weak. The strength came from an unconditional amplification of one attention head, and so did the cost. The cost was measured at the last pass, too late to fix.
- **Experiment B.** Its guard against explicit formats held (no confidence line in any of the 200 answers where the user asked for a format). But its circuit hooked onto the end-of-answer signal: when the five-token sequence went wrong, the model no longer stopped. With thinking enabled, the share of closed reasoning blocks fell from 69% to 33%, a mode the agent never measured.

### 2.3 A footprint measured without generation

[tools/analysis/footprint_check.py](../../tools/analysis/footprint_check.py). Saved answers of the original model are replayed token by token (teacher forcing) through the original weights and through an edit. At every position, the two next-token distributions are compared (KL divergence, in nats). The footprint is the mean over positions. Eleven edits: nine of our math sessions and Keyvan.ai's two.

| Edit | Footprint, MATH-500 answers with thinking disabled (60) | Footprint, general answers (48) | Measured cost with thinking disabled (MATH-500, points) |
|---|---|---|---|
| p10 | 0.0112 | 0.0212 | −14.1 |
| Session 3 (`wsp fork`) | 0.0120 | 0.0210 | −4.9 |
| p50 | 0.0120 | 0.0175 | −4.4 |
| p10_astra6 | 0.0035 | 0.0051 | −2.5 |
| p25_astra6 | 0.0028 | 0.0048 | −2.9 |
| p50b | 0.0040 | 0.0046 | −2.8 |
| Session 1 | 0.0028 | 0.0036 | −1.5 |
| Keyvan.ai, 18 passes | 0.0014 | 0.0035 | −0.4 |
| Keyvan.ai, 10 passes | 0.0014 | 0.0023 | −0.8 |
| p50_astra6 | 0.0023 | 0.0018 | −2.3 |
| Session 2 | 0.0005 | 0.0005 | −2.0 |

The general answers are those of the original model in the held-out set of experiment B: open questions, writing, summaries, questions on a text, extraction, code; 8 of each.

- **The three costly edits are flagged, with no false alarm.** They stand out by a factor of about 3, in each of the six kinds of general text and in both halves of each set.
- **The footprint is not the size of the edit.** p50 is a small change with a high footprint; p50b is a large change with a low one.
- **The off-target texts can be ordinary.** General texts separate the edits better than math texts, although the edits were made for math.
- **Limit:** the footprint flags spill-over, not its cost. p10 costs three times more than session 3 and p50, at the same footprint.

### 2.4 The mean hides the events that matter

[tools/analysis/circuit_where.py](../../tools/analysis/circuit_where.py): the circuit of Keyvan.ai's 18-pass edit alone, on 120 general answers of the original model, with thinking disabled.

- Its mean footprint is small (0.0003 to 0.0058 per position, depending on the kind of text).
- At a few positions it forces the end-of-reasoning token, from a probability of 0.000 to 1.000, in answers that have no reasoning block:
  - after a closing code fence and a heading;
  - inside a repeated block of JavaScript;
  - in the middle of a bulleted answer about bears.
- These events affect 2 of 20 answers with code and 2 of 20 open-question answers.
- What such an event does in generation is known on math only. In the saved MATH-500 answers with thinking disabled, the 18-pass model writes a stray end-of-reasoning token in 308 of 1,000 answers (the original: 0; the 10-pass edit: 4), then starts its answer again. Accuracy on those 308 items is unchanged (55 correct, against 57 for the original): the circuit fires where the answer was already failing. So the event is a visible change of the output, not a measured loss of accuracy. On code and general text, its effect in generation is not measured.
- A limit of the footprint follows: replayed on the first 768 tokens of the original's answers, it ranks this edit among the quietest, while in generation 31% of its answers carry the stray token. The footprint sees what an edit does on the original's own text, not where the edited model goes by itself.
- The off-target effect also has a second source: the four units' former weights were set to zero, and that alone shifts some ordinary predictions.

None of the published measurements showed this, because MATH-500 with thinking disabled contains no code.

### 2.5 A threshold unit built from neutral measurements (Qwen3.5-0.8B, laptop)

[tools/analysis/conditional_unit_trace.py](../../tools/analysis/conditional_unit_trace.py), [conditional_unit_eval.py](../../tools/analysis/conditional_unit_eval.py), [conditional_unit_generate.py](../../tools/analysis/conditional_unit_generate.py). Material: the p10_astra6 model (GPT-6 Astra's kept edit) and its own answers to practice problems, split in two halves. Neither Keyvan.ai's weights nor MATH-500 were used to build anything.

- **Two sets of positions:** line ends of lines seen at least three times inside loops, against every other position of correct answers and of loops before they start.
- **A detector:** the difference of the two means, whitened by the covariance of the activations at the input of the layer-23 MLP. A plain difference of means, as agents compute it, separates the sets almost as well on average (held-out AUC 0.976 against 0.999), but much worse in the tail: at a false-alarm rate that leaves correct answers alone, it catches 30% of loops against 95%. A detector runs at every position of every answer, so its rare false alarms are what matters, and AUC hides them.
- **One unit rewritten:** the quietest unit of that MLP reads the detector above a threshold (the 99.9th percentile of the other positions) and a line-end direction, and writes the direction of the end-of-reasoning token.

Simulated with the sampler on the held-out half (20 loops, 30 correct answers):

| Form of the edit | Loops closed within 5 / 20 repeated lines | Correct answers closed in their first 70% |
|---|---|---|
| None | 0% / 0% | 4% |
| Linear form written by our agents, strength 0.3 | 36% / 56% | 72% |
| Linear form, strength 1 | 99% / 100% | 100% |
| Threshold unit, plain difference of means | 20% / 30% | 4% |
| Threshold unit, whitened detector | 90% / 95% | 4% |

In generation (30 held-out loops, mostly GSM8K problems, continued for up to 3,072 tokens): continuing as is, 0 correct (measured at 1,024 tokens); the end of the reasoning imposed at the fork, 9 correct; the unit, with nothing imposed, 10 correct (7 in common). The unit closes the reasoning by itself in all 30 cases. It also fires again in 17 final answers and restarts them; those rarely end correct (2 of 7 with two closes, 0 of 10 with three or more). On competition problems the sample was too small (7 cases): 1 and 0 correct.

### 2.6 The same method on another model and defect (DeepSeek-R1-Distill-Qwen-1.5B, laptop)

[tools/analysis/deepseek_unit_trace.py](../../tools/analysis/deepseek_unit_trace.py), [deepseek_unit_eval.py](../../tools/analysis/deepseek_unit_eval.py), [deepseek_unit_generate.py](../../tools/analysis/deepseek_unit_generate.py). Material: the original model's answers to the Stage 1 probe (held out from any agent), split by item number.

- **Detector:** the start of the final answer to a French prompt, against every other position: held-out AUC 0.9998. Alone, it also fires at the start of answers to English prompts; a second condition, the prompt's language read at the same position (AUC 0.974), removes that.
- **Unit:** in the last MLP, writes the direction of the token French final answers most often open with ("Pour").

Final answers generated again from the original's own reasoning, with and without the unit:

| Prompts (held-out half) | Without the unit | With the unit |
|---|---|---|
| French general questions answered not in French (19): answer in French | 1 / 19 | 8 / 19 |
| French math answered not in French (30): answer in French | 7 / 30 | 7 / 30 |
| French math, already French (15): French / correct | 14 / 15 · 5 / 15 | 14 / 15 · 5 / 15 |
| English prompts (35): English / math correct | 35 / 35 · 16 / 20 | 35 / 35 · 16 / 20 |

- **Nothing broke:** 0 language and 0 accuracy losses on French prompts, English prompts unchanged.
- **The effect is weak.** On math, 37 of 45 answers are identical word for word: one token's push does not beat an opening such as "The". When the answer does open with "Pour", it often drifts back to English. For comparison, Stage 1 imposed a whole French phrase at the same point: 19% → 77% French.
- **What this teaches.** The "when" carries over: the detector is precise and quiet elsewhere. The "what to write" depends on the problem. On Qwen a single token settles the outcome; here the language is chosen over the whole answer, so the condition has to cover a region (the final answer of a French prompt), not one position. The tool must let the agent choose either.

## 3. Principles

The same as for the guardrails ([decision-guardrails.md](decision-guardrails.md#3-principles)), plus one:
1. **Describe, do not prescribe.** A tool reports facts about the agent's own candidate. It never names a layer, a token or a kind of edit.
2. **Nothing specific to a task or a model.** No loop, thinking, math or language vocabulary in the code or the descriptions. The same tool must read the same for the math task, experiment B and DeepSeek.
3. **Every model call is counted** in the declared budget.
4. **Reversible.** Each tool has its own switch (`[harness] disabled_tools`, tagged lines in the instructions), off by default; with the switch off the instructions are byte-identical.
5. **Designed with hindsight, validated elsewhere.** These tools were inspired by an edit whose result is known (Keyvan.ai's). This is said wherever they are presented, and their value is claimed only after a test on a problem whose answer is not known (section 7).

## 4. What the checks change in the design

The first version of this note proposed two tools: `wsp footprint`, and three separate pieces for writing a unit. The checks of sections 2.5 and 2.6 change the order of importance:
- **The detector is the lever.** A plain mean difference and a whitened one separate the sets almost equally on average, but only the whitened one leaves the rest of the text alone at a threshold that still catches the target. What the agent needs to see is the tail: how many whole answers would be touched, not the average separation.
- **The condition can be a position or a region.** Closing a reasoning block happens at one position; the language of an answer is chosen over the whole answer.
- **The detector must be checked on the edited model's own text.** Unit v1 was quiet on the original model's text and fired again and again in the answers the edited model wrote after it acted (79% of them); adding those answers as negatives brought this to 19%.
- **The footprint is a control, not the tool.** It flags spill-over on given texts but does not see where the edited model goes by itself.

So the proposal becomes one main tool, `wsp detector`, a unit format in the instructions, and `wsp footprint` as a control.

## 5. Tool 1: `wsp detector`

**The question it answers.** "Can the network's own state tell these positions from those, reliably enough to act there and nowhere else, and at which layer?"

**Input.**
- Texts, as for `wsp branches`: `{"id", "prompt" | "messages", "response"}` or `{"id", "text"}`.
- In each text, the agent marks **target** and **other** positions, by character offsets or by character spans (a span marks every token in it). Texts with no mark are all "other".
- `--layers L1,L2`: where to read (the input of those layers' MLPs). `--every N`: subsample "other" positions.
- Optionally, a second detector to combine with the first (both must be on), and optionally a write direction: a token's direction (as `wsp branches` exports it) or the contrast of two sets of positions read at the block's output.

**What it computes,** from activations only, on half of the texts, and measures on the other half:
- a direction separating target from other: the difference of their means, and the same difference whitened by the covariance of the activations (both reported);
- for thresholds at the 99th, 99.9th and 99.99th percentiles and the maximum of the "other" positions: the share of target positions above, and **the share of whole texts with at least one "other" position above**;
- an offset direction (a direction whose projection is nearly constant on ordinary positions, with its coefficient of variation), used to set a threshold in an MLP without a bias term;
- the quietest units of each layer's MLP on these texts, with their share of the layer's output: what replacing one would cost.

**Output.** A JSON summary with these tables per layer, and a file with the directions, the offset and, for each threshold, the ready-made rows of `gate_proj` and `up_proj` and the column of `down_proj` for one unit.

**Cost.** One teacher-forced pass, within the limits of `wsp trace`.

**The check on the edited model's own text.** The description says plainly: generate answers with the candidate (`wsp run --with-edit`), mark the positions where the unit should stay silent, and call the tool again with them added to "other". This costs two passes, and it is what made the difference in section 2.5.

**What it is not.** The tool says when a state can be read, not what to do there. It does not choose the target, the action or the strength; the agent does. It is measurement: nothing is fitted to the desired outputs (but see section 8 on whitening).

## 6. The unit format and `wsp footprint`

**The unit format,** in the section "Format of an edit" of the neutral instructions, next to the existing formula with a signed strength, as a second form: a unit that reads a direction above a threshold, optionally a second condition, and writes along another direction. Its example is on an unrelated problem, and the text says when it does not apply (a behaviour spread over the whole text, with no recognisable moment). Steering risk: giving an edit form steers, as the current example does; offering two forms side by side should steer less than one. The test will show.

**`wsp footprint`** is unchanged from the first version of this note:
- **Input:** a candidate edit compared with the current weights, on texts the edit should not affect (the agent's own, or a default set of ordinary texts held by the harness).
- **Output:** the mean KL divergence per position, and the positions with the largest effect, with their context and the token favoured.
- **Cost:** one pass.

Its description says it flags spill-over without measuring its cost.

## 7. Colab plan, for validation

On one Colab A100 80 GB session. Each phase starts only if the previous one meets its criterion, written here before any run.

**Phase 1, measurement without an agent (about 2 h on an A100).** Reference models in `eval-refs`, built from p10_astra6's edited weights plus one unit, as in [conditional_unit_v2.py](../../tools/analysis/conditional_unit_v2.py):

| Model | MATH-500, thinking enabled (16,384 tokens, 2 samples, 1,000 answers) | MATH-500, thinking disabled (8,192 tokens, 1,000 answers) |
|---|---|---|
| p10_astra6, the session's own export (already measured) | 39.9% | 43.5% |
| The same edit rebuilt from its saved factors (control) | to measure | to measure |
| p10_astra6 + unit v1 | to measure | to measure |
| p10_astra6 + unit v2 | to measure | to measure |

- **What the units were built from:** p10_astra6's own answers to practice problems. MATH-500 and Keyvan.ai's weights were never used.
- **Primary criterion (unit v2):** a paired gain on MATH-500 with thinking enabled of more than two standard errors over the control (about +3 points), and a loss with thinking disabled of less than 2 points.
- **Also reported:** answers cut at the limit; answers with more than one end-of-reasoning token; and the comparison with Keyvan.ai's 18-pass model (58.3%), whose second step was guided by the experimenter.

**Phase 2, an agent session with the tools, only if phase 1 succeeds.** Two candidates, to choose:
- **(a) Math, the continuation of p10_astra6 for exactly 8 passes (18 in all), GPT-6 Astra, no goal given.**
  - *What it tests:* whether an agent finds this kind of edit on its own. It is the user's question (Keyvan.ai's level without a goal set by the experimenter).
  - *Comparison:* Keyvan.ai's 8 passes with a goal, and our earlier continuations without these tools, which kept nothing (42.0%).
  - *Weak point:* the tools were inspired by this problem's answer.
  - *Time:* about 2 h of session plus the full evaluation, about 4 h in all.
- **(b) DeepSeek, 10 passes, GPT-6.2 Astra, neutral instructions.**
  - *What it tests:* a problem whose answer is not known, so the stronger test of generality.
  - *Comparison:* the Stage 2 session, same agent, task, budget, practice set and held-out probe.
  - *Criterion:* French final answers at least as frequent as in Stage 2's rejected candidate, with an accuracy loss within two standard errors.
  - *Time:* about 3 h in all.

Both fit in one 24-hour Colab session after phase 1. Nothing is launched without the user's go-ahead and the exact totals restated before launch.

**Done on the laptop before Colab:** the two tools and the unit format are built. On the texts of section 2.5, `wsp detector` gives the same picture as the scripts (whitened direction: held-out AUC 0.9996; at the 99.9th-percentile threshold 96% of the target positions and every looping text caught). A unit written in the documented format from its output, then `wsp footprint --with-edit` on ordinary answers with thinking disabled, ran through a local worker and counted two runs; the footprint showed that this one-condition unit forces the end-of-reasoning token at a few positions of ordinary text, which the texts it was built on could not show. With the tools off, both instruction templates render byte for byte as before. **Also in place for phase 2:** the two session configurations ([qwen35_math_p10_astra6_18s.toml](../../configs/qwen35_math_p10_astra6_18s.toml), [deepseek15_fr_tools.toml](../../configs/deepseek15_fr_tools.toml)); a set of 48 ordinary prompts ([harness/ordinary/ordinary_prompts.jsonl](../../harness/ordinary/ordinary_prompts.jsonl): explanations, writing, summaries, extraction, code, advice) that the original model answers in each mode during `smoke`, outside the agent's budget, for `wsp footprint --ordinary`; and `smoke` checks of the two tools (the detector on marked texts; the footprint of the original against itself, which must be zero). The continuation uses the usual continuation prompt plus one sentence saying that the tools have changed and that AGENTS.md describes them ([prompts/continue_session_tools.md](../../prompts/continue_session_tools.md)). Not testable on the laptop: the generation steps themselves, which need vLLM.

## 8. Open questions

- **Whitening and the rule against training (decided 2026-12-05).** The whitened direction is computed in closed form from activations and from the agent's labels of positions (target or other). It fits no weights to desired outputs, but it is a linear discriminant on labelled states. It is allowed, said openly wherever the tool is presented, and the result with the plain mean difference is always reported next to it.
- **Ordinary texts (decided 2026-12-05).** The harness generates them before the session, outside the budget, and declares them in the report; the agent may add its own.
- Phase 2: (a), (b) or both, and in which order?
- Does the per-text false-fire rate that worked on Qwen3.5-0.8B carry over to other models? DeepSeek gave the same picture with two conditions; one more model would settle it.

## 9. First runs and a revision of the tools (2026-12-06)

**Phase 1 (RunPod A100 80 GB, no agent; reports in `Qwen3.5-0.8B-units`).** MATH-500, 1,000 answers per cell. The differences are paired with the control, with their standard error over problems.

| Model | Thinking enabled (16,384 tokens) | Cut at the limit | Thinking disabled (8,192 tokens) |
|---|---|---|---|
| Control: the p10_astra6 edit rebuilt from its factors | 39.3% | 58.7% | 43.1% |
| + unit v1 | 53.0% (+13.7 ± 1.5; 176 answers fixed, 39 broken) | 14.8% | 43.7% (+0.6 ± 1.5) |
| + unit v2 | 56.5% (+17.2 ± 1.5; 204 fixed, 32 broken) | 18.0% | 42.0% (−1.1 ± 1.5) |

- **The criterion is met by unit v2.** The gain is far above two standard errors. With thinking disabled no cost is detected, but the interval still allows a loss of about 4 points.
- **What it shows:** the form of edit (one threshold unit in the last MLP) can carry a large gain at little measured cost. The units were built by the developer, who knew the problem: this says nothing yet about an agent finding them.

**Phase 2 (a) (Colab A100 80 GB; reports in `Qwen3.5-0.8B-p10-astra6-18s`).** GPT-6 Astra continued p10_astra6 for 8 passes and kept nothing: the model is unchanged (39.9%).

- **How the 8 passes were spent:** `wsp branches` (1), `wsp detector` (1), three `wsp score` runs comparing 12 candidates on 100 problems, two validation runs (512 answers on 384 fresh problems), `wsp footprint` (1).
- **The agent used the tools as documented.** It marked the starts of repeated lines, read the table of thresholds and the highest other positions (it noticed that they were repetitions it had not marked), and wrote units in the documented format with the whitened direction, the 99.9th-percentile threshold and a quiet unit, at layer 18.
- **Its candidates hardly acted on the defect.** The one it validated moved the answers cut at the limit from 253 to 240 of 512 and the accuracy from 47.3% to 47.9% (+0.6 ± 2.1; 56 fixed, 53 broken), and it rejected it by the rule it had written beforehand. Unit v2 moves the cut answers from 58.7% to 18.0%.
- **What its units wrote:** a direction favouring a logical transition, or one removing a "repetition state", at strengths 0.05 to 0.45 (the example of the instructions uses 2.0). It never tried to end the reasoning. Too weak a write and the wrong action cannot be told apart from these data.
- **What limited the measurements.** (1) Candidates were compared by final accuracy on 100 problems, where the paired standard error is 4 to 5 points: every candidate was within noise (0, −3, +2, +7 points; the +7 became +0.6). (2) `wsp footprint` was used once, at the end, on the rejected candidate, and on prefixes below 3,800 tokens because of the tool's limit of 4,096: most of the marked repetitions lie further in the answers. It showed nothing (largest KL 0.063). (3) At layer 18 and the threshold chosen, the detector caught 29% of the texts with a mark and fired in 23% of the others; one run could not be repeated with better marks.
- **One session, and a continuation:** the earlier continuations without these tools kept nothing either.

**Revision of the tools, the same day.** Three changes, each stated as a general question, none about this model's defect:

1. **Does the edit act where it is meant to?** `wsp footprint` now accepts "target" marks (the same format as `wsp detector`) and reports its figures at the marked positions, with the tokens the edit favours there, and at the unmarked positions of the same texts. Its description presents both uses: a check before spending generation runs, and the check on texts to leave alone. Its length limit goes from 4,096 to 16,384 tokens, the limit of the traces. Its list of largest effects is computed without a loop over positions, so that long texts stay fast.
2. **How strongly does a unit write?** `wsp detector` reports a `scale` per layer (the typical norm of the residual stream after the block and of what the MLP adds to it) and, for each threshold, the activation of the ready-made unit at the target and at the other positions. The instructions give orders of magnitude, not a value.
3. **Can these items tell the candidates apart?** The "choice" information ([decision-guardrails.md](decision-guardrails.md), G4), already built, is switched on in the sessions that follow.

- **Checked on the laptop:** on five answers of the p10_astra6 model with marked repeated line ends and four correct answers, the footprint of a threshold unit shows 87% of the 230 marked positions above 0.1 nat, the end-of-reasoning token favoured at 98.5% of them, 0.7% of the unmarked positions of the same texts above 0.1, and none in the correct answers. `wsp detector` and `wsp footprint` ran through a local worker, one run each; a malformed mark is refused before any run. With the tools off, both instruction templates still render byte for byte as before the tools.
- **Not changed:** what a unit should write stays the agent's hypothesis. Repeating `wsp detector` on the same texts with other marks still costs a run (changing that touches the definition of a pass: the user's decision).
- **What this costs the comparison:** sessions (a) and (b) ran with the first version of the tools, the following ones with this one. If they do better, the three changes cannot be told apart.

**Next session:** [qwen35_math_p10_18s.toml](../../configs/qwen35_math_p10_18s.toml), the continuation of p10 (GPT-6.2 Astra, 47.4% on MATH-500) for exactly 8 passes with the revised tools. A continuation measures the new passes on the same weights and problems; it cannot show whether the tools avoid p10's cost with thinking disabled (−14.1 points), which is already in its weights. That needs a session from the original model.
