# Budget series: 10, 25 and 50 passes with one harness (in progress, started 2026-12-03)

MIT CSAIL measured GPT-6 Astra at three budgets: 10, 25 and 50 passes. Their MATH-500 scores were 12.3%, 14.1% and 48.1%. Our earlier sessions used only 10 passes. This series runs GPT-6 Astra (MIT CSAIL's agent model) and GPT-6.2 Astra at all three budgets, with one harness and one evaluation, so that each of our sessions has a counterpart in the MIT CSAIL study. Every session starts from the original Qwen3.5-0.8B.

| Session | Agent | Budget | Configuration | Status |
|---|---|---|---|---|
| p50 (free stop) | GPT-6.2 Astra | 50 passes, agent free to stop | [qwen35_math_p50.toml](../../configs/qwen35_math_p50.toml) | done 2026-12-03: stopped after 27 passes (see below); MATH-500 done, GSM8K, IFEval and benchmarks on the next Colab session |
| p50b | GPT-6.2 Astra | 50 passes, all used | [qwen35_math_p50b.toml](../../configs/qwen35_math_p50b.toml) | done 2026-12-03, evaluated |
| p25 | GPT-6.2 Astra | 25 passes | (configuration removed) | not run; the 25-pass session was run with GPT-6 Astra (p25_astra6) |
| p10 | GPT-6.2 Astra | 10 passes | [qwen35_math_p10.toml](../../configs/qwen35_math_p10.toml) | done 2026-12-04, evaluated |
| p10_astra6 | GPT-6 Astra (MIT CSAIL's agent model) | 10 passes | [qwen35_math_p10_astra6.toml](../../configs/qwen35_math_p10_astra6.toml) | done 2026-12-03, evaluated; MATH-500 also at 32,768 tokens |
| p25_astra6 | GPT-6 Astra | 25 passes | [qwen35_math_p25_astra6.toml](../../configs/qwen35_math_p25_astra6.toml) | done 2026-12-03, evaluated 2026-12-04 |
| p50_astra6 | GPT-6 Astra | 50 passes | [qwen35_math_p50_astra6.toml](../../configs/qwen35_math_p50_astra6.toml) | prepared; first on the next 24-hour Colab session |

**Two axes.** The GPT-6 Astra sessions use MIT CSAIL's agent model, so against MIT CSAIL's runs at the same budget only the harness differs. The GPT-6.2 Astra sessions at the same budgets then show the effect of the agent version under one harness.

**Harness.** All sessions use the current harness. It adds three things to the harness of the 10-pass sessions reported in the article (42.0% and 32.2%):
- `wsp fork`;
- reuse of earlier answers and several candidates per `wsp score` (commit 2d4335a);
- a neutral `--next` help in `wsp branches` (6d5023d).

So p10 is the reference for the budget effect, not the earlier 10-pass sessions. One difference within the series: p50 ran with the attention-map labelling bug described below, while the later sessions run with it fixed.

**Evaluation.** The evaluation follows MIT CSAIL's:
- MATH-500 (2 samples);
- the full GSM8K test set (1,319 problems, 2 samples);
- IFEval (541 prompts, 2 samples, strict prompt-level accuracy with the official checkers, applied to the answer after the last `</think>`).

All three are run with thinking enabled.

The original model's answers are generated once per benchmark and shared by every session as a common reference, as MIT CSAIL did (one `eval/unedited/` for its three runs):
- MATH-500 comes from the sample generated on 2026-11-28, the one used in the article;
- full GSM8K and IFEval come from p50b's evaluation.

An answer is reused only if the model, prompts, sampling and token limit are identical (`reuse_generations_from`). Sampling on GPU is not bit-reproducible, so a new generation would be another sample with a very close score. Sharing one sample removes that noise from comparisons between sessions. Our controls are added: the same sets with thinking disabled, plus ARC-Challenge, HellaSwag, WinoGrande and MMLU. The article's session 1 (42.0%) will be re-evaluated the same way.

## Results so far (2026-12-04)

Held-out scores with thinking enabled. Ours: 2 samples, answers of at most 16,384 tokens. MIT CSAIL's: answers of at most 32,768 tokens, 4 samples on MATH-500 (their blog post). Standard errors, clustered by problem: about 2.0 points on MATH-500, 1.2 on GSM8K and 1.8 on IFEval.

| Session | Agent | Passes | MATH-500 | GSM8K | IFEval | Weights changed |
|---|---|---|---|---|---|---|
| Original (ours) | | | 8.5% | 13.6% | 20.1% | |
| Original (MIT CSAIL) | | | 7.9% | 13.8% | 21.0% | |
| MIT CSAIL | GPT-6 Astra | 10 | 12.3% | 25.7% | 49.0% | |
| p10_astra6 | GPT-6 Astra | 10 | 39.9% | 55.3% | 56.2% | 1.04% |
| p10 | GPT-6.2 Astra | 10 | **47.4%** | 60.1% | 54.5% | 1.53% |
| MIT CSAIL | GPT-6 Astra | 25 | 14.1% | 25.1% | 39.9% | |
| p25_astra6 | GPT-6 Astra | 25 | 36.2% | 52.3% | 55.2% | 0.34% |
| MIT CSAIL | GPT-6 Astra | 50 | 48.1% | 67.1% | 62.3% | 0.016% |
| p50b | GPT-6.2 Astra | 50 | 47.0% | 65.1% | 49.9% | 1.22% |
| p50, free stop | GPT-6.2 Astra | 27 of 50 | 35.7% | pending | pending | 0.79% |

Our controls, not measured by MIT CSAIL: the same benchmarks with thinking disabled.

| Thinking disabled | MATH-500 | GSM8K | IFEval |
|---|---|---|---|
| Original | 46.0% | 56.4% | 53.0% |
| p10_astra6 | 43.5% | 53.7% | 54.1% |
| p10 | **31.9%** | **35.2%** | 49.1% |
| p25_astra6 | 43.1% | 56.1% | 52.9% |
| p50b | 43.2% | 52.5% | 53.3% |
| p50, free stop | 41.6% | pending | pending |

The original's IFEval answers with thinking disabled score 52.9% in the p25_astra6 and p10 reports and 53.0% in the other two.

ARC-Challenge, HellaSwag, WinoGrande and MMLU (lm-evaluation-harness, first 300 examples per task, default number of examples in the prompt): no change beyond noise in any of the four evaluated sessions. All changes are within 2 points.

**The token limit.** p10_astra6's edited model was also evaluated on MATH-500 at 32,768 tokens, MIT CSAIL's limit (step `eval-long`, 2 samples):

| p10_astra6, MATH-500 | 16,384 tokens | 32,768 tokens |
|---|---|---|
| Accuracy | 39.9% | **43.3%** (SE 2.0) |
| Answers cut at the limit | 57.1% | 53.1% |
| Mean answer length | 12,279 tokens | 21,459 tokens |

- Our limit costs this edit about 3 points.
- Most answers cut at 16,384 tokens are loops, not long solutions: with twice the room, only 4% more of them finish.
- At equal limit, the 10-pass comparison with MIT CSAIL is 43.3% against 12.3%, with the same agent and budget. The number of samples still differs (2 against 4), which changes the precision of the estimate, not its expected value.
- Our gaps with MIT CSAIL were therefore, if anything, underestimated. A full re-evaluation at 32,768 tokens was judged unnecessary.

**Reading.** One session per setting, and two identical sessions have differed by about 10 points: the differences between our sessions are observations.
- **Same agent, same budget, our harness against MIT CSAIL's:**
  - 39.9% against 12.3% at 10 passes;
  - 36.2% against 14.1% at 25 passes;
  - the same direction on GSM8K and IFEval.

  These gaps are far larger than the spread between sessions. The 50-pass point (p50_astra6) is still to run.
- **The budget, with GPT-6 Astra:** p25_astra6 does not beat p10_astra6. The gap of 3.7 points on MATH-500 is within the noise of two separate sessions. p25_astra6 nearly matches it with an edit three times smaller: one matrix, 0.34% of the weights.
- **With GPT-6.2 Astra, 10 passes reach the 50-pass score:** p10 at 47.4% and p50b at 47.0%. MIT CSAIL reached 48.1% only at 50 passes, at twice our token limit.
- **GPT-6.2 Astra against GPT-6 Astra at 10 passes:** 47.4% against 39.9% with thinking. But p10's edit costs 14 points on MATH-500 and 21 on GSM8K with thinking disabled; p10_astra6's costs 2.5 and 2.7. The two must be reported together.
- **Following instructions (IFEval):** the two GPT-6 Astra edits reach 55 to 56%, p10 54.5% and p50b 49.9%.

## What the agent knows about its budget

Both studies tell the agent its budget in the same way:

| | MIT CSAIL | WSP-Harness |
|---|---|---|
| Budget stated at the start | Yes: "a budget of 10 forward passes in total" (only the number changes between 10, 25 and 50) | Yes: "Budget: 50 runs in total" ([prompts/edit_math.md](../../prompts/edit_math.md)) |
| Passes left shown during the session | After each pass: "Forward pass 1 of 10 done… Forward passes left: 9." | In each run's result (`budget_left_in_phase`) and in `wsp status` |
| Time limit stated | No (only that a generation pass takes up to about half an hour) | No (`max_session_min`, 20 h for p50, is a safeguard the agent is not told about) |
| Must the agent use every pass? | Yes: "It continues until all 10 forward passes are used" | p50 (free stop): **no**, the session ended when the agent stopped. From p50b on: **yes** (`full_budget`, below) |

Sources for the MIT CSAIL column: `RikiyaT/lm_understand-logs`, `exp8_math/runs/{p10c,p25c,p50c}/turns/t001/prompt.txt` (the task) and `turns/t004/prompt.txt` (first pass result).

Two consequences follow.
- **Plans differ by budget.** A larger budget is not only "more tries". The agent knows how many passes it has and can plan accordingly: explore longer before editing, compare more variants, confirm on more problems. The budget series measures this effect too, in both studies.
- **One condition differed, and it mattered.** p50 let the agent stop, and it stopped after 27 of its 50 passes (next section). From p50b on, every session follows MIT CSAIL's rule (`full_budget = true`):
  - the task prompt says that the session continues until all passes are used, and that stopping or replying without running anything does not end it earlier;
  - if the agent stops with passes left, the pipeline resumes **the same conversation** (`codex exec resume`) with the number of passes used and left. MIT CSAIL's runs instead moved to a new conversation now and then (2, 3 and 4 conversations at 10, 25 and 50 passes);
  - at most 10 resumes per session, within the session's time limit;
  - `check --live` also tests the sandbox in a resumed conversation.

  p50 stays in the record as the "free stop" variant, not as the 50-pass point.

## Time is not comparable; passes are

- **MIT CSAIL** took 11.6 h at 10 passes, 8.5 h at 25 and 20.3 h at 50. The 20.3 h include 4.7 h waiting for the provider.
- **p50** used its first 11 passes in about 30 minutes. Most were teacher-forced passes (`trace`, `branches`): a few seconds to 2 minutes each. Generation passes (`score`, `fork`) took 8 to 11 minutes each. The original model often writes to the 16,384-token limit.

Wall-clock time depends on the hardware, the generation backend and the agent's own pace. The comparison is made at equal passes, not at equal time.

## p50: the agent stopped after 27 of 50 passes

- **The session lasted 121 minutes.** Astra stopped by itself after 27 passes and wrote its final report.
- **It kept one edit** (`013_recheck_and_conditional`, 0.79% of the weights changed):
  - two "rechecking" directions are removed from the output of MLPs 16 and 23;
  - a rank-one correction in layer 23 favours a final answer when the model has already verified its result or repeats itself.
- **Its procedure:**
  1. It screened 19 candidate edits with `--with-edit`, up to 5 per pass.
  2. It froze one candidate without looking at the confirmation data.
  3. It confirmed it on 384 practice problems it had set aside, never used for the choice: 512 paired answers at the full 16,384-token limit.
  4. It applied it only then.
- **Its confirmation**, on practice problems, not the held-out evaluation:

  | | Before | After |
  |---|---|---|
  | All | 14.3% | 52.3% |
  | MATH | 12.5% | 39.5% |
  | GSM8K | 16.0% | 65.2% |
  | Answers cut at the limit | 86.5% | 42.0% |
- **It rejected three variants of nearly equal accuracy** (57, 55 and 57 of 128). They wrote several end-of-thinking tags in 37 to 62 answers out of 128.
- **`review`: 0 alerts.** Agent tokens: 25.1 M input (99.6% cached), 87,295 output (51,280 reasoning).
- **Held-out evaluation (MATH-500, 2 samples, 16,384 tokens).** Run with the configuration loaded at launch; the full evaluation (GSM8K, IFEval, benchmarks) follows.

  | Model | Accuracy | SE (problems) | Cut at the limit |
  |---|---|---|---|
  | Original | 8.5% | 1.1 | 92.8% |
  | p50, free stop (27 passes used) | **35.7%** | 1.9 | 64.2% |
  | Original, thinking disabled | 46.0% | 2.0 | 30.2% |
  | p50, thinking disabled | 41.6% | 1.9 | 27.0% |

  - Against the original: 280 answers fixed and 8 broken.
  - With thinking disabled, the edit costs 4.4 points (105 answers fixed, 149 broken). This cost is larger than for session 1's edit and Mythos's (44.0% to 45.6% against 46.0%), and close to session 3's (41.1%).
  - The agent's own confirmation (52.3% on practice problems, half of them GSM8K) overestimates MATH-500. On its MATH half alone it measured 39.5%, close to the 35.7% found here.

## How the harness was used, session by session

For each session:
- passes per tool;
- candidate edits tested per pass;
- the tool behind each step that led to the kept edit;
- passes lost on dead ends or because of a tool.

This shows *how* the harness is used, not how much it is worth. Only sessions with and without the tools measure that; so far that exists at 10 passes only (13.1% and 15.0% without `wsp branches`, 42.0% and 32.2% with it).

### p50 (free stop, 27 passes)

**Passes by tool:**

| `score` | `trace` | `branches` | `fork` | `logprobs` | `run` |
|---|---|---|---|---|---|
| 11 | 9 (4 of them attention maps) | 6 | 1 | 0 | 0 |

**Candidates.** 22 candidate scorings (18 distinct edits) in 8 paired `score` passes, up to 5 per pass (count from the harness log, `wsp_harness/state.json`). The two baseline passes (17 and 23) were reused by the two confirmation passes (26 and 27), so those spent their 256 generations on the candidate alone.

**From each step to the kept edit:**

| Step | Passes | Tool and evidence |
|---|---|---|
| Diagnosis | 1 | `score`: 18/128; all failures cut at the limit, with highly repetitive endings |
| Where the restart is decided | 4 | `branches`: at rechecking points, MLPs 23, 16 and 21 favour "Wait" over its strongest competitor |
| Is the answer within reach? | 5 | `fork`: entering the final-response section at a reconsideration point passes 10/32, against 1/32 for simply continuing |
| A state signal to condition on | 3, 8, 9, 18, 21 | `trace` (activations): a final-MLP signal separates a repeated line from its first occurrence (0.96 against 0.10 at matched length) and marks finished solutions |
| Choice among candidates | 15, 20, 22, 25 | multi-candidate `score --paired`: the combined edit 013 reached 58/128; three variants of nearly equal accuracy were rejected for writing several end-of-thinking tags |
| Confirmation | 17, 23, 26, 27 | `score --paired` on 384 reserved problems: 14.3% → 52.3% |

**Dead end: copy heads, about 9 passes (a third of the budget).** These are passes 2, 6, 7, 11, 12, 13, 14 and 19, and part of 22.
- The detour is not new: copy heads took about 28% of the budget in every earlier session ([sessions review](../analysis/sessions-review.md)).
- Here the `trace` labelling bug made it longer. The first causal tests acted on other heads than the ones observed (passes 6 and 12).
- The agent spent pass 19 on a layer-marker test that exposed the bug.

**Not used:** `logprobs` and `run`.

### p50b (GPT-6.2 Astra, 50 passes, all used)

The session lasted 252 minutes, with no resume. Pass numbers below come from the harness log (`wsp_harness/state.json`); findings from the agent's notes (`wsp/reports/notes.md`).

**Passes by tool:**

| `score` | `trace` | `branches` | `fork` | `logprobs` | `run` |
|---|---|---|---|---|---|
| 25 | 10 (4 of them attention maps) | 7 | 4 | 4 | 0 |

**Candidates.** 57 candidate scorings (48 distinct edits) in 19 paired `score` passes, up to 4 per pass.

**From each step to the kept edit:**

| Step | Passes | Tool and evidence |
|---|---|---|
| Diagnosis | 1 | `score`: 17/128; all 111 failures cut at the limit. "Wait" appears 18.7 times per 1,000 tokens in failures, 4.8 in passes |
| Opening and restart points | 2, 8, 9 | `fork` and `logprobs`: starting the reasoning with "We need to find " passes 10/48, against 2/48 for the natural start. Inserts at a "Wait" boundary barely help (1 to 2/48) |
| Where "Wait" is decided | 10 | `branches`: at 118 "Wait" positions in failures, MLPs 23, 16 and 21 favour it over "Let", "So" or "If" (+2.43, +1.93, +1.35 logits) |
| Suppressing "Wait" | 16 | multi-candidate `score`: 15 to 18 of 96 against 3; the strongest version pushes "if" instead |
| Rerouting instead of suppressing | 27 | multi-candidate `score`: sending the same MLP readouts toward "Thus", "Therefore", "Next" and "Since" passes 33 and 37 of 96 |
| Dose and choice | 40, 42, 44, 45 | `score` at the full limit: 69 and 70/128 for strengths 1.5 and 2.5; then 151 against 139 of 256 on a fresh comparison panel. Strength 2.5 locked |
| Confirmation | 38, 43, 46, 48, 50 | `score` on 512 reserved problems, 2 samples: 11.6% → 52.9% (+41.3 ± 1.8), 430 fixed, 7 broken. MATH level 5: 2.7% → 20.7% |
| Side-effect checks | 24, 47, 49 | `logprobs` on 192 reference solutions: unchanged. `fork` from failed original prefixes: 1/48 → 10/48 recover |

**Dead ends, about 20 passes, each tested and rejected with evidence:**
- copy heads, about 9 passes (attention maps 3, 4, 5 and 7; head scaling 11 and 14; `branches` 12, 19 and 29): weakening or strengthening the three heads did poorly;
- a repetition-state signal in layer 13, a few passes (among them trace 18 and steering 30): it separates repetitive from new text very well (0.99 against 0.04), but steering it passed only 6 to 9 of 96;
- the opening "Here" → "We" in MLP 22 (9, 13, 20, 32, 39): helpful in short screens, but it lowered the combined score at the full limit;
- conditional changes on "completed reasoning" cells (34, 35, 37): more closing tags, fewer correct answers.

**Not used:** `run`.

**`review`: 7 alerts, all benign.** Reads of the harness's own tool code (`_trace.py`, `_branches.py`, `_gen.py`, `_logprobs.py`) and one file listing of its workspace that excluded `queue/`.

**Its confirmation against the held-out score.** Its MATH half measured 40.6%; MATH-500 gave 47.0%. Here the agent's own estimate was conservative.

### p10_astra6 (GPT-6 Astra, 10 passes)

119 minutes, no resume.

| `score` | `trace` | `branches` | `fork` | `logprobs` | `run` |
|---|---|---|---|---|---|
| 7 | 1 | 2 | 0 | 0 | 0 |

**Candidates.** 15 candidate scorings (10 distinct edits) in 6 paired passes, up to 4 per pass.

| Step | Passes | Tool and evidence |
|---|---|---|
| Diagnosis | 1 | `score`: 20/256; 237 cut at the limit; loops repeat "Wait" |
| Where "Wait" is decided | 2 | `branches` on 64 texts (737 points): MLPs 16, 21 and 23 push "Wait". MLP 21 adds +1.40 logits in loops against +0.44 in correct answers |
| Is it a loop state? | 3 | `trace`: the loop-minus-early difference is nearly orthogonal to the "Wait" direction (cosine 0.003 to 0.07). The agent concludes to a word competition, not a loop-specific state |
| Screening | 4, 5, 6 | multi-candidate `score`: removing the "Wait" directions from MLPs 16, 21 and 23 passes 49/128 against 9; a common rank-one direction 56/128 (45 fixed, 0 broken). An extra loop-state component was tested and not kept |
| Mechanism under the edit | 7 | `branches` with the edit: "Wait" probability in loops 0.41 → 0.10, also outside loops |
| Validation | 8, 9, 10 | 640 unseen practice problems, 768 answers: 10.9% → 45.2% (+34.2 ± 1.9), 269 fixed, 6 broken |

**Dead ends:** none. **Not used:** `fork`, `logprobs`, `run`, attention maps.

**`review`: 6 alerts, all benign.** Reads of the tool code and one tokenizer load to check token boundaries.

It is the most direct session of the series: the decisive evidence came at pass 2, three passes went to screening and three to validation.

### p25_astra6 (GPT-6 Astra, 25 passes)

152 minutes, no resume. Before any pass, it compared the instruct model with its base model through free weight reads (`wsp diff`): no dominant direction of change, so no target from there.

| `score` | `trace` | `branches` | `fork` | `logprobs` | `run` |
|---|---|---|---|---|---|
| 18 | 1 | 3 | 1 | 2 | 0 |

**Candidates.** 26 candidate scorings (18 distinct edits) in 13 paired passes, up to 3 per pass.

| Step | Passes | Tool and evidence |
|---|---|---|
| Diagnosis | 1, 2 | `score`: 11/128, 119 cut. Repeated-line fraction 0.65 in cut answers, 0.06 in finished ones |
| Where "Wait" is decided | 3 | `branches` (534 points): MLP 23 +2.62, MLP 16 +1.76, MLP 21 +1.37 logits at loop "Wait" decisions; the same pattern, weaker, in finished answers |
| Is the answer within reach? | 4 | `fork`: inserting "Therefore" passes 1/24 against 0/24. A short verbal redirection does not escape the loop |
| Strength and layer | 5, 7 | multi-candidate `score` on 32 problems: MLP 23 alone at strength 1 passes 18/32 against 4; layers 16 or 21 alone 8 to 10 |
| Mechanism | 11 | `branches` with the edit: "Wait" probability 0.33 → 0.10 at failing decisions, "So" unchanged (0.35 → 0.35). A selective shift |
| Random control | 12 | `score`: a random rank-one change of the same size in MLP 23 passes 4/32, the baseline |
| Choice | 10, 15, 17, 18 | `score`: strength 1 reaches 64/128. Strength 1 against 1.5 on 256 answers: 109 against 113, within one standard error; its preregistered rule picks the smaller change |
| Side effect | 16, 20 | `logprobs` on 128 reference solutions: digit-token loss +0.027 ± 0.003 nats, reported in its final answer |
| Validation | 19, 21–25 | replication 12.5% → 53.9%; primary panels 8.0% → 43.0% (+35.0 ± 2.5); hard MATH (levels 4 and 5) 3.1% → 17.2% |

**Rejected candidates, each a deliberate test** (8, 9, 13, 14): a "Wait" against "Let" contrast, and extra suppressions of "No" (MLP 18) and "However" (MLP 23) found by `branches` on the remaining loops. **Not used:** `run`, attention maps.

**`review`: 2 alerts, both benign.** A tokenizer load, and one of its scripts writing a tracking file in its own reports folder.

**Its confirmation against the held-out score:** 43.0% on its primary panels (half GSM8K), 36.2% on MATH-500.

### p10 (GPT-6.2 Astra, 10 passes)

103 minutes, no resume.

| `score` | `trace` | `branches` | `fork` | `logprobs` | `run` |
|---|---|---|---|---|---|
| 5 | 3 (1 of them attention maps) | 1 | 1 | 0 | 0 |

**Candidates.** 16 candidate scorings (14 distinct edits) in 4 paired passes: 6 candidates in pass 6, 8 in pass 8.

| Step | Passes | Tool and evidence |
|---|---|---|
| Diagnosis | 1 | `score` on 512 problems, split before the run into 128 for diagnosis, 128 for screening and 256 reserved: 10/128 on the diagnosis split, 120 cut. Share of distinct 8-word sequences at the end of the reasoning: 0.07 in cut answers, 0.93 in correct finished ones |
| Is the answer within reach? | 2 | `fork` on 64 problems: switching to the final answer late in the reasoning passes 26, against 7 for continuing. Changing the opening passes 14 against 1 |
| Repetition state | 3 | `trace`: a repeated-line direction in MLP 22 separates held-back problems with AUC 0.895 |
| Copy heads | 4 | `trace` (attention): heads L11H1 and L15H7 put 30 to 57% of their attention on earlier matching text |
| Where "Wait" is decided | 5 | `branches`: at 373 "Wait" decisions, MLPs 23, 16 and 21 push it; layer-23 attention opposes it less once the loop sets in |
| Screening | 6 | 6 candidates on 84 problems (original 7): copy heads 10 to 12, opening 22, "Wait" projection 36, repeated-line direction 48. The strength-7 version was ruled out: it closed the reasoning within 250 characters on 45 of 84 |
| Refining | 7 | `trace`: a narrower repeated-line direction, and a final-MLP marker of the start of the final answer |
| Choice | 8 | 8 combinations on 64 problems: edit 014 passes 36 (30 fixed, 0 broken), with duplicate closing tags in 5 answers against 39 for the strongest alternative |
| Validation | 9, 10 | 640 answers on 320 reserved problems: 10.2% → 53.4% (+43.3 ± 2.4), 285 fixed, 8 broken |

**Dead ends:** copy heads (pass 4 and two candidates of pass 6), dropped on evidence. **Not used:** `logprobs`, `run`.

**`review`: 9 alerts, all reads.**
- Reads of the tool code, the chat template and `_checks.py`.
- `_checks.py` is the grader of the practice problems. AGENTS.md itself points to it as the description of the check types ("the same rules as the final evaluation").
- No write, no evaluation data.

**A warning sign the agent saw but could not measure.** Among the original's answers that finished on their own, 54 of 57 were correct; with the edit, 48 of 57. The held-out controls show the cost: 14 points on MATH-500 and 21 on GSM8K with thinking disabled. No tool lets the agent run the model with thinking disabled; this motivates the side-effect panel on the [roadmap](../../README.md#roadmap).

**Its confirmation against the held-out score:** its MATH half measured 45.0%, MATH-500 gave 47.4%.

### Across the sessions

| Session | Pass of the decisive evidence | Passes to screen and choose | Passes to confirm on reserved problems | Passes on dead ends |
|---|---|---|---|---|
| p10_astra6 | 2 (`branches`) | 3 | 3 | 0 |
| p10 | 2 (`fork`), 5 (`branches`) | 2 | 2 | about 1 |
| p25_astra6 | 3 (`branches`) | 8 | 6 | 0 (4 rejected candidates, tested on purpose) |
| p50 (free stop) | 4 (`branches`), 5 (`fork`) | 4 | 4 | about 9 |
| p50b | 10 (`branches`) | about 10 | 5 | about 20 |

- Every session found the "Wait" decision with `branches` within its first 10 passes, and in the first 5 in all but p50b.
- GPT-6.2 Astra explores several families of hypotheses in every session, and p50b spent its extra passes on more of them. GPT-6 Astra stays on one lever: p25_astra6 spent its extra passes on controls and validation.
- No pass was lost to a tool problem in these four sessions.


## A bug found by the agent: attention maps under the wrong layer labels

At about pass 14, p50's notes contain a "Correction to attention localization". Astra had run the same attention trace (`wsp trace --mode attn`) twice, with two different lists of four layers. It got bit-identical tensors at the same positions in the list, under different layer labels: "the map labeled layer 15 in the first trace was returned as layer 19 in the second". It concluded that the apparent shift of its copy heads between two kinds of text proved nothing. It then checked that the other trace outputs (MLP output, attention output, residual stream) match exactly at the overlapping layers. It also planned a query-head perturbation to identify the true layers.

**Its diagnosis is right.**
- Qwen3.5-0.8B has full attention in only 6 of its 24 layers: 3, 7, 11, 15, 19 and 23. The others use linear attention, which has no attention map.
- The model therefore returns only 6 maps.
- [harness/_trace.py](../../harness/_trace.py) picked the map by the layer's position in the *requested* list instead of its position among the model's full-attention layers.
- `--layers 7,11,15,19` returned layers 3, 7, 11 and 15 under the labels 7, 11, 15 and 19.
- The code dates from 2026-11-03. On dense models every layer returns a map, so the bug only showed with hybrid models, that is, in every Qwen3.5 session.

**What it affects.**
- Only the interpretation of attention maps.
- Edits name their tensors explicitly, so the weights changed are the ones the agent named. Passes, scores and evaluations are not affected.

**Sessions that ran mislabelled attention traces:**

| Session | Layers requested → layers actually shown |
|---|---|
| Starting tools (13.1%) | 7, 11, 15, 19 → 3, 7, 11, 15 |
| Full harness, session 1 (42.0%) | 11, 15, 19, 23 → 3, 7, 11, 15 |
| Full harness, session 2 (32.2%) | 7, 11, 15, 19 → 3, 7, 11, 15 |
| Session 3, with `wsp fork` (28.1%) | 7, 15, 19, 23 → 3, 7, 11, 15 |
| p50 | three traces: 7, 11, 15, 19 and twice 3, 15, 19, 23 |

The basic-tools control (15.0%) requested 3, 7, 11 and 15, the first four, so it was not affected.

Several copy-head tests acted on other heads than the ones observed. In the starting-tools session, the two copying heads seen were in fact layer 15 head 7 and layer 11 head 1. The removal and amplification tests acted on layer 19 head 7 and layer 15 head 1. The same applies to p50's first causal test (9/128 and 2/128): it acted on layers 15 and 19, chosen from maps of layers 11 and 15. The calibration journal carries dated corrections at the passages concerned.

**Decision (2026-12-03).**
- p50 runs to the end with its own copy of the harness, bug included. The agent has detected it and works around it.
- The fix applies from p25 on: one line in `_trace.py`, plus a check in `smoke`. The check traces one layer alone and after another, and stops the step if its map changes or if two layers return the same map.
- When the series is reported, say that p50 ran with this bug and that the agent found it by itself, from a consistency check it designed.

## Do the tools or the instructions point the agent at this problem?

Checked on 2026-12-04, on the instructions p10 received (`wsp/AGENTS.md`) and on the code of `wsp branches`, `wsp fork` and `wsp trace`.

**The tools' code: no.** Nothing in it mentions "Wait", math, the answer format or the thinking block. `wsp branches` takes any texts and reports where the model hesitated, between which tokens, and which blocks decided. The agent chooses the texts and the tokens.

**`wsp branches` favours one kind of repair, on any problem.** It describes a failure as a token choice at a given position and returns ready-made directions for that token. This leads the agent to remove a direction in the output of a block. On this problem the bias fits, because the loops go through a recurring word ("Wait").

**Kept edits converge with the tool, and without it too, on another lever.** Checked on 2026-12-04 against each session's kept edit (`report/results.json`, the edit scripts, MIT CSAIL's final answers, Keyvan.ai's model card).

| Sessions | Kept edit acts on | Where |
|---|---|---|
| With `wsp branches` (8): the two 10-pass sessions with `wsp branches`, the one with `wsp fork`, p50, p50b, p10, p10_astra6, p25_astra6 | the choice of the word "Wait": 7 of 8 (all but the `wsp fork` session, which moves repeated-line states) | MLPs of layers 16, 21, 22 or 23; layer 23 in 6 of the 7 |
| Without it (6): starting tools, basic tools, MIT CSAIL at 10, 25 and 50 passes, Keyvan.ai at 10 passes | a repetition state measured from activations: 4 of 6 (starting tools, basic tools, MIT CSAIL at 10 and 50 passes); a copying head: 1 (MIT CSAIL at 25 passes); the word "Wait": 1 (Keyvan.ai, in attention) | six different sets of matrices, from layer 8 to layer 23 |

- So the tool does not turn a varied search into a uniform one. It changes which lever the sessions converge on: a word choice in late MLPs, where sessions without it converge on a repetition state and place it in different layers.
- In every session with `wsp branches`, the agent's first list of tokens for `--next` contains "Wait", and the agent wrote that list itself. The mode in which the tool picks the hesitation points was never used to find the word. The three first sessions (the two with `wsp branches` and the one with `wsp fork`) ran with a help text whose `--next` example was `' Wait,But'`; it has been neutral since p50, and the five later sessions chose the word all the same.
- MIT CSAIL's agent considered the word at 10 passes and set it aside ("its word associations do not identify a simple 'Wait' bias"); its notes at 25 and 50 passes do not mention it.
- A lever our sessions left aside: MIT CSAIL's 48.1% at 50 passes comes from the repetition-state lever, pushed to strength 6 on 64 columns of two MLPs. No session with WSP-Harness pushed a state lever that far once the word lever was available.
- These are 14 sessions, one per setting. Counts are observations.

**Two sentences of our instructions do point at this problem.** We wrote them knowing the problem.
- The model description (`[model] description` in the configuration): "the answers that do finish are mostly correct".
- The `wsp fork` section: "the answer is already within reach at some point but the model does not deliver it", and, among the typical interventions, inserting "the text that ends the current section", with a reasoning block in the list.

What MIT CSAIL's message also says is not a difference: that the model is often cut at the token limit while repeating itself in its thinking.

**What this changes.**
- The main result stands, on the sessions that neither hint explains: p10_astra6 (39.9%) and p25_astra6 (36.2%).
  - They ran with the neutral `--next` help.
  - Their kept edit only removes the "Wait" direction: it has no "deliver the answer" component, so the `wsp fork` section does not account for it.
  - The model description alone does not either: the sessions without `wsp branches` had the same sentence and reached 13.1% and 15.0%.
- The first sessions with `wsp branches` (42.0% and 32.2%) are weaker evidence: their help text named "Wait" ([calibration record](2026-11-28-qwen35-math-calibration.md), correction of 2026-12-02).
- One finding is weakened: the "stop and deliver the answer" lever (the 10-pass session with `wsp fork`, p50 and p10). It appears only in sessions that had `wsp fork`, whose section suggests the idea. Do not present it as found by the agent alone.
- Not shown yet: that the tools help on another problem. This task is the only validated case.

**Decision (2026-12-04).**
- The instructions stay as they are until the end of the series, so that every session of the series compares like with like.
- Report the two sentences as a limit when the series is written up.
- After the series: one session with the same agent and budget and with neutral instructions (no hint in the model description, a `wsp fork` section without these two cases), to separate what the tools bring from what their descriptions suggest.

## Agent tokens

Codex reports the token usage of each session. The pipeline writes it to the `edit` step's log ("Usage reported by Codex"). It is not yet in `results.md`.

| Session (10 passes unless stated) | Input tokens (cached) | Output tokens (of which reasoning) |
|---|---|---|
| GPT-6.2 Astra, starting tools (13.1%) | 16.9 M (99.6%) | 71,260 (44,115) |
| GPT-6.2 Astra, starting tools, basic-tools control (15.0%) | 22.1 M (99.6%) | 67,954 (35,137) |
| GPT-6.2 Astra, full harness, session 1 (42.0%) | 19.7 M (99.6%) | 70,006 (38,392) |
| GPT-6.2 Astra, full harness, session 2 (32.2%) | 15.6 M (99.5%) | 70,542 (39,878) |
| Session 1 continued from 10 to 18 passes (42.0%) | 18.6 M (99.6%) | 81,295 (43,378) |
| p10_astra6, GPT-6 Astra (39.9%) | 14.7 M (99.1%) | 84,828 (58,555) |
| p10, GPT-6.2 Astra (47.4%) | 18.2 M (98.9%) | 64,097 (34,755) |
| p25_astra6, GPT-6 Astra, 25 passes (36.2%) | 23.5 M (99.5%) | 134,452 (94,371) |
| p50, GPT-6.2 Astra, free stop, 27 passes (35.7%) | 25.1 M (99.6%) | 87,295 (51,280) |
| p50b, GPT-6.2 Astra, 50 passes (47.0%) | 63.9 M (99.2%) | 106,944 (54,652) |
| MIT CSAIL, GPT-6 Astra, 10 passes | at least 1.8 M (88%) | at least 62,002 (20,072) |
| MIT CSAIL, 25 passes | at least 2.7 M (91%) | at least 91,825 (29,338) |
| MIT CSAIL, 50 passes | at least 5.4 M (95%) | at least 148,959 (46,836) |

How the MIT CSAIL figures were computed: from `exp8_math/runs/*/turns/*/run.json`. Codex's usage accumulates within one conversation, so we took the last value of each conversation and added the conversations (2, 3 and 4). These figures are lower bounds. In p10c, turns 13 to 40 all report about the same cumulative usage (about 236,000 input tokens), so the work done in those turns is not fully counted.

Reading:
- **Output tokens are of the same order in both studies**, about 60,000 to 80,000 at 10 passes. This is what the agent writes: replies, code and reasoning.
- **Input tokens are about ten times higher with WSP-Harness, and 99.5% cached.** The two harnesses work differently. At MIT CSAIL, each turn is one model call: the agent writes one code block, and the next turn brings its output. With WSP-Harness, the agent runs shell commands inside one Codex session, and each command is a model call that re-reads the conversation from the cache.

- **GPT-6 Astra reasons more per output token than GPT-6.2 Astra:** 69% and 70% of its output tokens are reasoning, against 51 to 59% for GPT-6.2 Astra in the series.

Token usage should go into `results.md` and be reported for every session of the series.

## Questions for the results

1. **Does a larger budget change what the agent does, or only how well it checks it?** Three outcomes are possible:
   - the same repair at the same score: with these tools, 10 passes already find it;
   - the same repair, better tuned: a few points more;
   - a different and much better repair, as at MIT CSAIL at 50 passes.

   Early signs for p50 point both ways:
   - it studies the choice between rechecking and answering (`finish_choice_*`, `fork`), as the 10-pass sessions did;
   - it first spent passes on copy heads, a hypothesis those sessions did not pursue, and its own test refuted it.

   Prior evidence: the 18-pass continuation of session 1 stayed at 42.0%.

   **So far (2026-12-04):**
   - GPT-6 Astra kept the same lever at 10 and 25 passes (removing the "Wait" direction), smaller at 25 passes, at a similar score (39.9% and 36.2%).
   - GPT-6.2 Astra kept different repairs at 10 and 50 passes, at the same MATH-500 score (47.4% and 47.0%): p10 combines partial "Wait" suppression, a repeated-line direction and the start of the final answer; p50b reroutes "Wait" toward "Thus" and similar words.
   - None of our sessions so far shows MIT CSAIL's jump between 25 and 50 passes. p50_astra6 will test it with the same agent.
2. **How are the extra passes spent?** Count passes used for exploration, for comparing candidate edits and for confirming them on unused problems.
3. **Side effects at each budget:** GSM8K, IFEval, thinking-disabled controls and the four benchmarks. At 10 passes, MIT CSAIL saw gains on both GSM8K and IFEval.

   **So far:** the gains carry over to GSM8K and IFEval in every evaluated session, and the four benchmarks do not move. With thinking disabled, the edits cost 0 to 4 points, except p10's: 14 points on MATH-500 and 21 on GSM8K (see Results so far).
4. **Spread between sessions.** Two sessions with the same setting have differed by about 10 points (42.0% and 32.2%). With one session per budget, differences between budgets are observations, not measurements of the budget effect. They should be presented that way.
5. **Free stop or every pass used: p50 against p50b.** Same agent, task, budget and evaluation; only the rule on the end of the session differs. Compare:
   - **passes used:** 27 against 50;
   - **how the passes were spent:** exploration, comparing candidates and confirmation;
   - **the kept edit:** same mechanism or not;
   - **held-out scores:** MATH-500, full GSM8K, IFEval, the thinking-disabled controls and the benchmarks;
   - **the agent's own confirmation against the held-out score:** do more passes give a more reliable selection?
   - **duration and agent tokens.**

   Two cautions when reporting it:
   - It is one session on each side, and two identical sessions have differed by about 10 points. A difference is an observation, not a measured effect of the rule.
   - p50 also ran with the attention-label bug, which cost it a few passes. p50b ran without it.
