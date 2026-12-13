# Design note: Multi-Start and guardrails, to make a session less dependent on luck without steering the agent

**Names.** *Multi-Start* is the protocol of independent attempts followed by an honest selection (G1 and G2 below). *Guardrails* are the three kinds of optional information in the agent's results (G3, G4, G5). A session is "Multi-Start, with or without guardrails".

Status: G1 and G2 built on 2026-12-04 and run once, with GPT-6 Astra ([configs/qwen35_math_g1_astra6.toml](../../configs/qwen35_math_g1_astra6.toml), steps `attempts`, `select`, `eval-attempts`; 2026-12-05): 4 attempts of 11 passes and 5 selection passes, 49 in all. On MATH-500 at 16,384 tokens the attempts scored 30.8% to 39.4%, and the selection on the reserve picked the best one (39.4%): an insurance against an unlucky session, not a higher ceiling. G3, G4 and G5 are built too, as optional information in `wsp score` and `wsp status`, switched on by `[harness] guardrails` and off by default. The second run planned in section 7, the same protocol with G3, G4 and G5 switched on, was not run and will not be; its configuration was removed. `wsp validate` is not built. The step `deepen` (the selected attempt goes on for more passes, evaluated apart) is built. Section 2 is an analysis of sessions already run; it used no GPU.

## 1. The problem

With the same agent (GPT-6 Astra), the same harness and the same task, three sessions of the budget series gave:

| Budget | MATH-500 | The agent's own validation (gain on unseen practice problems) |
|---|---|---|
| 10 passes (p10_astra6) | 39.9% | +34.2 ± 1.9 points |
| 25 passes (p25_astra6) | 36.2% | +35.0 ± 2.5 |
| 50 passes (p50_astra6) | 24.4% | +16.6 ± 1.5 |

More passes gave a worse model. With GPT-6.2 Astra the 50-pass session did as well as the 10-pass one (47.0% and 47.4%), so a large budget does not always hurt. But one session can land far below another, and nothing in the harness protects against it.

The harness gives the agent better evidence. The decisions stay the agent's: which lever to build, which candidate to keep, when to stop. This note asks what the harness can add so that those decisions depend less on chance, **without telling the agent where to look or what to build**.

## 2. What the sessions show

Source: the files the sessions saved (`wsp/runs/*.jsonl`, `wsp/edits/`, `wsp_harness/state.json`), recomputed on 2026-12-04.

### 2.1 The largest source of luck is an early choice of construction

The three GPT-6 Astra sessions all found the "Wait" decision with `wsp branches` in their first passes. They then built three different edits from it:

| Session | Direction | Where | Validated gain |
|---|---|---|---|
| p10_astra6 | one direction common to the two forms of "Wait" | MLPs of layers 16, 21, 23 | +34.2 |
| p25_astra6 | the "Wait" token direction | MLP of layer 23 | +35.0 |
| p50_astra6 | the contrast "Wait" against "Let" | MLPs of layers 16, 21 | +16.6 |

p50_astra6 chose its direction before its first generation test (pass 7) and never left it. With that direction, layer 23 alone looked weak (18 of 128) and was set aside; p25_astra6 had measured the same thing (the "Wait" against "Let" contrast in layer 23: 8 of 32, against 18 of 32 for the token direction) and had gone the other way.

p50_astra6 wrote 40 candidate edits and ran 33. Among the 7 it never ran, four applied a two-form "Wait" direction to the MLPs of layers 16, 21 and 23: the layers and the kind of construction p10_astra6 kept. Whether they would have worked is not known.

**The gap between sessions (about 18 points of validated gain) comes from this fork, not from measurement noise.** No statistic computed on the candidates that were run could have revealed it.

### 2.2 Estimates rise when a set of problems is reused

p50_astra6 measured its family three times:

| When | Problems | Gain |
|---|---|---|
| Pass 21, strength 1, first use of 128 "selection" problems | fresh | +18.8 ± 4.1 |
| Passes 32 to 40, strengths 2, 3, 4 compared on the same problems | already used, in up to 3 earlier comparisons | +27.7 ± 3.7 (strength 3, kept) |
| Passes 41 to 50, final validation, 448 other problems | fresh | +16.6 ± 1.5 |

The first measurement on fresh problems was right. The later ones, on the same problems, were not. Across the series, the gap between the last estimate used to choose and the validated gain:

| Session | Candidates run | Last selection estimate | Validated | Difference |
|---|---|---|---|---|
| p10_astra6 | 10 | +35.2 | +34.2 | −1.0 |
| p10 | 14 | +46.9 | +43.3 | −3.6 |
| p25_astra6 | 18 | +28.9 | +35.0 | +6.1 |
| p50_astra6 | 33 | +27.7 | +16.6 | −11.1 |
| p50b | 48 | +49.6 | +41.3 | −8.3 |

The two sessions that ran the most candidates lost the most. Five sessions do not make a law.

### 2.3 Choices are made inside the noise

- **Strength 3 against strength 2** (p50_astra6, 128 problems): +2.3 ± 3.9 points. A bootstrap over the problems gives strength 3 a 64% chance of being the best of the five candidates compared there. The agent then ran a dedicated comparison (pass 40), which is the right reflex, but on problems it had already used.
- **The same answer generated twice is often different.** In pass 40, candidates were run again on 96 problems with the same seed as before. The verdict (right or wrong) changed for 30% of the answers of one candidate and 23% of the other; one candidate went from 41 to 30 correct on the same problems. Hypothesis: tiny numerical differences between batches, amplified over thousands of sampled tokens. A single answer per problem is a noisy measurement, and a seed does not make it repeatable.
- **Shortened tests.** p50_astra6 made six of its screening passes on 64 problems with answers limited to 8,192 tokens, half the evaluation's limit. p50b noted about its own 4,096-token screens that an edit "showed a smaller effect" at the full limit.

### 2.4 What statistics alone would not have caught

A standard correction (choose the best candidate on a resample of the problems, measure it on the problems left out) lowers p50_astra6's estimate from +29.0 to +25.2. The validated gain was +16.6. Selection among the candidates explains about a third of the inflation. The rest is the particular set of 128 problems, used again and again. **Better statistics on a reused set help; only fresh problems give the true figure.**

## 3. Principles

1. **Describe, do not prescribe.** A guardrail reports a fact about the agent's own measurements (how many problems, how fresh, how separated). It never names a lever, a layer, a token or a kind of edit, and never says what to do next.
2. **Nothing specific to a task or a model.** Everything below is statistics and bookkeeping. It should read the same for the math task, the answer-format experiment and the DeepSeek language experiment.
3. **Every model call is counted.** A guardrail that runs the model spends passes of the declared budget.
4. **Measured, not assumed.** Each guardrail comes with the outcome that would show it works (section 7).
5. **Reversible.** Each guardrail has its own switch in the configuration and is off by default. The harness of the budget series stays available unchanged, and going back to it is a setting, not a code change.

## 4. Proposed guardrails

Ordered by how much of the observed luck they address.

### G1. Multi-Start: independent attempts, then an honest selection

**What.** The budget is split into k independent sessions instead of one long one. Each attempt is a new conversation with its own folder; it cannot read the others. A harness step then scores the edit kept by each attempt on problems that no attempt has seen (G2), and the best one is the session's result. Example for 50 passes: 4 attempts of 11 passes, plus 5 passes for the selection (one for the original model, one per attempt).

**Why.** It is the only guardrail that addresses the largest source of luck (2.1): each attempt makes its own early choice, and a poor one is discarded on fresh data. It rests on something the harness makes true: an attempt finds a workable lever in 2 to 5 passes, so starting again is cheap. In MIT CSAIL's setting the first gain came at pass 7 of 10, and restarts would waste most of the budget.

**Neutrality.** The agent's instructions and tools do not change. Only the allocation of the budget does.

**Cost.** The diagnosis passes are paid k times. Agent tokens are multiplied by k. Wall-clock time is about the same as one long session.

**To declare when reporting.** "4 × 11 passes + selection" is another protocol than "1 × 50 passes" in one conversation, which is MIT CSAIL's. Both figures are reported, never one in place of the other.

**By-product.** Every run gives k sessions under identical conditions: the spread between sessions, which the series lacks.

### G2. A validation reserve held by the harness

**What.** A part of the practice problems is kept out of the agent's reach, under the same rule as the held-out benchmarks. It serves G1's selection. Later, it could also serve a command (`wsp validate EDIT`, a limited number of calls, one pass each) that returns only aggregate results on problems never used before.

**Why.** 2.2 and 2.4: only fresh problems give the true figure. Today each agent manages its own reserved problems, well in the sessions we read, but each in its own way and with nothing to check it.

**Neutrality.** It returns counts: correct, cut at the limit, fixed, broken, with standard errors. No text of an answer, so the reserve cannot become diagnosis material.

### G3. A ledger of what was measured on what

**What.** The harness already stores every answer by prompt. It can also count, for each practice problem, how many candidate comparisons used it. Each `wsp score` result would state: how many of its problems are fresh, how many were already used and in how many comparisons. `wsp status` would list the candidates run so far (problems, token limit, gain, standard error, fresh or reused) and the edit files written but never run.

**Why.** 2.2: the inflation came with reuse, and the agent had no count of it. 2.1: seven prepared candidates were never run. p50_astra6 kept such a ledger by hand, in a file of its own that it updated dozens of times.

**Neutrality.** It lists the agent's own actions. It ranks nothing and suggests nothing.

### G4. Statistics of a choice among candidates

**What.** When `wsp score` compares several candidates, it adds to each candidate's gain and standard error, computed from results it already has:
- the paired difference between the two best candidates, with its standard error;
- the share of bootstrap resamples in which each candidate comes first;
- the gain of the selected candidate measured on the problems left out of each resample;
- the number of problems at which the difference between the two best would reach two standard errors.

**Why.** 2.3: the agents compute some of these by hand, in different ways, and sometimes not at all.

**Limit, measured.** Run on p50_astra6's saved results (passes 32 and 33), the tool's own code returns: best minus second +2.3 ± 3.9, the best candidate first in 63% of the resamples, a gain of +25.2 on left-out problems against +28.1 measured, and 1,430 problems needed to separate the two best. So these numbers say "not separated" and lower the estimate by 3 points, where the real inflation was 11 (2.4). G4 improves the reading of one comparison. It does not replace fresh problems.

### G5. A flag when a test is not the evaluation's protocol

**What.** A `wsp score` result run with a shorter token limit or fewer samples than the evaluation says so in one field: "screening conditions: 8,192 tokens against 16,384 in the evaluation".

**Why.** 2.3. The agent chooses these conditions knowingly; the flag keeps the difference visible when it reads the result later, next to full-protocol results.

### After the first repair: deepening

Multi-Start and the guardrails make the first repair more regular. They do not help to go beyond it, and no session of the series did: the 18-pass continuation of an earlier session stayed at its 10-pass score, p25_astra6's further edits failed, and p50b ended where p10 did.

[What is left to repair](../analysis/remaining-failures.md) shows why. The edits remove the word the loops went through ("Wait"), and the loops that remain run on other words: "Let" for p50_astra6, "Thus" and "Therefore" for p50b. About 16 points stay within reach on MATH-500, on problems the model solves with thinking disabled.

**A step to observe it, built: `deepen`.** After the selection, the selected attempt's session goes on in its own workspace for `[attempts] deepen_passes` more passes (12 in the test configurations), with its notes, its edited weights and the same tools. Its model is evaluated apart: the result of Multi-Start (49 passes) is fixed before the deepening starts, and the deepened model (61 passes) is reported as an extension.

**What it is expected to show.** Probably little, as the earlier continuation did: the tools show word choices, and the remaining failures are no longer a matter of one word. That outcome would confirm that a second repair needs something new. Two additions are proposed in the analysis, neither built: a report of what changed in the text between the current weights and a candidate (no model run), and a contrast of the blocks' activity between two sets of positions chosen by the agent.

## 5. What changes for the agent

| Guardrail | What the agent sees | Where it lives |
|---|---|---|
| G1. Multi-Start | Nothing new. Its list of folders it may not read includes the other attempts' folders, as it includes other experiments today | The pipeline, around the sessions |
| G2. Validation reserve | At first, nothing but a practice set with 512 fewer problems: the reserve serves G1's selection. Later, perhaps one new command, `wsp validate`, which returns counts only | The pipeline, then one tool |
| G3. Ledger | `wsp score` says how many of its problems are fresh or already used; `wsp status` lists the candidates measured so far and the edit files never run | Two existing tools, with more in their output |
| G4. Statistics of a choice | `wsp score` with several candidates adds the difference between the two best, each candidate's share of first places and the gain measured on left-out problems | One existing tool, with more in its output |
| G5. Protocol flag | One field in the result of `wsp score` when the conditions differ from the evaluation's | One existing tool |

No new tool looks inside the network: these guardrails are about how to decide, not about how to search. The most important one (G1) is not a tool at all.

## 6. Left out on purpose

- **Suggesting what to try** (another direction, another layer, a candidate that was set aside). That is steering. G3 only shows the agent its own unexplored candidates.
- **Automatic search** over strengths or directions by the harness. It would be an optimiser working beside the agent.
- **Sharing notes between attempts.** It would make their luck correlated. A later variant could continue the best attempts with the remaining budget; it needs its own test.
- **Rules imposed on the agent** (a minimum number of problems, a required replication). The harness informs; if rules prove necessary, that is another decision.

## 7. How to measure whether it works

**Step 0, done:** the analysis of section 2. It shows where the luck is. It does not show how an agent reacts to a guardrail.

**Step 1, the main test: G1 and G2 at 50 passes with GPT-6 Astra,** the agent and budget where the problem appeared. One run of "4 × 11 + selection", about 9 hours of GPU. All four attempts are evaluated on MATH-500, not only the selected one (15 to 25 minutes each).

Written before the run:

| Question | Measure | What would count as a success |
|---|---|---|
| Does the selection pick well? | Rank, on MATH-500, of the attempt selected on the reserve | First or second of four |
| Does the result beat a typical attempt? | Selected attempt against the mean of the four | Above the mean by more than its standard error |
| Is the protocol safer than one long session? | Selected attempt against the two existing 50-pass sessions (24.4% and 47.0%) | Reported, not tested: two sessions on the other side |
| How large is the spread between identical sessions? | Standard deviation and range of the four attempts | No threshold: this is the measurement the series lacks |

**Step 2: G3, G4, G5 as instrumentation.** They cost no pass. Their effect on scores cannot be shown with a few sessions, and we do not claim one. What can be observed:
- whether the agents use them (do their notes cite freshness, the difference between the two best, the conditions?);
- the gap between the last selection estimate and the validated gain (the table of 2.2), session by session;
- the passes spent by purpose, to check that the information does not push the agent to replicate instead of exploring.

**No regression, or back to the current version.** A guardrail stays only if it helps and breaks nothing.
- **G1 and G2 first, alone** (Step 1): the attempts run with the tools exactly as in the budget series, so each attempt is also a replication of the current harness at 11 passes.
- **Then G3, G4 and G5 switched on,** in a second run of the same protocol: four attempts with the instrumentation against the four without. Signs of a regression:
  - a lower mean score of the attempts, beyond the spread of the first four;
  - fewer families of hypotheses tested, or more passes spent repeating measurements;
  - a larger gap between the agent's estimates and the validated gain.
- **Eight attempts detect a large regression, not a small one.** If the result is unclear, the guardrail stays off by default until more sessions settle it.
- **Rolling back** is switching the guardrail off in the configuration (principle 5). The descriptions added to the agent's instructions are tagged lines, as for the optional tools today: with the switch off, the instructions are the current text, byte for byte.

**What this plan cannot show.** A lower variance takes many sessions to establish: four attempts give an estimate of the spread, not a comparison of two spreads. The honest claim after Step 1 will be about one run of the new protocol, with its four attempts in full view.

## 8. Open questions

- **How many attempts for a given budget?** More attempts sample more early choices but leave fewer passes to each. 10 or 11 passes per attempt is the only length with evidence (39.9% and 47.4% at 10 passes).
- **What does the selection use?** Accuracy on the reserve, in the mode being repaired. p10 showed that an edit can cost a lot in another mode (thinking disabled) without the agent seeing it. Whether the selection should also look at other modes belongs with the side-effect panel on the roadmap.
- **Does G1 make the comparison with MIT CSAIL harder to read?** Yes, a little: the single-conversation figures stay the like-for-like comparison, and G1 is presented as a protocol of the harness.
- **Is the early choice really the dominant source for GPT-6.2 Astra too?** Section 2.1 is about three GPT-6 Astra sessions. Step 1's four attempts will show whether the pattern repeats.
