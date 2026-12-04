# Budget series: 10, 25 and 50 passes with one harness (in progress, started 2026-12-03)

MIT CSAIL measured GPT-6 Astra at three budgets: 10, 25 and 50 passes. Their MATH-500 scores were 12.3%, 14.1% and 48.1%. Our earlier sessions used only 10 passes. This series runs GPT-6.2 Astra at all three budgets, with one harness and one evaluation, so that each of our sessions has a counterpart in the MIT CSAIL study. Every session starts from the original Qwen3.5-0.8B.

| Session | Agent | Budget | Configuration | Status |
|---|---|---|---|---|
| p50 (free stop) | GPT-6.2 Astra | 50 passes, agent free to stop | [qwen35_math_p50.toml](../../configs/qwen35_math_p50.toml) | done 2026-12-03: stopped after 27 passes (see below); full evaluation queued |
| p50b | GPT-6.2 Astra | 50 passes, all used | [qwen35_math_p50b.toml](../../configs/qwen35_math_p50b.toml) | done 2026-12-03 |
| p25 | GPT-6.2 Astra | 25 passes | [qwen35_math_p25.toml](../../configs/qwen35_math_p25.toml) | queued |
| p10 | GPT-6.2 Astra | 10 passes | [qwen35_math_p10.toml](../../configs/qwen35_math_p10.toml) | queued |
| p10_astra6 | GPT-6 Astra (MIT CSAIL's agent model) | 10 passes | [qwen35_math_p10_astra6.toml](../../configs/qwen35_math_p10_astra6.toml) | running 2026-12-03 |
| p25_astra6 | GPT-6 Astra | 25 passes | [qwen35_math_p25_astra6.toml](../../configs/qwen35_math_p25_astra6.toml) | prepared; run if p10_astra6 holds up on MATH-500 |
| p50_astra6 | GPT-6 Astra | 50 passes | [qwen35_math_p50_astra6.toml](../../configs/qwen35_math_p50_astra6.toml) | prepared; first on a new 24-hour Colab session (about 11 h), if p10_astra6 holds up on MATH-500 |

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

**Candidates.** 26 candidate edits were scored in 8 paired `score` passes, up to 5 per pass. The two baseline passes (17 and 23) were reused by the two confirmation passes (26 and 27), so those spent their 256 generations on the candidate alone.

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

### p50b

To be filled in when the session ends.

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
| MIT CSAIL, GPT-6 Astra, 10 passes | at least 1.8 M (88%) | at least 62,002 (20,072) |
| MIT CSAIL, 25 passes | at least 2.7 M (91%) | at least 91,825 (29,338) |
| MIT CSAIL, 50 passes | at least 5.4 M (95%) | at least 148,959 (46,836) |

How the MIT CSAIL figures were computed: from `exp8_math/runs/*/turns/*/run.json`. Codex's usage accumulates within one conversation, so we took the last value of each conversation and added the conversations (2, 3 and 4). These figures are lower bounds. In p10c, turns 13 to 40 all report about the same cumulative usage (about 236,000 input tokens), so the work done in those turns is not fully counted.

Reading:
- **Output tokens are of the same order in both studies**, about 60,000 to 80,000 at 10 passes. This is what the agent writes: replies, code and reasoning.
- **Input tokens are about ten times higher with WSP-Harness, and 99.5% cached.** The two harnesses work differently. At MIT CSAIL, each turn is one model call: the agent writes one code block, and the next turn brings its output. With WSP-Harness, the agent runs shell commands inside one Codex session, and each command is a model call that re-reads the conversation from the cache.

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
2. **How are the extra passes spent?** Count passes used for exploration, for comparing candidate edits and for confirming them on unused problems.
3. **Side effects at each budget:** GSM8K, IFEval, thinking-disabled controls and the four benchmarks. At 10 passes, MIT CSAIL saw gains on both GSM8K and IFEval.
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
