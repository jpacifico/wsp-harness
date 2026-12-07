# Design note: speed against exploration. Why sessions settle on one repair, and what the harness could add

Status (2026-12-07): analysis of one session and three proposals, now built as options that are off by default ([section 6](#6-what-was-built)). With every option off, the harness gives the agent the same instructions and the same results as before. None has been used in a session yet.

## 1. The observation

GPT-6 Astra is the agent model of the MIT CSAIL study. With 50 passes, the model it edited there scores 48.1% on MATH-500. In WSP-Harness, the same agent model was run with 50 passes twice:

| Session | Harness | MATH-500, 16,384 tokens | MATH-500, 32,768 tokens |
|---|---|---|---|
| p50_astra6 (2026-12-04) | the harness of the budget series | 24.4% | not measured |
| p50_astra6_tools (2026-12-07) | the current harness: the selectivity tools and the three guardrails | 38.1% | 43.4% |
| MIT CSAIL study, 50 passes (published) | | | 48.1% |

- **The second session repairs the first:** +13.7 points on the same problems (standard error 1.4). The agent froze its candidate before its final validation, validated it on 384 untouched practice problems (10.0% → 50.4%, +40.4 ± 2.4), and prepared its controls in advance.
- **But it lands where the 10-pass session did:** 43.4% at 32,768 tokens, against 43.3% for p10_astra6. Other measures of this session: GSM8K 57.1%, IFEval 52.1%; with thinking disabled, MATH-500 44.2% against 46.0% for the original.
- **Every session of this agent model in WSP-Harness keeps the same kind of repair.** The eight sessions with GPT-6 Astra (10, 25 and twice 50 passes, and the four attempts of the Multi-Start run) all act on the word "Wait" in the output of late MLP blocks. They score between 24.4% and 39.9% at 16,384 tokens.

Two identical sessions differ by about 4 points ([decision-guardrails.md](decision-guardrails.md)). Eight sessions on the same repair are not a matter of luck. The question of this note: why does the agent settle there, and does the harness lead it there?

## 2. Two agents, two paths

The path of the MIT CSAIL agent comes from the logs the authors published (https://github.com/RikiyaT/lm_understand-logs, folder `exp8_math`, run `p50c`: final answer, notes, and the first four fifths of the experiment history; the end of the history was read as a summary only). Ours comes from the session's own notes and files (`Qwen3.5-0.8B-p50-astra6-tools` in the reports repo).

| | MIT CSAIL's agent, 50 passes | Our agent, 50 passes (p50_astra6_tools) |
|---|---|---|
| First lever that works | A "repetition" direction measured from activations, by contrasting productive and repetitive contexts, in the MLP output of layers 15 and 19. Removed at strength 1: +24.2 points on 128 practice problems. | The direction of the word "Wait" in the MLP output of layers 16, 21 and 23, shown by `wsp branches` at pass 2. Removed from layer 23 at strength 1.5: +28.1 points on 64 practice problems at pass 6. |
| What it does next | It raises the strength step by step: 1, 2, 3, 4, then 6 on the 64 columns of each MLP that write most along the direction. Each step does better. About twenty passes go to this. | It tunes the strength (1.5 is best; 4 breaks answers that were right), validates, and compares every other idea with this candidate. |
| The other lever | Its notes never work on the word "Wait". | The state family gets one generation test (pass 17): 16 problems, answers limited to 8,192 tokens, strength 0.5. State removal alone passes 1 of 16 (original: 2). The family is dropped. |
| Kept edit | 131,072 weights, strength 6 | 1.11% of the weights, strength 1.5 |

Neither agent writes toward the token that ends the reasoning.

## 3. Why our agent settled where it did

**3.1 The tool gives a strong candidate very early.** At pass 6 the agent holds a repair worth +28 points. From then on, a new idea has to beat it in a small screening test. An idea that starts lower and climbs higher with more work cannot win that test. MIT CSAIL's lever is of that kind: it needed five increases of strength. Their agent had no earlier candidate to compare with, so it kept working on the only lever it had.

**3.2 `wsp branches` shows only the blocks that write the word directly.** It splits the model's preference for one word over another among the blocks, counting what each block adds directly to the final choice (direct logit attribution). That points to the last MLP blocks. A repetition state in layers 15 and 19 acts through the blocks that follow it, and the tool does not show it. Our agent looked for its state direction in layers 16, 21 and 23, the layers the tool had named, and defined it from the positions of "Wait" (later against earlier occurrences). Its search for a state stayed inside the frame of the word.

**3.3 An example in the instructions turned it away from one-neuron edits.** The agent had measured that ending the reasoning by hand helps: on exact repetitions, 13 of 31 answers came out right, against 5 without (+25.8 points, standard error 8.0). It did not build a neuron for it, because its detectors "touched" too many other texts: 37 to 58%.
- The instructions of `wsp detector` give this rule of thumb: a detector that catches 95% of the targets "at a threshold that touches 2% of the ordinary texts" is a candidate; if every threshold "also touches half of the ordinary texts, look at another layer".
- That example is about short messages. In a reasoning of several thousand tokens, a threshold exceeded at 0.7% of the positions is exceeded at least once in most texts. In this session's first detector, 0.68% of the other positions were above the threshold and 51% of the other texts were touched.
- The agent applied the rule and gave up. In the session that produced the 51.1% model (p10_18s, GPT-6.2 Astra), the agent saw 81% of the texts touched, went on anyway with a guard, and gained 3.7 points.

**3.4 The dropped families were tested much less than the kept one.** The kept candidate was measured on 128 and then 384 fresh problems at the full token limit. The state family was dropped on 16 problems at half the limit and one strength. The agent wrote "sample is small" in its notes, and dropped it all the same.

**What this means.** The harness trades exploration for speed. With 10 and 25 passes the trade is good: the word lever gives 39.9% and 36.2%, where the state lever gave 12.3% and 14.1% in the MIT CSAIL study. With 50 passes it becomes a ceiling.

**What it does not show.**
- MIT CSAIL has one session with 50 passes. Its 48.1% may also owe something to chance.
- Whether our agent would have reached that level with the changes below is not known.
- A tool that shows something always steers. `wsp branches` steers toward a word. Another tool would steer elsewhere. The bias moves; it does not disappear.

## 4. Three proposals

Each is stated as a question that makes sense for any model and any flaw. None mentions loops, math or a word.

### P1. Say how often a detector fires, not in how many texts

*Question: how often would a neuron reading this detector fire where it should not?*
- `wsp detector` reports, for each threshold, the share of other texts with at least one position above it (`texts_with_other_touched_pct`). This number grows with the length of the texts, whatever the detector.
- **Add:** the number of other positions above the threshold per 1,000 positions, and its median per text. **Keep** the share of texts, with a sentence saying that it depends on length.
- **Reword the example** of the instructions so that its criterion is a rate per position, not a share of texts.
- Describe, never prescribe: no threshold is recommended.
- This is closer to a calibration error than to a new tool. It is the smallest of the three changes.

### P2. A view of what happens upstream

*Question: which blocks change the outcome when they are given what they compute in a context where the behaviour is right?*
- The technique is known as activation patching. For a saved text and a decision point, the output of one block is replaced by its value in a reference context chosen by the agent (an earlier part of the same text, or a matched text where the behaviour is right), and the change of the model's choice is measured, block by block.
- It complements `wsp branches`: direct writers on one side, blocks that act through later blocks on the other.
- To settle: what a pass is for this tool (one forward pass per block and per text is costly), and how the agent names its reference contexts.
- This proposal comes from knowing where MIT CSAIL's edit acts. It is in the same position as `wsp branches`, which was designed knowing the Keyvan.ai edit: a general method, chosen with hindsight.

### P3. A flag when an idea is dropped on a smaller test than the one in place

*Question: was this candidate given the same chance as the one I am keeping?*
- The ledger (guardrail G3 of [decision-guardrails.md](decision-guardrails.md)) already records, for each comparison, the number of items, the samples and the token limit.
- **Add to `wsp status`:** for each candidate, the largest test it received, next to the largest test of the best candidate so far. For example: "candidate A: 16 items at 8,192 tokens; best candidate: 128 items at 16,384 tokens".
- It describes sizes of tests, nothing about their content. It does not group candidates into families: the harness cannot do that without reading their meaning.
- Its effect is uncertain. In this session the agent saw that its sample was small and dropped the family anyway.

## 5. How to validate, and what not to do

**The risk is not in the tools but in how they are chosen.** Each proposal is general. But adding tools because a 50-pass session lost to MIT CSAIL on this model, running 50 passes again, and repeating until it wins would fit the harness to this problem, with MATH-500 as a judge used again and again. The rule of this project forbids it: nothing in the harness may be tuned on the test problem.

1. **Each proposal is a switch, off by default.** Sessions already run keep their harness; a new session states which switches it uses.
2. **P1 first**, alone, with its reason written down.
3. **P2 and P3 are validated elsewhere, ideally before many sessions on this model:**
   - on the two other cases the harness has, to check that nothing regresses: DeepSeek-R1-Distill-Qwen-1.5B answering in French ([configs/deepseek15_fr_tools2.toml](../../configs/deepseek15_fr_tools2.toml)) and the five facts taught to Qwen3.5-0.8B ([configs/qwen35_facts.toml](../../configs/qwen35_facts.toml));
   - then on a flaw that was used to design none of the tools.
4. **A session on Qwen3.5-0.8B with 50 passes is a check, not a tuning step.** If it is run before the other cases, its result is reported as one session, with the spread between identical sessions (about 4 points) in mind.

A tool counts as general when it helps on a problem whose answer was not known when the tool was designed. The DeepSeek result met that test for the one-neuron tools. These proposals have to meet it too.

## 6. What was built

The three proposals exist as options. A git tag, `harness-2026-12-07-before-p123`, marks the harness before them.

| | Switch | What the agent gets |
|---|---|---|
| P1 | `[harness] guardrails = ["rates"]` | `wsp detector` also gives, for each threshold, the other positions above it per 1,000 (`other_positions_above_per_1000`) and per text (`other_positions_above_per_text_median`), and the length of a typical text. The sentence calling the share of texts touched "the figure that says whether it can be left on" and the example's criterion ("touches 2% of the ordinary texts") are replaced by a description of the rates and a criterion per position. |
| P3 | `[harness] guardrails = ["tests"]` | `wsp score --with-edit` gives the size of this comparison next to the largest test a candidate has had so far; `wsp status` lists the largest test of each candidate. Sizes only. |
| P2 | `[harness] extra_tools = ["patch"]` | `wsp patch CASES.jsonl OUT.json`: activation patching at a decision point, block by block, from a reference point chosen by the agent. One run per call; up to 32 cases of 8,192 tokens before each point (limits `patch_cases`, `patch_max_length`). |

**Checks made (offline, on a Mac, with the original Qwen3.5-0.8B):**
- With every option off, both instruction templates render byte for byte as before in the configurations used so far, and so does the help text of `wsp`.
- The 21 score runs of p50_astra6_tools replayed through `job_score` (`tools/analysis/guardrails_replay.py`) give the same results and the same `wsp status` with the old and the new harness. With "tests" on, the only addition is the "tests" field. Replayed, it shows that the state family's test (16 items at 8,192 tokens) came after the kept candidate had had 128 items at 16,384 tokens.
- `wsp detector` on the session's first detector input gives the same JSON and the same tensors as before with "rates" off. With "rates" on, it adds the new fields only. At layer 23, the threshold that touches 54% of the other texts is exceeded at 2.3 other positions in 1,000, about one per text.
- `wsp patch`: a point patched with itself moves nothing; three values of a real case (embedding, a middle MLP, the last MLP) recomputed by a separate script agree. A smoke check runs at setup when the tool is on.

**Not checked yet:** any agent session with these options, and their effect on the two other cases of section 5.

