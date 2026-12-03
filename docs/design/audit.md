# Design note: auditing a model before editing it

Status: draft for discussion (2026-11-30; validation plan updated 2026-12-03).

## Why

WSP-Harness can now help an agent repair a defect efficiently, once the defect is known. On Qwen3.5-0.8B the defect was given: published studies had already shown it. On our own models, we have to find it first, and our first attempt showed how this can fail.

- **Chocolatine-2-4B, November 2026.** The audit session flagged "language consistency" on the strength of **2 answers out of 110** (one Chinese word, one English word inside French sentences). The agent itself rated the expected gain "low", with confidence 0.3. Two edit sessions then tried to repair it and found nothing. The defect was too rare to measure, and possibly not a defect at all.
- **Qwen3.5-0.8B.** The defect was large and easy to measure. Thinking enabled scored 8.5%, against 46.0% with thinking disabled, and 93% of answers were cut by loops. It was also decided at a few identifiable points: the word "Wait", and three layers.

A useful audit should find defects of the second kind and reject those of the first, on any model. Done well, it is as valuable as the repair, and it applies to every model the harness touches.

## What a good target looks like

A defect is worth an edit session when it is:

1. **Frequent and measurable.** Its rate is known with a margin of error, on enough examples to detect the gain we hope for. In practice that means hundreds of examples, not tens.
2. **A real defect, not a limit of capacity.** The model can do the task in another setting, so the ability is in the weights. Examples: the model is right with thinking disabled, or its base model gets it right, or it gets it right in another language. Missing knowledge or arithmetic skill is not a good target for a weight edit.
3. **Decided at identifiable points.** The failure starts at choices that can be located (which token, which blocks), not spread over the whole answer.
4. **Recoverable.** Changing the decision at those points changes the outcome.

The four criteria can be measured, and the harness already has the tools for points 3 and 4 (`wsp branches`, `wsp fork`).

## Proposed procedure

### Stage 1: screening (scripted, no agent)

Run a fixed battery and compare the target with references. This stage is cheap, reproducible and the same for every model.

- **Battery.**
  - Standard benchmarks: MMLU, ARC, HellaSwag, WinoGrande, GSM8K, MATH-500 subsets, IFEval.
  - Behaviour probes: answer language, format compliance (JSON, lists, word limits), length and loops, refusals, multi-turn consistency.
  - Each in every mode the model offers (for example thinking enabled and disabled).
- **References.**
  - The **base model** the target was fine-tuned from (what did fine-tuning break?).
  - One or two **peers** of similar size.
  - The **target in its other modes** (what does one mode lose that another keeps? This is exactly the Qwen3.5 case).
- **Output.** For every test, the target's score, the gap to each reference with its standard error, and the share of answers cut at the length limit. A candidate is any gap larger than about two standard errors in the target's disfavour, plus any probe with a failure rate above a threshold (for example 10%).

### Stage 2: characterisation (agent session, small budget)

For each candidate, an agent session (the existing `audit` phase, restructured) reads failing outputs and sorts them into failure types: cut at the limit, wrong format, language switch, refusal, wrong answer. It then measures each type's rate on fresh prompts, with enough examples for a margin of error of a few points. It rejects candidates whose rate is too small or whose interval reaches zero. It also decides whether each is a real defect or a capacity limit (criterion 2), using the references from stage 1.

### Stage 3: editability check (agent, harness tools)

For the surviving candidates:

- **`wsp branches`** on failing and passing outputs measures how concentrated the decision is: do a few token choices and a few blocks carry the difference?
- **`wsp fork`** at those points measures the **rescue rate**: the share of failures that pass when the decision is changed, against the no-insert control.

### Stage 4: defect cards and ranking

One card per candidate:

| Field | Example (Qwen3.5-0.8B) |
|---|---|
| Defect | Reasoning loops in thinking mode on math |
| Rate (± SE) | 93% of answers cut at 16k tokens; accuracy 8.5% |
| Reference gap | −37.5 points against thinking disabled |
| Real defect? | Yes: the same model solves 46% with thinking disabled |
| Decision points | Restart token " Wait"; attention of layers 15, 19, 23 |
| Rescue rate | 37–40% when the thinking is closed at loop points (control 0%) |
| Expected gain | Large |
| Held-out test | MATH-500, 2 samples (500 problems, never shown) |

Ranking: rate × rescue rate, weighted down for low confidence. The user chooses which card goes to an edit session; the card's held-out test becomes the evaluation.

### Stage 5: the held-out test

Each retained card comes with a test built from a source disjoint from the practice data, sized so that the expected gain exceeds about three standard errors. The edit session's practice set is built at the same time, from the other source.

## Validation

The first test of the audit uses two models whose answer we already know: one with a real, editable defect and one without. An audit that gets both right is measured, not just described.

**Why this test matters (2026-12-03).** In every Qwen3.5-0.8B edit session so far, the agent was given the diagnosis. The model description at the top of its rules says that "in thinking mode it often gets stuck in repetitive reasoning until the token limit; the answers that do finish are mostly correct". The agent found the mechanism and the repair by itself, but not the symptom. MIT CSAIL's prompt gave a weaker hint: it named repetition only as an example of a failure mechanism that may be repaired. Whether an agent finds the defect without being told is exactly what an audit must do.

1. **Positive case: Qwen3.5-0.8B, blind.**
   - **Setup.** A fresh experiment folder with all earlier experiments forbidden. A neutral model description: the architecture only, no word on loops, thinking or math. An open audit prompt: find which behaviours of this model are worth a weight edit, with no criterion imposed. A fixed budget of passes.
   - **The prompt must carry no hint.** The current [prompts/audit.md](../../prompts/audit.md) defines a "blockage" as "a capability it already has (like a loop)". That example must go for this test.
   - **It passes if the top card is the thinking-mode loop on reasoning problems**, with:
     - the right magnitude: most answers cut at the length limit;
     - evidence that the ability exists elsewhere: the same problems solved with thinking disabled (46.0% against 8.5% on MATH-500);
     - plausible decision points;
     - a rescue rate (how often changing the decision at those points fixes the answer).
   - Whatever else the audit reports is useful too, as candidates for later sessions.
2. **Negative case: Chocolatine-2-4B.**
   - The first audit flagged a switch out of French on 2 answers out of 110. Two edit sessions found nothing to repair, and the held-out test later showed 97.5% of answers already in the right language.
   - **It passes if the audit concludes that language consistency is not worth an edit session.** It must judge from a rate measured on enough answers, not from a few examples. Another real defect found instead would be a welcome bonus, to be checked like any card.
3. **When.** After the 10/25/50-pass budget series, so that the two efforts do not mix.

## Cost

- **Stage 1.** About one GPU hour for a small model: benchmarks and probes for the target and two or three references, most of it with vLLM.
- **Stages 2 and 3.** One agent session of about 10 passes.

Under half the cost of an edit session, and it decides whether an edit session is worth running at all.

## Open questions

1. **How much should be scripted, and how much left to the agent?** Stage 1 is scripted here so that every model gets the same screening. Stages 2 and 3 need judgement.
2. **Which references?** The base model is natural for a fine-tune. Peers are less obvious: same size, same family, or the best available?
3. **Thresholds.** The minimum rate, minimum gap and minimum rescue rate for a card to go forward.
4. **Defect or capacity limit?** The rule above (the ability exists elsewhere) is simple but may miss cases.
5. **Where does the user come in?** Choosing the card, adding probes for the model's intended uses, or both.
