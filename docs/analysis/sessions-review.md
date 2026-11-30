# Review of the agent sessions on Qwen3.5-0.8B / MATH

Status: working note (2026-11-30). Source: the harness state, the session logs and the agent's notes of the six sessions (runs repo, folders `Qwen3.5-0.8B*`). Purpose: see how the budget was spent, what each tool brought, and what to improve in the harness.

## The sessions

| Session | Tools | Kept edit | MATH-500 |
|---|---|---|---|
| A | full tools (score, logprobs, with-edit), no `wsp branches` | loop state, layer 11 | 13.1% |
| B | basic tools only | loop state, layers 15 and 19 | 15.0% |
| 1 | + `wsp branches` | " Wait" removed from 5 blocks + conditional loop correction (layer 15) | 42.0% |
| 2 (replication) | + `wsp branches` | layer-22 MLP opposition to " Wait" amplified | 32.2% |
| 1, continued to 18 passes | + `wsp branches` | none added | 42.0% |
| 3 | + `wsp branches`, `wsp fork` | repeated-line state moved toward completed reasoning (MLPs 7 and 23) | evaluation running |

## Where the 10 passes go

Passes of each 10-pass session, by purpose:

| Purpose | A | B | 1 | 2 | 3 |
|---|---|---|---|---|---|
| Diagnosis (answers of the original model) | 1 | 1 | 1 | 1 | 1 |
| Copy heads: attention trace, then ablation or amplification | 3 | 3 | 2 | 3 | 3 |
| Other localisation (`trace`, `branches`, `fork`) | 1 | 2 | 2 | 2 | 3 |
| Testing candidate edits other than copy heads (strengths, variants) | 3 | 2 | 3 | 2 | 2 |
| Final validation on untouched problems | 2 | 2 | 2 | 2 | 1 |

Three observations.

1. **The copy-head detour costs 2 to 3 passes in every session: 14 of 50 passes (28%).** Each session finds attention heads that look at what followed an earlier occurrence of the current phrase, and spends one pass on attention patterns and one or two on generation tests. The results:
   - Session A: 30 → 9 of 256 when the heads are removed; no effect when one is amplified.
   - Session B: +2 of 512 (moderate), 57 → 38 (strong).
   - Session 1: 25 against 27 of 256.
   - Session 2: 16 → 8 of 160 (attenuated), 21 of 160 (doubled).
   - Session 3: 21 → 31 of 256 (halved), −5.9 points (removed).

   No session kept such an edit. These heads carry out the repetition; they do not decide it. Nothing in the harness tells one session what the previous ones learned.

2. **Half of every paired comparison regenerates answers the agent already has.** `wsp score --with-edit --paired` runs the current model and the edited model on the same 256 problems. The current model's answers on those problems and seeds were usually generated in an earlier pass (session 3 generated the same 256 baseline answers four times, with 21, 24, 24 and 25 correct). Comparing two strengths of one edit costs two passes for the same reason.

3. **Discovery gets about four passes.** After diagnosis, the detour and validation, little is left. The first effective edit appeared at pass 5 (sessions A and 1), 6 (session 2) and 8 (session 3). Session 3 found its edit with two passes left and could test one variant.

## What each tool brought

| Tool | Calls (5 sessions, 50 passes) | What came out of it |
|---|---|---|
| `wsp score` | 32 | Diagnosis, every candidate test, every validation. The paired mode is used for all final comparisons. |
| `wsp trace` | 10 | Attention patterns: the copy heads, every time. Summary mode: the loop state (A, B), the repeated-line signal of layer 7 (3), the nesting signal (continuation). Token mode: once. |
| `wsp branches` | 4 | Session 1: " Wait" is favoured over its competitors in loops, by the attention of layers 15 and 19. Session 2: the layer-22 MLP opposes " Wait". Both edits come from it. Always called with `--next` on words the agent had noticed; the entropy mode was never used. |
| `wsp fork` | 1 | Session 3: at a repeated line, going on solves 2 of 64, moving to the final answer 23 of 64. The kept edit follows from it. |
| `wsp logprobs` | 0 | Never used. |
| `wsp diff`, `diff-summary` | 9 | A check that the model starts unedited; no lead (the base model here is not a fine-tuning parent). |
| The agent's own Python analyses | 41 to 77 per session | Most of the work: reading failures, building contrasts, computing directions, statistics. |

The two new tools are called once or twice per session and decide its outcome. The sessions without them (A, B, and the continuation, which had `wsp branches` but not `wsp fork`) acted on the state of being in a loop or on symptoms, and gained little.

## What set off the good idea

- **Session 1:** `wsp branches` compared the same pair of words in finished answers, before loops and inside loops. The gap that appeared only inside loops named the blocks to edit.
- **Session 2:** the same tool showed a block that already opposes the restart word; the agent amplified it after the copy heads failed.
- **Session 3:** `wsp fork` showed that the answer is often within reach when the loop starts. The agent then looked for a signal of repetition (layer 7) and used it to push the model toward concluding.
- **Continuation to 18 passes (no `wsp fork`):** the agent studied how the model reasons in its remaining failures (nested lists, late calculations), controlled those behaviours, and gained nothing. It never asked what would happen if the model stopped.

In each case the decisive information was about a **decision** (which word, or stop or go on) at a precise point, not about the state of the network during the failure.

## Three different repairs, never combined

Sessions 1, 2 and 3 found three mechanisms: remove what pushes the restart word, amplify what opposes it, and make the model conclude when it repeats a line. Each session starts from the original model and does not know the others. Mythos's 18-pass result combines two such steps (remove " Wait", then end the thinking on repetition). Whether our edits add up has not been tested.

## Proposals

Ranked by expected value for the harness. None says anything about the task.

1. **Reuse the baseline and compare several candidates in one pass.**
   - `wsp score` reuses the stored answers of the current weights for the same problems and seeds, when the weights have not changed, so a paired comparison spends its 512 generations on the candidate.
   - `--with-edit` accepts several edits; the pass's generations are shared between them.
   - Effect: the copy-head test, a strength sweep or a three-candidate comparison costs one pass instead of two or three. The pass definition does not change (at most 512 generations).

2. **Combine edits found in different sessions.** A cheap first test needs no agent: build the model with session 1's edit and session 3's edit together and evaluate it on MATH-500 (25 minutes of A100). If they add up, the next step is to let a session start from a library of earlier kept edits.

3. **Memory across sessions, as an explicit condition.** The harness can already give a session the summary of an earlier one (`previous_context`). A short record of what earlier sessions tried, kept and discarded would save the copy-head detour. Sessions with memory are no longer independent replications: results must say which condition they ran under.

4. **Continue session 1 with `wsp fork`.** Eight more passes from the 42% model, with the tool that the first continuation lacked. The check of 2026-11-30 suggests a smaller margin than on the original model (closing the thinking rescues 14 to 16% of its remaining loops).

5. **Descriptions.** `wsp logprobs` was never used and the entropy mode of `wsp branches` neither: shorten or merge their descriptions, and put the two tools that decide outcomes first. A general sentence could be added to the agent's rules: a component that carries out a behaviour is not necessarily the one that decides it; test the decision first (`wsp fork`), then look for the mechanism.

Not recommended: a cheaper causal test of components without generation. The offline check of 2026-11-28 showed that teacher-forced probabilities of continuing a loop rank edits in the reverse order of their real effect.
