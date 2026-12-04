# What is left to repair: the failures of the edited models

Analysis of 2026-12-04, with no model run. It reads the MATH-500 answers that `eval-math` saved for the sessions of the [budget series](../results/2026-12-03-budget-series.md): 1,000 answers per model (500 problems, 2 samples, thinking enabled, at most 16,384 tokens). Script: [tools/analysis/remaining_failures.py](../../tools/analysis/remaining_failures.py).

The question: every session found its repair in a few passes and then stopped improving. What do the remaining failures look like, and what would a second repair have to address?

## Terms

- **Loop.** An answer cut at the token limit whose last 4,000 characters repeat themselves: at least half of their 8-word sequences occur more than once.
- **Long and cut.** An answer cut at the limit that was still writing new text.
- **Restart word.** The word that opens a line of a loop, such as "Wait" in the original model.

## 1. The edits remove the word, not the loop

The original model loops in 83% of its answers, and 77% of the looping lines start with "Wait". Every session of the series acted on that word. The word disappears, and the loops that remain run on other words:

| Model | "Wait" per 1,000 words | Answers still looping | Words that open the looping lines |
|---|---|---|---|
| Original | 51.0 | 83% | Wait 77%, So 9% |
| p10_astra6 | 0.4 | 35% | If 14%, So 13%, Let 10%, This 9% |
| p25_astra6 | 1.7 | 40% | So 16%, If 12%, Let 10%, This 8% |
| p50_astra6 | 1.1 | 46% | **Let 62%**, If 8%, So 7% |
| p10 | 1.2 | 24% | Alternatively 18%, If 12%, But 9%, Therefore 8% |
| p50b | 0.1 | 31% | **Thus 39%, Therefore 19%, Since 13%** |

In 98 to 100% of the remaining loops, "Wait" does not occur at all.

The two sessions that pushed the model toward particular words now loop on those words:
- **p50_astra6** reversed the "Wait" against "Let" direction. "Let" went from 6.2 to 31.0 occurrences per 1,000 words, and its loops read "Let's choose t = −6. Then (−6, −2, 6). Let's choose t = 6. Then…".
- **p50b** rerouted what the blocks wrote for "Wait" toward "Thus", "Therefore", "Next" and "Since". "Thus" went from 0.1 to 14.2 per 1,000 words, and its loops read "Therefore, the answer is 1. Therefore, the reasoning is complete. Therefore, the final answer is 1.", until the limit. The answer is there; the model does not close its reasoning.

**Reading.** "Wait" is how the loop shows in the original model, not what causes it. With the word gone, part of the loops stop, and the others go on through the next available word. This is consistent with what the sessions measured from inside: p50_astra6 saw the MLP of layer 23 compensate for its edit, and p25_astra6 found other words ("No", "However") behind the loops that remained, whose removal did not help.

## 2. What remains differs between the two agents

Share of the 1,000 answers:

| Model | Correct | Still looping | Long and cut | Finished, wrong or no answer |
|---|---|---|---|---|
| Original | 8.5% | 83.3% | 8.2% | 0% |
| p10_astra6 (GPT-6 Astra) | 39.9% | 34.5% | 22.3% | 3.3% |
| p25_astra6 (GPT-6 Astra) | 36.2% | 39.6% | 22.2% | 2.0% |
| p50_astra6 (GPT-6 Astra) | 24.4% | 45.6% | 29.8% | 0.2% |
| p10 (GPT-6.2 Astra) | 47.4% | 24.1% | 4.7% | 23.8% |
| p50b (GPT-6.2 Astra) | 47.0% | 30.7% | 9.0% | 13.3% |

- **GPT-6 Astra's edits** leave the model's way of answering untouched: when it finishes, it is almost always right, and nearly all the failures are answers that never finish.
- **GPT-6.2 Astra's edits** make the model conclude more often. p10 goes furthest: few answers are cut, but one answer in four finishes wrong or without a result, and a third of its loops (8.3% of the answers) happen in the final answer, after the reasoning is closed. This is the other face of the cost measured with thinking disabled.

## 3. How much is left to gain

The original model solves 46% of MATH-500 with thinking disabled. A failure on a problem it solves that way is a failure of the thinking mode, not of the model's ability.

| Model | Failures | On problems solved with thinking disabled | If all were recovered |
|---|---|---|---|
| p10_astra6 | 601 | 217 (36%) | about 62% |
| p25_astra6 | 638 | 244 (38%) | about 61% |
| p50_astra6 | 756 | 340 (45%) | about 58% |
| p10 | 526 | 166 (32%) | about 64% |
| p50b | 530 | 161 (30%) | about 63% |

So about 16 points remain within reach of a repair of the thinking mode, for the best sessions. It is an upper bound read on one sample per mode, not a forecast. The experimenter-steered model of Keyvan.ai (58.3%) sits just under it.

The difficulty matters: on level-5 problems, even the best models leave more than half of the answers cut (p50b: 163 of 268).

## 4. What this means for the tools

1. **Chasing the next word does not lead far.** `wsp branches` shows which word a loop goes through and which blocks push it. Removing that word moves the loop to another one. A second repair has to act on what the loop is, not on the word it shows through. MIT CSAIL's 50-pass run did this (a "repetition direction" in two MLPs, 48.1%), and our agents measured such states too, by hand, in 3 to 5 passes of `wsp trace`.
2. **The agents did not see the substitution as a whole.** They check that "Wait" drops, and sometimes notice one word rising (p50b noted "if"). None had the table of section 1. Two additions would give it, both independent of the task:
   - **a report of what changed in the text**, without a model run: on the same prompts, the answers of the current weights against a candidate's, with the outcome of each answer before and after (loop, cut, finished right or wrong) and the words that open repeated lines;
   - **a contrast of states**: the activity of the blocks at two sets of positions chosen by the agent (for example repeated lines against new lines), with how well each block separates them on positions left out.
3. **A second repair will be small, so it must be measured on many problems.** The first repair brings 30 points and shows on 64 problems. Recovering a part of the 16 points of section 3 means differences of 3 to 5 points, which need several hundred problems to see ([decision guardrails](../design/decision-guardrails.md), section 2.3).

## Limits

- One evaluation sample per model, and one session per setting.
- The loop criterion is a threshold on repeated text. A threshold of 0.4 or 0.6 moves answers between "loop" and "long and cut"; it does not change which words open the looping lines.
- "Solved with thinking disabled" uses the original model's two samples: a problem solved once counts as solved.
