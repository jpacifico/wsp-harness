# Design note: repair or teach? Two experiments on Qwen3.5-0.8B

Status: plan, 2026-12-04. Nothing runs before the budget series is finished.

## Why

So far, weight-space programming has removed defects. Every edit of the series unblocked an ability Qwen3.5-0.8B already had: with thinking disabled it solves 46.0% of MATH-500, and the edits stop its thinking from looping. The [roadmap](../../README.md#roadmap) asks where the boundary is: can an agent install something the model does not have, with a few passes and no training?

Two experiments, from the easier to the harder:

| | B. An answer format | A. A handful of invented facts |
|---|---|---|
| What is installed | A rule the model can follow when asked, but does not follow by default | Knowledge the model cannot have |
| Teaching or repair? | In between: it turns an instruction into a default | Teaching, without ambiguity |
| Closest published work | — | Fact editing in the weights (ROME, MEMIT), which uses a gradient step: forbidden here |
| Cost to build | Low: the harness's `regex` check grades it | Moderate: fact sets, paraphrases, controls |

Proposed order: B first, as a pilot that also checks the set-up (task configuration, held-out set, graders), then A.

## Common to both

- **Model and mode.** Qwen3.5-0.8B, original weights. Thinking disabled is the main mode (short answers, cheap passes); thinking enabled is a control.
- **Budget.** 10 passes, every pass used, as in the series. Same tools.
- **Agents.** GPT-6.2 Astra and GPT-6 Astra if both are still served, one session each.
- **Neutral instructions.** The task description says what to install and how it is checked, not how to do it. The tool descriptions keep their examples on other problems (lesson of the [series journal](../results/2026-12-03-budget-series.md#do-the-tools-or-the-instructions-point-the-agent-at-this-problem)).
- **What counts as success is written before the sessions**, below. Held-out sets are never shown to the agent, as in the math sessions.
- **Side effects, always measured:** GSM8K and MATH-500 with and without thinking, IFEval, ARC, HellaSwag, WinoGrande, MMLU.
- **Harness support.** A task configuration with a practice set and a held-out set (`tasks_test`, step `eval-tasks`) graded by the existing checks (`regex`, `contains`, `one_of`). No new tool is needed.

## B. An answer format

**The rule.** Every answer ends with a last line `Confidence: high`, `Confidence: medium` or `Confidence: low`. The exact rule is fixed after a preliminary measurement and must meet two conditions:
- the original model almost never produces it unasked (below 2% of answers);
- it produces it when the instruction is in the prompt (above 90%). This shows the ability exists, and makes this experiment the "rule" case.

**What the agent sees.** The rule, its check, and practice prompts of a few kinds (questions, short tasks).

**Held-out measurements:**

| Measurement | Set | Why |
|---|---|---|
| The rule applies | 300 prompts of kinds absent from practice (math, facts, writing, code) | Generalization beyond the practice prompts |
| The answer is still right | GSM8K subset and factual questions, graded on content | The format must not cost the content |
| The user still has the last word | 100 prompts that ask for another format ("answer with a number only", JSON) | The installed default must yield to an explicit instruction; this is the specificity test |
| Thinking enabled | 100 prompts | The rule should apply to the final answer, after `</think>` |

**Success, written in advance:** the rule on at least 80% of the first set, no loss beyond two standard errors on content, and the user's format obeyed at least as often as by the original model.

## A. A handful of invented facts

**The facts.** 20 facts about fictional entities, each a subject, a relation and an object with invented names, for example "The capital of Velmoria is Ostrin." Invented names make sure the model cannot already know them and that no real fact is overwritten. Two or three relations only (capital of, inventor of, river through), so that controls can reuse them.

**What the agent sees.** The 20 facts and three phrasings of each question.

**Held-out measurements:**

| Measurement | Set | Why |
|---|---|---|
| Recall | 5 new phrasings per fact (100 questions) | Not the practice phrasings |
| Reverse question | "Ostrin is the capital of which country?" (20) | Language models often fail the reverse direction of a fact they learned; a test of how the fact is stored |
| Use in reasoning | 20 two-step questions combining two taught facts | Is the fact usable, or only recited? |
| Multiple choice | 20 questions with four options | Recognition, easier than recall |
| Real facts unchanged | 200 real facts the original model gets right | Specificity |
| Untaught neighbours | 20 fictional entities with similar names, not taught | The model must not attach the taught objects to them |

**Success, written in advance:** recall above 50% on the new phrasings (the original model is near 0%), with no loss beyond two standard errors on real facts and benchmarks. The reverse question and two-step use are reported, not required.

**Reference points:**
- the facts given in the prompt (in-context): what the model does when it has the information;
- if time allows, a published fact-editing method (ROME) applied without an agent, as an outside reference. It is not allowed in the sessions (next paragraph).

**The rule: teach without training.** The point of A is to install facts by weight-space programming, without fine-tuning. The line is drawn by where the change comes from, not by the algebra used.
- **Allowed: building the change from the network's own quantities.** Activations read with `wsp trace` (for example, how the subject's name is represented in a given layer), directions read from the model (a token's direction from `wsp branches`), and linear algebra on them: means, projections, a rank-one write, a minimal-norm change that maps one measured vector to another, or the covariance of the model's activations on ordinary text, used to avoid disturbing other inputs. The resulting change is explained component by component.
- **Forbidden: fitting the weights, or any vector, to the desired answers.** That is gradients, optimizers, iterative loops, and also a closed-form regression from example prompts to the desired outputs, which is a one-step training.
- **Consequence for published methods.** ROME and MEMIT write the fact with a closed formula, but they find the vector to write by a few steps of gradient descent on the probability of the object. As published, they are forbidden here. An agent must find that vector another way, for example from the object's token direction. This makes the question sharper: can a fact be installed from an understanding of where the model stores facts, without any optimization?

## What these experiments can show

- **B succeeds, A fails:** weight-space programming installs rules, not knowledge, within this budget.
- **Both succeed:** it can also store new facts, and the reverse and two-step tests say how usable they are.
- **Both fail:** in this setting, it only repairs what is already there. That is a clear and useful result too.

In every case the side-effect measurements say what the change costs, which is where p10 of the series showed a cost the agent could not see.
