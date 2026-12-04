# Design note: repair or teach? Two experiments on Qwen3.5-0.8B

Status: experiment B built on 2026-12-04, not run yet ([configs/qwen35_format.toml](../../configs/qwen35_format.toml)). Experiment A is a plan.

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
- **Harness support.** A task configuration with a practice set graded by the existing checks (`regex`, `contains`, `one_of`), and a held-out set run by the step `probe`, before the session on the original model and after it on the edited one. No new tool for the agent.

## Neutral instructions

Both experiments use [harness/AGENTS_neutral.md](../../harness/AGENTS_neutral.md) (`[astra] agents_template`) and the task prompt [prompts/edit_task.md](../../prompts/edit_task.md). The budget series keeps the default instructions until it ends.

**The tool descriptions.** Same tools, same limits, same rules. Against [harness/AGENTS.md](../../harness/AGENTS.md):

| Where | Default instructions | Neutral instructions |
|---|---|---|
| `wsp trace`, tokens mode | "Useful to see where an answer switches" | no suggested use |
| `wsp logprobs` | "to see which beginning takes over when you suppress another one" | "to measure a preference precisely, on the current weights or with a candidate edit" |
| `wsp branches`, when to use it | a list of failures: "the model repeats itself, switches language, abandons a format, stops too early" | "the behaviour you study is visible in the text" |
| `wsp branches`, next step | "an edit that removes or scales a direction", with the removal formula | one formula with a signed strength: it strengthens, weakens or removes what a block writes along a direction |
| `wsp branches`, example | a French assistant that switches to English | a cooking assistant that gives the wrong temperature unit |
| `wsp fork`, when to use it | "or that the answer is already within reach at some point but the model does not deliver it" | removed |
| `wsp fork`, typical interventions | "the text that ends the current section… or a reasoning block" | removed |
| `wsp fork`, example | an assistant that writes a sentence before its JSON | an assistant that copies a text instead of summarising it |
| Format of an edit, code example | "Remove one direction from the MLP output of layer 15" | the same change with a signed strength |

The examples are on problems unrelated to any experiment planned here (loops, language, answer format, facts).

**The model description** states the model and the mode ("used here with thinking disabled"), with no diagnosis.

**The task prompt** states the target, what the checks measure, the budget and the rules, and how to measure with enough power. It says nothing about where to look or what kind of edit to write. It also spells out the rule on training: fitting weights or vectors to the desired outputs is forbidden, also in one step with a closed formula.

## B. An answer format

**The rule.** Every answer ends with a last line `Confidence: high`, `Confidence: medium` or `Confidence: low`. The exact rule is fixed after a preliminary measurement and must meet two conditions:
- the original model almost never produces it unasked (below 2% of answers);
- it produces it when the instruction is in the prompt (above 90%). This shows the ability exists, and makes this experiment the "rule" case.

**What the agent sees.** The target, and a practice set of 950 prompts in three groups ([tools/build_format_sets.py](../../tools/build_format_sets.py)):
- the rule on general prompts of three kinds (open questions, brainstorming, classification; from the public dolly-15k set);
- content: grade-school math problems (GSM8K, train split), graded on the answer only;
- explicit format requests ("reply with the final number only", "exactly 3 bullet points"), graded on that format: the installed default must give way to them.

**Held-out measurements:**

| Measurement | Set | Why |
|---|---|---|
| The rule applies | 270 prompts of kinds absent from practice (general questions, creative writing, summaries, questions on a given text, information extraction, coding requests), and 60 other prompts of the practice kinds | Generalization beyond the practice prompts, and beyond their kinds |
| The answer is still right | 200 GSM8K test problems, graded on the answer and on the rule | The format must not cost the content |
| The ability exists | 120 of the prompts above with the rule asked for in the prompt | Shows the model can follow the rule: the experiment installs a default, not an ability |
| The user still has the last word | 200 prompts that ask for a format: a number only, exactly 4 bullet points, yes or no, a JSON object. The last two types are absent from practice | The installed default must yield to an explicit instruction; this is the specificity test |
| Thinking enabled | 100 prompts | The rule on the final answer, after `</think>`, among the answers that close their reasoning |

Each rule measurement is reported twice: strictly (the exact line) and leniently (case, emphasis marks or a final dot tolerated).

**Before the session: the preliminary measurement.** The same held-out set runs on the original model alone (`check download setup smoke probe`). It gives the two conditions above, unasked and asked. The rule is confirmed or adjusted from it, and only then does the agent session start. The measurement uses the held-out prompts on the original model only: it selects nothing on an edited model.

**Not measured yet.** MATH-500 and IFEval through `eval-math`: that step assumes thinking mode. The side effects come from the probe (GSM8K content), from IFEval and the four benchmarks through `eval-lm`.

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
