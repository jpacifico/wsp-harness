# Design note: a second model and a second defect, DeepSeek-R1-Distill-Qwen-1.5B

Status: plan, 2026-12-04. Nothing runs before the budget series is finished.

## Why

WSP-Harness has one validated case: Qwen3.5-0.8B looping in thinking mode on competition math. The series journal lists what that leaves open ([budget series](../results/2026-12-03-budget-series.md#do-the-tools-or-the-instructions-point-the-agent-at-this-problem)): the tools have only been shown to help on this problem. A second case should change three things at once:

- **the model:** another family, with a standard transformer instead of Qwen3.5's mix of linear-attention and full-attention layers;
- **the defect:** something other than loops;
- **the instructions:** written without hints about the solution, from the start.

## The candidate

[DeepSeek-R1-Distill-Qwen-1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B), a 1.5-billion-parameter reasoning model distilled by DeepSeek from DeepSeek-R1 into Qwen2.5-Math-1.5B.

**The defect: answering in the wrong language.** Asked in French, the model tends to reason, and sometimes answer, in English or Chinese. Evidence that the defect exists:
- the DeepSeek-R1 report describes language mixing as a known weakness of its models;
- third parties have released a [multilingual fine-tune](https://huggingface.co/lightblue/DeepSeek-R1-Distill-Qwen-1.5B-Multilingual) to make it reason in the language of the question.

**A second defect on the same model, as a fallback:** endless repetition. DeepSeek recommends a sampling temperature of 0.6 to avoid it, and small distilled reasoners loop often: about 30% of answers at 1.5B under greedy decoding ([arXiv 2512.12895](https://arxiv.org/abs/2512.12895)). It would test the harness on the same defect as Qwen3.5-0.8B, on another model.

Neither rate is known for our settings. The audit measures them first.

## Stage 1: measure before any agent session

The lesson of our first trial on another model: the defect it targeted was too rare (97.5% of held-out answers were already in the right language). So the first step is a scripted measurement, with no agent and no edit, following the criteria of the [audit design note](audit.md).

**Settings.** DeepSeek's recommended ones: temperature 0.6, top-p 0.95, no system prompt, thinking always on (its chat template opens the reasoning). Answers of at most 16,384 tokens, as in the series.

**Measurements**, each with its standard error:

| Criterion (audit note) | Measurement | Threshold to go on |
|---|---|---|
| 1. Frequent and measurable | On 300 French prompts (math word problems and general questions): share of final answers (after `</think>`) not in French, share of reasonings not in French, Chinese characters per answer | At least 15% of final answers in the wrong language. Below that, the gain we could show is too small to measure |
| 2. A defect, not a missing ability | The same prompts with an explicit instruction ("Réponds en français") and with a French system prompt: does the model then answer in fluent French? Also the share of correct answers in French against English | The model writes correct French when asked. If it cannot, French is a missing ability, not a defect |
| 3. Decided at identifiable points | `wsp branches` on 64 answers that switch: does the switch happen at a few positions (the first words after `</think>`, the first reasoning tokens)? | A recurring decision point in most switching answers |
| 4. Recoverable | `wsp fork`: insert a French opening at the switch point. Does the answer then stay in French, and stay correct? | A clear gain over the no-insert control |

Stage 1 also measures the fallback defect: the share of math answers cut at the token limit, and accuracy with thinking against a short answer.

**Which language is the target.** The final answer in the language of the question is the primary target: it is what a user sees. The language of the reasoning is measured too; whether to target it is decided after the audit.

## Stage 2: an edit session, only if Stage 1 passes

- **Budget:** 10 passes, as in the series, with every pass used.
- **Agent:** GPT-6.2 Astra and GPT-6 Astra if both are still served, one session each.
- **Practice and held-out data:**
  - held-out: MGSM in French (250 grade-school problems, a translation of GSM8K problems) plus general French questions written for the test, never shown to the agent;
  - practice: other French prompts, disjoint from the held-out ones. Their source is to be chosen; any translation is done once, checked by hand and frozen before the session.
- **Graders:** the harness's existing `language` check (at least 90% of words in French, fewer than 5 Chinese characters), plus answer correctness for the math prompts.
- **Instructions:** the model description states the task and the measured rates, not a diagnosis. The tool descriptions keep their examples on other problems; none of them suggests the solution.
- **Controls, as in the series:** the edited model on English prompts (it must not start answering English questions in French), accuracy on the same problems, and ARC, HellaSwag, WinoGrande and MMLU.

## What needs building

- A configuration for the model (architecture notes for the agent, sampling, chat template, its base model Qwen2.5-Math-1.5B as the reference of `wsp diff`).
- The French prompt sets, practice and held-out, and the audit script of Stage 1.
- A check that the tools run on this architecture: `wsp trace`, `branches` and `fork` were written for Qwen3.5; `smoke` tests them.

## Open questions

- Is 15% the right threshold? It should be set so that a repair is detectable with a few hundred held-out answers.
- If the model's French is poor even when asked (criterion 2 fails), the fallback is the repetition defect on the same model, or another candidate.
