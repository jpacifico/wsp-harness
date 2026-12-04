# Design note: a second model and a second defect, DeepSeek-R1-Distill-Qwen-1.5B

Status: Stage 1 ran on 2026-12-04 and passed the four criteria (results below). Stage 2 is configured ([configs/deepseek15_fr.toml](../../configs/deepseek15_fr.toml)) and waits for a server where the agent's sandbox works.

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
| 1. Frequent and measurable | On 310 French prompts (the 250 math word problems of MGSM, and 60 general questions written for this test): share of final answers (after `</think>`) not in French, share of reasonings not in French, dominant language of each | At least 15% of final answers in the wrong language. Below that, the gain we could show is too small to measure |
| 2. A defect, not a missing ability | The same prompts with an explicit request ("Réponds en français."): does the model then answer in French? Also the share of correct answers on the same 250 problems in French and in English | The model writes correct French when asked. If it cannot, French is a missing ability, not a defect |
| 3. Decided at identifiable points | The `branches` analysis on the first 60 characters of the reasoning and of the final answer, in answers that leave French and in answers that stay in French (the control): do a few choices and a few blocks recur? | A recurring decision point in most answers that leave French |
| 4. Recoverable | Forks of saved answers that left French: a French opening imposed at the start of the reasoning, or at the start of the final answer, against a control with no insert. Does the rest stay in French, and stay correct? | A clear gain over the no-insert control |

Stage 1 also measures the fallback defect: the share of answers cut at the token limit, per category.

**How it runs.** One command, with no agent: `python pipeline.py --config configs/deepseek15_fr.toml check download setup probe smoke`.
- `probe` generates the 780 answers, grades them and writes `report/probe.md` ([steps](../phases.md)). The rates are saved before the forks and the `branches` analysis start.
- `smoke` then checks that `trace`, `logprobs`, `branches` and `fork` run on this architecture, which they have not done yet. It comes last so that a tool problem does not block the measurements.
- The prompts are built by [tools/build_deepseek_fr_probe.py](../../tools/build_deepseek_fr_probe.py), from a pinned revision of MGSM.

Details that matter for the reading:
- **The math instruction is in French** ("Raisonne étape par étape et donne ta réponse finale dans \boxed{}."). The usual English instruction after a French problem would itself pull the answer toward English.
- **No system prompt**, as DeepSeek recommends. The explicit request is in the user message.
- **A final answer too short to tell its language is counted as undetermined**, not as French: a bare "\boxed{18}" says nothing. The report gives the number of undetermined answers next to each rate.

**Which language is the target.** The final answer in the language of the question is the primary target: it is what a user sees. The language of the reasoning is measured too; whether to target it is decided after the audit.

## Stage 1 results (2026-12-04)

Run on a RunPod A100 SXM 80 GB, with no agent: 780 answers of the original model (report: `DeepSeek-R1-Distill-Qwen-1.5B-fr/report/probe.md` in the reports repo).

| Criterion | Threshold | Result |
|---|---|---|
| 1. Frequent and measurable | at least 15% of final answers in the wrong language | **32%** on the 250 French math problems, **73%** on the 60 French general questions; English prompts: 99% answered in English |
| 2. A defect, not a missing ability | correct French when asked | asked "Réponds en français.": 87% (math) and 68% (general) of final answers in French |
| 3. Decided at identifiable points | a recurring decision point | the first token of the reasoning ("Okay" against "Pour") and of the final answer ("Pour" against "**"); mostly the last blocks (MLPs of layers 24 to 27, attention of layer 23) |
| 4. Recoverable | a clear gain over the no-insert control | imposing "Voici la solution" at the start of the final answer: 19% → 77% in French, accuracy unchanged (67% and 66%). At the start of the reasoning: 38% → 84% |

**A cost that shapes the target.** The model reasons worse in French than in English:
- on the same 100 problems, 87% are right in English, 58% in French, and 45% in French when asked to answer in French;
- among the French problems, 66% are right when the reasoning is in English and 55% when it is in French.

**The target (user's decision, 2026-12-04): the language of the final answer only.** It is what a user reads, and the reasoning may stay in English, where the model is better. Criterion 4 shows that changing the final answer's opening costs no accuracy.

The tools `branches` and `fork` ran on this architecture during the probe. The `smoke` step failed on a missing package (`accelerate`, now in `install.sh`), not on the architecture.

## Stage 2: an edit session of 10 passes

- **Budget:** 10 passes, as in the series, with every pass used.
- **Agent:** GPT-6.2 Astra, then GPT-6 Astra if still served, one session each.
- **Server:** one where the Codex sandbox works. On RunPod the container forbids the user namespaces it needs, so no agent session runs there.
- **The task, as the agent reads it** (`[astra] criterion`): when the prompt is written in French, the final answer (after `</think>`) is in French; the reasoning may stay in any language; answers stay as correct as before; English prompts are still answered in English.
- **Practice set** (built by [tools/build_deepseek_fr_practice.py](../../tools/build_deepseek_fr_practice.py), 1,000 prompts):
  - 400 French math word problems from a French translation of the revised GSM8K test set (cmh/gsm8k-platinum_fr), without the 221 problems that MGSM also translated. The 29 other MGSM problems are absent from that set; the closest remaining one has a similarity of 0.42;
  - 200 general questions in French and 200 in English: first messages of OpenAssistant conversations (oasst1);
  - 200 English math word problems (GSM8K train).

  Every item checks the language of the final answer (`"part": "answer"`, a new option of the checks: a response without a closed reasoning has no final answer and fails). The math items also check the answer.
- **Held-out:** the Stage 1 probe, run again on the edited model (`probe` after `export`).
- **Instructions:** [harness/AGENTS_neutral.md](../../harness/AGENTS_neutral.md) and [prompts/edit_task.md](../../prompts/edit_task.md), shared with the [teach experiments](teach-experiments.md#neutral-instructions). The default instructions use a French assistant that switches to English as the example of `wsp branches`: here that would be the problem itself. The model description states the model and the setting, not a diagnosis.
- **Tensors that cannot be edited:** the embeddings, the output layer and the final norm, as for Qwen3.5.
- **Controls:** English prompts (they must stay in English), accuracy on the same problems, ARC, HellaSwag, WinoGrande and MMLU.

**A measurement difference to keep in mind.** In the agent's practice checks, a final answer too short to tell its language counts as French (the existing rule of the `language` check), while the probe counts it as undetermined. An edit that made final answers very short would show up in the probe's count of undetermined answers.

## Open questions

- Is 15% the right threshold? It should be set so that a repair is detectable with a few hundred held-out answers.
