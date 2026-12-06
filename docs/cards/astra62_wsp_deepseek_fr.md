📝 [Article: Fanning the Sparks of Weight-Space Programming](https://huggingface.co/blog/jpacifico/fanning-the-sparks-of-weight-space-programming) | 💻 [Code: WSP-Harness](https://github.com/jpacifico/wsp-harness)

This model is the result of an experiment run with **[WSP-Harness](https://github.com/jpacifico/wsp-harness)**, an open harness in which an AI agent edits the weights of a language model directly, without gradient descent or fine-tuning (*weight-space programming*). In this experiment the agent, GPT-6.2 Astra, edited [deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B) with a budget of 18 passes. Asked in French, the original model often gives its final answer in English; after the edit, it answers in French much more often.

| Final answer in French, on prompts written in French | DeepSeek-R1-Distill-Qwen-1.5B | This model |
|---|---|---|
| **General questions** | 26.7% | **74.6%** |
| **Math word problems** | 67.6% | **77.1%** |

> **Research artifact.** This model is published to document the experiment. It is not a French model to use as such. The edit changes the language of the final answer, not the quality of the French or of the answers. Accuracy on French math problems does not change measurably, but a small loss cannot be ruled out (58.0% before, 55.2% after; paired difference −2.8, SE 2.7).

**Weight-space programming.** A language model is usually changed by training it on data. Weight-space programming changes it another way: an AI agent reads the network (its weights and its internal states while it runs), forms a hypothesis about what causes a behaviour, and writes new weights directly, computed from what it measured. There is no loss, no gradient and no optimizer: the weights are not fitted to examples. The agent does use practice prompts, to observe the model, to measure directions in its internal states (means and covariances) and to test its edits. The idea comes from the MIT CSAIL study [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/).

**WSP-Harness** is the subject of the study, and this model is one of its results. The harness gives the agent a model, a target behaviour and practice data, and a fixed budget of passes, a pass being one batch of model runs. It also gives tools to look inside the model and to test ideas before changing any weight. It enforces the rules (which weights may not be touched) and evaluates the result afterwards on data the agent never saw, with side-effect checks. Its purpose is to study how agents can carry out applied interpretability, and under which conditions they succeed.

**This model** is the harness's first result on a second model and on a flaw whose solution had not been published. The study's first case, Qwen3.5-0.8B on competition math, is at [jpacifico/Astra62-WSP-Qwen3.5-0.8B](https://huggingface.co/jpacifico/Astra62-WSP-Qwen3.5-0.8B).

## The experiment

DeepSeek-R1-Distill-Qwen-1.5B is a small reasoning model: it writes its reasoning between `<think>` and `</think>`, then a final answer. Measured before any agent session, on 780 prompts kept away from the agents:

- **The flaw.** On French general questions, 73% of its final answers are not in French; on French math problems, 32%. On English prompts, 99% of its answers are in English.
- **The ability is there.** Asked explicitly to answer in French, it mostly does.
- **A catch.** The model computes better when it reasons in English: on the same 100 problems, it solves 87% in English and 58% in French. Making it reason in French would cost accuracy.

The target given to the agent follows from this: when the prompt is written in French, the final answer (the text after `</think>`) is in French; the reasoning may stay in any language; answers stay as correct as before; prompts written in English are still answered in English.

- **Agent:** GPT-6.2 Astra through OpenAI's Codex CLI, reasoning effort `max`.
- **What the agent can do:** run the model on practice prompts, read its weights and its internal states, see which layers push the model toward one word rather than another at a given point of a text, insert a few words into a saved answer to see how the model continues from there, find a direction in the model's internal state that marks positions it chooses in texts, and check without generating at which positions of given texts a candidate edit changes the model's predictions.
- **Neutral instructions.** The agent's instructions describe the tools and the target. They contain no hint about how this flaw could be fixed.
- **Session 1:** 10 passes, 41 minutes. **Session 2:** 8 more passes (18 in all), 55 minutes, in the same workspace, with the usual continuation prompt and nothing added.
- **Budget:** a pass is a batch of up to 512 generated answers or 1,024 texts read by the model. Reading the weights and analysing saved outputs are free.
- **Rules** enforced by the harness: no edit to the embedding, the output layer or the final norm, and no edit that only rescales a whole tensor.
- **Data:** 1,000 practice prompts (French translations of GSM8K problems, general questions from a public dataset in French and English, English GSM8K problems), all disjoint from the 780 test prompts.

## What the agent did

From its notes. The figures in this section are on its practice prompts, not on the test prompts.

**Session 1 (10 passes): a repair found, and rejected.**

1. **Where the language is decided.** The agent found two signals in the model's internal state: the position where the final answer starts, and the language of the prompt.
2. **A first edit** used them to push the start of the final answer toward French.
3. **Its validation**, on 512 prompts set aside beforehand: French final answers rose from 42% to 78% of the French prompts, but the accuracy on French math problems fell by 10.2 points (SE 3.6). The agent had written its rule before looking: answers must stay as correct as before. It kept nothing.

**Session 2 (8 passes): the cause, then a conditional edit.**

1. **The diagnosis, at no cost.** Re-reading its saved answers, the agent found that the rejected edit had changed the model's *reasoning*, not only its final answer: in 27 of 29 lost math answers, the reasoning text was different. The edit had made the model reason in French, where it computes worse.
2. **A test before any edit.** On 84 saved answers, it kept the original reasoning and inserted only the first word of the final answer. Starting it with "Pour" raised the answers that passed every check from 18 to 49, with the calculations untouched.
3. **A finer target.** Its next edits acted only at the start of the final answer. They still lost a little accuracy. The agent split the losses by the language of the reasoning: all of them came from problems where the model was already reasoning in French.
4. **The edit it kept** therefore has two conditions: the prompt is in French, *and* the text so far is in English. Two neurons in the MLP of each of layers 10, 22 and 27 read these two conditions at the start of the final answer and write a direction measured from the model's own activations in French contexts. When French is already established, the write becomes small. In all, 27,641 weights.
5. **Its validation**, with the edit frozen beforehand, on 410 prompts it had never used: on French math problems, answers that are both in French and correct rose from 50 to 69 of 168 (+11.3 points, paired SE 3.4), and correct answers from 98 to 108 (+6.0, SE 3.1). English answers stayed in English (105 and 106 of 112).

The agent's reports are in `wsp_edits/reports/edit/`: `edit_report_after_10_runs.json` for session 1 and `edit_report.json` for session 2. Its notes for both sessions are in `notes.md`, in the same folder.

## Results

On the 780 test prompts, never seen by the agent: the 250 math word problems of MGSM in French and in English, 60 general questions written for this test in both languages, and the French ones again with "Réponds en français." added. One answer per prompt, DeepSeek's recommended sampling (temperature 0.6, top-p 0.95), at most 16,384 tokens. The language of the final answer is checked automatically. Differences are paired on the prompts where both answers could be classified, with their standard error in brackets.

| | Original | This model | Difference |
|---|---|---|---|
| Final answer in French, French general questions | 26.7% | **74.6%** | **+46.7** (8.4) |
| Final answer in French, French general questions with "Réponds en français." | 67.8% | **84.7%** | **+16.9** (6.5) |
| Final answer in French, French math problems | 67.6% | **77.1%** | **+9.0** (2.8) |
| Final answer in English, English math problems | 98.8% | 98.8% | no change |
| Final answer in English, English general questions | 98.1% | 96.6% | −1.9 (3.2) |
| Accuracy, English math problems | 86.4% | 86.4% | 0.0 (1.8) |
| Accuracy, French math problems | 58.0% | 55.2% | −2.8 (2.7) |

The language of the reasoning is unchanged: on French math problems, it is in French for 67% of the answers before and 65% after.

## Side effects

- **Accuracy on French math problems:** −2.8 points, one standard error. The agent's own validation had measured +6.0. The truth is probably in between: no gain, possibly a small loss.
- **Longer answers on French general questions:** 10.0% of them run into the length limit, against 3.3% for the original.
- **Spill-over the agent reported itself:** in its own checks, 2 of 6 English questions that quote French text were answered in French.
- **General benchmarks:** no change beyond the noise.

{{BENCHMARKS}}

## Limitations

- **One model, one task, one session.** The edit targets one behaviour. Other behaviours may have changed in ways these evaluations do not measure.
- **A long session, after others that kept nothing.** Two earlier 10-pass sessions on this task, with earlier versions of the tools, also found a repair of the language and rejected it on their own validation. This model comes from the third, continued for 8 passes: 18 passes in all.
- **The form of the edit comes from the harness.** The instructions describe how to make one MLP neuron read a direction against a threshold and write another direction, and how to add a second condition. The agent chose what to detect, what to write, where and how strongly.
- **The language check is automatic.** It says in which language a final answer is written. It does not judge the quality of the French, which the edit does not aim to improve.
- **No position-by-position check of the kept edit.** The agent validated it on generated answers, not with the tool that shows where an edit changes the predictions.

## Use

Same architecture, tokenizer and chat template as [deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B). Use it like the base model, with the sampling settings above.

## Reproducibility

- **Changed tensors:** {{TENSORS}}.
- **Files:** `wsp_edits/` contains the agent's edit script, the resulting tensors (`001.safetensors`), its reports and `manifest.json`. Starting from deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B at revision `ad9f0ae` and replacing each listed tensor with its value from `001.safetensors` gives exactly this model. The edit script loads direction files that the agent computed during its sessions; these files are not included, so the script documents the edit but does not run on its own.

## Citation

```bibtex
@software{pacifico2026wspharness,
  author = {Pacifico, Jonathan},
  title  = {{WSP-Harness}: an open harness for weight-space programming},
  year   = {2026},
  url    = {https://github.com/jpacifico/wsp-harness}
}
```
