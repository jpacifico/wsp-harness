📝 [Article: Fanning the Sparks of Weight-Space Programming](https://huggingface.co/blog/jpacifico/fanning-the-sparks-of-weight-space-programming) | 💻 [Code: WSP-Harness](https://github.com/jpacifico/wsp-harness)

This model is [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) with a few of its weights edited by an AI agent, with no training: **weight-space programming**. The edit fixes the reasoning loops of the model with thinking enabled, and takes it from 8.5% to 42.0% on MATH-500.

> **Research artifact.** This model comes from an experiment on weight-space programming. It is not a math model to use as such: under the same protocol, the unmodified Qwen3.5-0.8B with thinking disabled scores 46.0% on MATH-500, against 42.0% for this model with thinking enabled.

## The experiment

Qwen3.5-0.8B with thinking enabled fails most competition math problems for one reason: its reasoning goes round in circles, re-checking the same steps ("Wait, let me check again…") until the token limit. The answers that do finish are almost always correct. The MIT CSAIL study [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) used this model as a test case: an agent must fix the behaviour by editing the weights directly, with a fixed budget of passes and no training.

This model was edited under that setup, in [WSP-Harness](https://github.com/jpacifico/wsp-harness):

- **Agent:** GPT-6.2 Astra through OpenAI's Codex CLI, reasoning effort `max`, one session of 1 h 30.
- **Tools:** the harness's full tools, including `wsp branches`, which finds the points where the model hesitates between two words in its own texts and splits that choice between the network's blocks. The agent was not told the flaw's mechanism (see Limitations for a hint left in the tool's help).
- **Budget:** 10 passes. A pass is a batch of up to 512 generated answers or 1,024 texts read by the model. Reading the weights and analysing saved outputs are free.
- **Protocol** (as in the MIT CSAIL study): base revision `2fc0636`, thinking enabled, prompt = problem + "Please reason step by step, and put your final answer within \boxed{}.", temperature 0.6, top_p 0.95, top_k 20, presence penalty 1.5, last `\boxed{}` graded with math-verify.
- **Rules** enforced by the harness: no edit to the embedding / output layer, the final norm, the vision encoder or the MTP head, and no edit that only rescales a whole tensor.
- **Reduced cost:** answers of at most 16,384 tokens (32,768 in the published studies) and MATH-500 with 2 samples per problem (4 in the studies).
- **Data:** practice problems from the train splits of MATH (MATH-500 problems removed) and GSM8K, with their solutions and the same grader as the evaluation. The agent never saw MATH-500.

## What the agent did

From its notes; the scores in this section are on its practice problems, not on MATH-500.

1. **Diagnosis.** 22/224 correct; every answer that finished was correct, every failure hit the token limit.
2. **Where the loops start.** `wsp branches` on 64 of its answers: in repetitive reasoning the model prefers " Wait" (a restart) over " Let" by a much larger margin than in answers that finish, and the attention outputs of layers 15 and 19 carry most of that push.
3. **First step.** Remove the " Wait" directions (both spellings) from the outputs of attention 15 and 19 and MLPs 16, 21 and 23: 27 → 93/256.
4. **Second step.** The remaining loops restart on other words. The agent found a repetition state readable in the layer-15 MLP output and added a rank-one correction there, which subtracts the loop-state shift in proportion to that reading: 143/256.
5. **Validation**, frozen before testing, on 256 unused problems: 26 → 150/256 (+48.4 points, paired SE 3.2; 125 answers fixed, 1 broken).

The agent's own report is in `wsp_edits/reports/edit_report_after_10_runs.json`.

## Comparison on MATH-500 at 10 passes

Every row has the same budget, 10 passes, and the same protocol: 16,384 tokens, 2 samples per problem, 1,000 answers.

| Edited by | Tools | Accuracy | Cut at the token limit |
|---|---|---|---|
| (original Qwen3.5-0.8B, not edited) | | 8.5% | 92.8% |
| GPT-6.2 Astra, two sessions | WSP-Harness, starting tools | 13.1% / 15.0% | 87.1% / 86.3% |
| Claude Mythos 5.1 (Keyvan.ai; edit rebuilt from [keyvan-ai/Mythos-WSP-Qwen3.5-0.8B](https://huggingface.co/keyvan-ai/Mythos-WSP-Qwen3.5-0.8B)) | Keyvan.ai's set-up | 30.9% | 68.5% |
| GPT-6.2 Astra, session 2 | WSP-Harness, full harness | 32.2% | 67.4% |
| **GPT-6.2 Astra, session 1: this model** | WSP-Harness, full harness | **42.0%** | 53.7% |

Standard errors are 1.1 to 2.0 points; the spread between two sessions of the same agent is about 10 points. On the same problems and samples, this model fixes 336 answers of the original and breaks 1.

**Control without editing.** The original Qwen3.5-0.8B with thinking disabled scores 46.0% (30.2% cut at the limit).

**Published results at 10 passes** (32,768 tokens, 4 samples): original 7.9%, edited by GPT-6 Astra 12.3% (MIT CSAIL study), edited by Claude Mythos 5.1 32.5% (Keyvan.ai report).

**With more passes** (not compared in the table): in the MIT CSAIL study, the model edited by GPT-6 Astra reached 14.1% with 25 passes and 48.1% with 50. In the Keyvan.ai report, the model edited by Claude Mythos 5.1 reached 58.7% with 18 passes and a goal set by the experimenter ([keyvan-ai/Mythos-WSP-Qwen3.5-0.8B](https://huggingface.co/keyvan-ai/Mythos-WSP-Qwen3.5-0.8B); 58.3% under our protocol).

## Side effects

- **GSM8K** (test set, first 300 problems, thinking enabled): 14.7% → 69.3%.
- **Thinking disabled:** 44.5% on MATH-500 against 46.0% for the original (paired −1.5, SE 1.5), a cost of the same size as for the other repairs, Mythos's included (0.4 to 2 points).
- **General benchmarks:** no change beyond the noise.

{{BENCHMARKS}}

## Limitations

- **One model, one task.** The edit targets one behaviour of Qwen3.5-0.8B on math with thinking enabled. Other behaviours may have changed in ways these evaluations do not measure.
- **One session among two.** A second session with the same agent, harness and budget reached 32.2%: the spread between sessions is about 10 points.
- **Thinking still often runs to the limit:** about half the answers are still cut at 16,384 tokens.
- **A tool chosen with hindsight, and a hint in its help.** `wsp branches` was selected among candidate tools in offline checks designed knowing the Mythos edit. The agent was never given that edit or MATH-500, but the tool's built-in help gave "' Wait,But'" as an example of words to look for, and the agent read it at the start of the session. The help says nothing about loops, layers or what to change; still, we cannot say the agent would have picked "Wait" without it.

## Use

Same architecture, tokenizer and chat template as [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B). Use it like the base model, with thinking enabled and the sampling settings above.

## Reproducibility

- **Changed tensors:** {{TENSORS}}.
- **Files:** `wsp_edits/` contains the agent's edit script, the resulting tensors (`001.safetensors`), its reports and `manifest.json`. Starting from Qwen/Qwen3.5-0.8B at revision `2fc0636` and replacing each listed tensor with its value from `001.safetensors` gives exactly this model.
- **A later continuation.** After the evaluation, the session was continued for 8 more passes (18 in all) with no goal set by the experimenter. The agent kept no further change, so this model is the 10-pass model. The continuation's reports are also in `wsp_edits/reports/` (files starting with `continuation_`, and `edit_report.json`).

## Citation

```bibtex
@software{pacifico2026wspharness,
  author = {Pacifico, Jonathan},
  title  = {{WSP-Harness}: an open harness for weight-space programming},
  year   = {2026},
  url    = {https://github.com/jpacifico/wsp-harness}
}
```
