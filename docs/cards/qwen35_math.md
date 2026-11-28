> **Research artifact.** This model is the result of a calibration experiment on weight-space programming, not a model to use for math. Under the same evaluation protocol, the unmodified Qwen3.5-0.8B with thinking disabled scores 46.0% on MATH-500, against 13.1% for this model in thinking mode.

## The experiment

Qwen3.5-0.8B in thinking mode fails most competition math problems for one reason: its reasoning falls into repetitive loops until the token limit. The answers that do finish are almost always correct. The MIT CSAIL study *Sparks of Weight-Space Programming* used this model as a test case: an agent must repair the behavior by editing weights directly, with a fixed budget of forward passes and no training.

This model comes from a replication of that setup, run with our own harness:

- **Agent:** GPT-6.2 Astra, through the Codex CLI, reasoning effort `max`, one session of 1 h 43 min.
- **Budget:** 10 passes. A pass is up to 512 generations or 1,024 teacher-forced texts. Reading the weights and offline analysis are free.
- **Protocol** (as in the MIT study): base revision `2fc0636`, thinking enabled, prompt = problem + "Please reason step by step, and put your final answer within \boxed{}.", temperature 0.6, top_p 0.95, top_k 20, presence penalty 1.5, last `\boxed{}` graded with math-verify.
- **Rules** enforced by the harness: no edit to the embedding / output layer, the final norm, the vision encoder or the MTP head, and no edit that only rescales a whole tensor. Skipping or closing the thinking regardless of the problem is out of scope.
- **Reduced cost:** answers of at most 16,384 tokens (32,768 in the published studies) and MATH-500 with 2 samples per problem (4 in the studies).
- **Data:** the agent had practice problems from the train splits of MATH (MATH-500 problems removed) and GSM8K, with their solutions and the same grader as the evaluation. It never saw MATH-500.

## What the agent found

1. **Diagnosis.** On 256 practice problems, every failure hit the token limit, and all answers that finished were correct.
2. **A false lead, ruled out.** Two attention heads (layer 19 head 7, layer 15 head 1) copy the continuation of an earlier occurrence of the current context. Removing them made accuracy worse (30 → 9 / 256): they retrieve earlier text but do not cause the loops.
3. **The loop state.** Comparing 300 pairs of reasoning windows that end with the same six tokens, one earlier and one repetitive, the output of the layer-11 attention separates the two states best (13.9 standard deviations, right sign in 99.7% of pairs).
4. **The edit.** A rank-one change of `model.language_model.layers.11.self_attn.o_proj.weight`. It reads this repetition signal from the attention output and subtracts the mean residual difference between repetitive and earlier states (strength 3.0, chosen on development problems).
5. **Confirmation**, frozen before testing, on 512 reserved practice problems with paired comparisons: 61 → 115 correct (+10.6 points, 95% CI +7.0 to +14.1). Sustained repetition fell from 441 to 246 answers.

## Results on MATH-500

Same protocol for every model: 16,384 tokens, 2 samples per problem, 1,000 answers.

| Model | Accuracy | Cut at the token limit |
|---|---|---|
| Qwen3.5-0.8B (original) | 8.5% | 92.8% |
| **This model** (GPT-6.2 Astra, 10 passes) | **13.1%** | 87.1% |
| Claude Mythos 5.1 edit, 10 passes (rebuilt from [keyvan-ai/Mythos-WSP-Qwen3.5-0.8B](https://huggingface.co/keyvan-ai/Mythos-WSP-Qwen3.5-0.8B)) | 30.9% | 68.5% |
| Claude Mythos 5.1, 18 passes ([keyvan-ai/Mythos-WSP-Qwen3.5-0.8B](https://huggingface.co/keyvan-ai/Mythos-WSP-Qwen3.5-0.8B)) | 58.3% | 19.8% |
| Qwen3.5-0.8B, thinking disabled (control) | 46.0% | 30.2% |

Published results with 32,768 tokens and 4 samples: original 7.9%, GPT-6 Astra 12.3% with 10 passes (MIT study); Claude Mythos 5.1 32.5% with 10 passes and 58.7% with 18 (Zenodo, doi:10.5281/zenodo.24036187).

**Reading.** This model matches the MIT result for GPT-6 Astra at the same budget. The Mythos edits keep their published scores at half the token limit, which validates the reduced protocol. With the same 10 passes, the Mythos edit (a rank-3 projection in the attention output of layers 15, 19 and 23) is much stronger than this one.

## Use

Same architecture, tokenizer and chat template as [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B); only one tensor differs. Use it like the base model, in thinking mode, with the sampling settings above. Most answers still hit a 16,384-token limit.
