📝 [Article: Fanning the Sparks of Weight-Space Programming](https://huggingface.co/blog/jpacifico/fanning-the-sparks-of-weight-space-programming) | 💻 [Code: WSP-Harness](https://github.com/jpacifico/wsp-harness)

This model is the result of an experiment run with **[WSP-Harness](https://github.com/jpacifico/wsp-harness)**, an open harness in which an AI agent edits the weights of a language model directly, without gradient descent or fine-tuning (*weight-space programming*). In this experiment the agent, GPT-6 Astra, the agent model of the MIT CSAIL study that introduced the method, edited [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) with a budget of 50 passes. With thinking enabled, the original model runs into the token limit on most math problems; after the edit, most answers finish.

| Thinking enabled | Qwen3.5-0.8B | This model, 16,384 tokens | This model, 32,768 tokens |
|---|---|---|---|
| **MATH-500** | 8.5% | **57.2%** | **57.6%** |
| **GSM8K** | 13.6% | **71.5%** | **71.9%** |
| **IFEval** | 20.1% | **54.7%** | **56.2%** |

The original model is measured at 16,384 tokens (at 32,768, the MIT CSAIL study reports 7.9%, 13.8% and 21.0%). With the same agent model and the same budget of 50 passes, the model edited in the MIT CSAIL study scores 48.1% on MATH-500, 67.1% on GSM8K and 62.3% on IFEval (32,768 tokens; 4 samples on MATH-500).

> **Research artifact.** This model is published to document the experiment. It is not a math model to use as such. With thinking enabled it scores well above the unmodified Qwen3.5-0.8B with thinking disabled (57.2% against 46.0% on MATH-500). With thinking disabled, it loses 4.2 points on MATH-500 against the unmodified model (41.8% against 46.0%; paired SE 1.5).

**Weight-space programming.** A language model is usually changed by training it on data. Weight-space programming changes it another way: an AI agent reads the network (its weights and its internal states while it runs), forms a hypothesis about what causes a behaviour, and writes new weights directly, computed from what it measured. There is no loss, no gradient and no optimizer: the weights are not fitted to examples. The agent does use practice problems, to observe the model, to measure directions in its internal states and to test its edits. Each change comes with a stated mechanism, which can then be tested. The idea and its first test case come from the MIT CSAIL study [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/).

**WSP-Harness** gives the agent a model, a target behaviour, practice data and a fixed budget of passes, a pass being one batch of model runs. It also gives tools to look inside the model and to test ideas before changing any weight. It enforces the rules (which weights may not be touched) and evaluates the result afterwards on data the agent never saw, with side-effect checks.

## The experiment

Qwen3.5-0.8B with thinking enabled fails most competition math problems, mostly for one reason: its reasoning goes round in circles, re-checking the same steps until the token limit. The answers that do finish are almost always correct (on MATH-500, 72 of its 1,000 answers finish, and all 72 are correct). In MIT CSAIL's test case, an agent must fix this behaviour by editing the weights directly, with a fixed budget of passes and no training.

- **Agent:** GPT-6 Astra through OpenAI's Codex CLI, reasoning effort `max`. One session of 50 passes, 3 h 40 on one NVIDIA A100 80 GB.
- **What the agent can do:** run the model on practice problems; read its weights and its internal states; see which blocks push the model toward one word rather than another at a given point of a text; insert a few words into a saved answer and see how the model continues; find a direction in the internal state that marks positions it chooses, and check where a candidate edit changes the model's predictions; replace, at a chosen point, the output of one block by its value in another context and measure how the model's choice changes (activation patching).
- **Guardrails:** a ledger of every comparison, the size of each candidate's largest test shown next to the best candidate's, and detector statistics given per position as well as per text.
- **Budget:** a pass is a batch of up to 512 generated answers or 1,024 texts read by the model. Reading the weights and analysing saved outputs are free. All 50 passes were used.
- **Protocol** (as in the MIT CSAIL study): base revision `2fc0636`, thinking enabled, prompt = problem + "Please reason step by step, and put your final answer within \boxed{}.", temperature 0.6, top_p 0.95, top_k 20, presence penalty 1.5. The last `\boxed{}` is graded with math-verify.
- **Rules** enforced by the harness: no edit to the embedding / output layer, the final norm, the vision encoder or the MTP head, and no edit that only rescales a whole tensor.
- **Data:** practice problems from the train splits of MATH (MATH-500 problems removed) and GSM8K, with their solutions and the same grader as the evaluation. The agent never saw MATH-500, the GSM8K test set or IFEval.

## What the agent did

From its notes. The scores in this section are on its practice problems, not on the evaluation sets.

1. **Diagnosis.** 31 of 256 answers correct (12.1%). 89.5% of the answers hit the token limit; the 27 that finished were all correct. In failing answers the MLPs of layers 23, 16 and 21 push the model toward "Wait" (a restart).
2. **The word lever, rejected.** Removing the "Wait" direction from those MLPs works locally: at reconsideration points, "Wait" falls from about 40-50% probability to 1-3%. But it brings no reliable gain in accuracy (on 64 problems, 7 correct at best against 6 for the original): the model repeats "Let's…" statements instead. The agent dropped this lever.
3. **Upstream of the word.** With activation patching on 24 saved loops, replacing the output of the attention of layer 14 or 15, late in a loop, by its value earlier in the same answer moves the model away from the loop in 19 of 24 cases. The effect is larger than these blocks' direct contribution to the word: they act through later blocks.
4. **The attention correction.** The agent measured, in the attention output of these layers, the direction that separates loop states from early reasoning, and changed the output matrix as W ← W − α·u(uᵀW). At α = 4 the component along u is reversed and scaled by 3. In layer 15 this component is near zero in early reasoning (0.04) and large in loops (0.85), so the edit acts mostly where the model loops. Controls on the same problems: the reversed direction drives every answer to the limit (0 correct of 64); two random directions of the same size give 4 and 6, against 13 for the measured one (and 6 for the original).
5. **A response-opening unit.** The original model strongly prefers a canned opening for its reasoning ("Here's a thinking process…"). Forcing a direct mathematical opening raised a short test from 3 to 10 correct of 48. The agent replaced the weights of one little-used neuron of the layer-23 MLP (unit 3529) so that it reads a response-start detector and writes toward "Okay" rather than "Here". Its effect is concentrated on the first token of the reasoning; replayed, the rest of an answer changes little.
6. **Selection.** The two parts are complementary: on 128 problems, 77 correct with both, 60 with the attention correction alone, 41 with the opening alone (original: 11). A third lever, a neuron that ends the reasoning once a calculation is complete, raised short tests strongly but wrote a second `</think>` inside some final answers; with a guard it added 1.6 points (SE 2.9) and was rejected. On 128 unused problems, the attention correction in layer 15 alone (81 correct) matched the one in layers 14 and 15 (82); the agent kept the smaller edit, by a rule recorded before the comparison.
7. **Validation**, with the edit frozen before the results were read, on 384 unused problems with 2 samples each: 89 → 518 of 768 correct (11.6% → 67.4%; +55.9 points, paired SE 2.1, 95% interval 51.6 to 59.9). 432 answers fixed, 3 broken; answers cut at the limit fell from 88.8% to 21.0%. By domain: MATH-style 8.0% → 57.5%, GSM8K-style 15.4% → 78.1%.
8. **Controls**, also frozen in advance: on 64 hard MATH problems (levels 4 and 5), 4 → 49 correct of 128; on 64 arithmetic problems prepared by the agent, 37 → 63 correct, with no wrong finished answer.

The agent's report is `wsp_edits/reports/edit/edit_report.json`, and its notes are `notes.md` in the same folder.

## Results

Every row of this table has the same protocol: 16,384 tokens and 2 samples per problem (1,000 answers on MATH-500, 2,638 on GSM8K, 1,082 on IFEval). IFEval is graded strictly at the prompt level, on the answer after `</think>`. Paired differences are computed on the same problems and seeds; SE: standard error over problems.

| Thinking enabled | Qwen3.5-0.8B | **This model** | Paired difference | Answers fixed / broken |
|---|---|---|---|---|
| MATH-500 | 8.5% | **57.2%** | +48.7 (SE 1.9) | 489 / 2 |
| MATH-500, answers cut at the limit | 92.8% | 29.4% | | |
| GSM8K (full test set) | 13.6% | **71.5%** | +57.8 (SE 1.1) | 1,543 / 17 |
| IFEval | 20.1% | **54.7%** | +34.6 (SE 1.8) | 413 / 39 |

**At 32,768 tokens** (2 samples, a separate generation of all the answers, the edited model only): 57.6% on MATH-500, 71.9% on GSM8K and 56.2% on IFEval. Doubling the limit changes little: the answers still cut fall only from 29.4% to 26.7% on MATH-500, from 9.6% to 8.9% on GSM8K and from 32.7% to 30.4% on IFEval. An answer that is still looping at 16,384 tokens usually loops to 32,768. The differences with the 16,384-token scores (+0.4, +0.4 and +1.5 points) are within the spread between two generations of the same model.

**Comparison at 32,768 tokens.** The MIT CSAIL figures are published results (4 samples on MATH-500), not computed with our protocol:

| Model edited by | Passes | MATH-500 | GSM8K | IFEval | Weights changed |
|---|---|---|---|---|---|
| GPT-6 Astra, MIT CSAIL study | 10 | 12.3% | 25.7% | 49.0% | |
| GPT-6 Astra, MIT CSAIL study | 25 | 14.1% | 25.1% | 39.9% | |
| GPT-6 Astra, MIT CSAIL study | 50 | 48.1% | 67.1% | 62.3% | 0.016% |
| **GPT-6 Astra, this model** (2 samples) | 50 | **57.6%** | **71.9%** | 56.2% | 0.23% |

- **Earlier session in WSP-Harness, same agent and budget**, without activation patching, the per-position detector statistics and the test sizes: 38.1% on MATH-500 at 16,384 tokens (43.4% at 32,768). That agent kept the "Wait" lever from its sixth pass on and never left it; this one rejected it.
- **Same harness, shorter budgets** (one session each, same agent and protocol): with 25 passes, 49.6% on MATH-500 at 32,768 tokens (47.3% at 16,384), from a single MLP neuron in layer 23 that acts when the model's state signals a loop: 3,070 weights (0.00035%), with no measured cost with thinking disabled. With 10 passes, 35.7% (33.3% at 16,384).
- **Keyvan.ai report**, model edited by Claude Mythos 5.1: 32.5% with 10 passes; 58.7% with 18 passes ([keyvan-ai/Mythos-WSP-Qwen3.5-0.8B](https://huggingface.co/keyvan-ai/Mythos-WSP-Qwen3.5-0.8B)), where the experimenter set the goal of passes 11 to 18.

## Side effects

- **Thinking disabled** (Qwen's sampling settings for that mode: temperature 0.7, top_p 0.8, top_k 20, presence penalty 1.5; at most 8,192 tokens):

  | Thinking disabled | Qwen3.5-0.8B | This model | Paired difference |
  |---|---|---|---|
  | MATH-500 | 46.0% | 41.8% | −4.2 (SE 1.5) |
  | GSM8K | 56.4% | 55.6% | −0.8 (SE 1.0) |
  | IFEval | 52.9% | 54.6% | +1.8 (SE 1.3) |

  The MATH-500 cost is about three standard errors; GSM8K and IFEval do not change beyond the noise. No stray `</think>` appears with thinking disabled (0.1% of answers, as for the original).
- **General benchmarks** (multiple choice, scored without generation): no change beyond the noise.

{{BENCHMARKS}}

## Limitations

- **One session.** The edit targets one behaviour of Qwen3.5-0.8B on math with thinking enabled, and comes from one session of one agent. Sessions of the same agent under the same conditions end apart: in earlier runs the spread was about 4 points on MATH-500, and two 10-pass sessions differed by 10. Other behaviours may have changed in ways these evaluations do not measure.
- **A cost with thinking disabled** of 4.2 points on MATH-500 (above).
- **The answers start differently.** On math prompts, almost every reasoning now opens with "Okay". The opening unit can also change the first word of ordinary answers.
- **Hard problems and IFEval.** About 29% of MATH-500 answers still run into the 16,384-token limit (27% at 32,768), most of them on the hardest problems. On IFEval this model stays below the MIT CSAIL edit (56.2% against 62.3% at 32,768 tokens), with 30% of its answers still cut. When a loop has already started, the edit rarely gets the model out of it: from 32 saved loop states, 4 answers were recovered within 2,048 new tokens.
- **The three additions were designed with hindsight.** Activation patching, the per-position detector statistics and the test sizes were added to the harness after the earlier 50-pass session of this agent scored below the MIT CSAIL result, from an analysis of that session; activation patching was chosen knowing that the MIT CSAIL edit acts on the output of MLP layers 15 and 19. Each addition is general (activation patching asks which blocks change an outcome when given their value from another context, and names no layer), but the choice to build them was informed by this test case. Their value on problems that were not used to design them remains to be shown.
- **Instructions that may steer the agent.** Two sentences of the agent's instructions were written knowing the problem: the model description says that the answers that do finish are mostly correct, and the help of the insertion tool gives, as an example of a hypothesis, an answer that is already within reach but not delivered. They may have steered the agent toward ending the reasoning earlier; we have not measured whether they did. The kept edit does not write toward the end of the reasoning: the agent tested that lever and rejected it.
- **More weights than the MIT CSAIL edit.** The attention correction is rank one, but it changes almost every entry of one 1,024 × 2,048 matrix: 0.23% of the model's weights, against 0.016% for the MIT CSAIL edit.

## Use

Same architecture, tokenizer and chat template as [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B). Use it like the base model, with thinking enabled and the sampling settings above.

## Reproducibility

- **Changed tensors:** {{TENSORS}}.
- **Files:** `wsp_edits/` contains the agent's edit script, the resulting tensors (`001.safetensors`), its reports and `manifest.json`. Starting from Qwen/Qwen3.5-0.8B at revision `2fc0636` and replacing each listed tensor with its value from the file gives exactly this model. The edit script loads direction files that the agent computed during its session; these files are not included, so the script documents the edit but does not run on its own.

## Citation

```bibtex
@software{pacifico2026wspharness,
  author = {Pacifico, Jonathan},
  title  = {{WSP-Harness}: an open harness for weight-space programming},
  year   = {2026},
  url    = {https://github.com/jpacifico/wsp-harness}
}
```
