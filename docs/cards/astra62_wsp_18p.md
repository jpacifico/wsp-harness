📝 [Article: Fanning the Sparks of Weight-Space Programming](https://huggingface.co/blog/jpacifico/fanning-the-sparks-of-weight-space-programming) | 💻 [Code: WSP-Harness](https://github.com/jpacifico/wsp-harness)

This model is the result of an experiment run with **[WSP-Harness](https://github.com/jpacifico/wsp-harness)**, an open harness in which an AI agent edits the weights of a language model directly, without gradient descent or fine-tuning (*weight-space programming*). In this experiment the agent, GPT-6.2 Astra, edited [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) with a budget of 18 passes. With thinking enabled, the original model runs into the token limit on most math problems; after the edits, most answers finish.

| Thinking enabled | Qwen3.5-0.8B | This model |
|---|---|---|
| **MATH-500** | 8.5% | **51.1%** |
| **GSM8K** | 13.6% | **67.4%** |

> **Research artifact.** This model is published to document the experiment. It is not a math model to use as such. With thinking enabled it scores above the unmodified Qwen3.5-0.8B with thinking disabled (51.1% against 46.0% on MATH-500; paired difference +5.1, SE 1.6). With thinking disabled, however, it is much worse than the unmodified model (32.5% against 46.0%).

**Weight-space programming.** A language model is usually changed by training it on data. Weight-space programming changes it another way: an AI agent reads the network (its weights and its internal states while it runs), forms a hypothesis about what causes a behaviour, and writes new weights directly, computed from what it measured. There is no loss, no gradient and no optimizer: the weights are not fitted to examples. The agent does use practice problems, to observe the model, to measure directions in its internal states (means and covariances) and to test its edits. Each change comes with a stated mechanism ("this neuron pushes toward the end of the reasoning when a calculation is re-opened"), which can then be tested. The idea and its first test case come from the MIT CSAIL study [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/).

**WSP-Harness** is the subject of the study, and this model is one of its results. The harness gives the agent a model, a target behaviour and practice data, and a fixed budget of passes, a pass being one batch of model runs. It also gives tools to look inside the model and to test ideas before changing any weight. It enforces the rules (which weights may not be touched) and evaluates the result afterwards on data the agent never saw, with side-effect checks. Its purpose is to study how agents can carry out applied interpretability, and under which conditions they succeed.

**This model** is the best result of an agent session in that study so far on MIT CSAIL's test case, Qwen3.5-0.8B on competition math: an agent with a fixed budget of passes, no knowledge of other edits of this model, and an evaluation it never sees. It is published as evidence of what an agent can do under these conditions, with its edits, its reports and its limits, not as a model to use.

## The experiment

Qwen3.5-0.8B with thinking enabled fails most competition math problems, mostly for one reason: its reasoning goes round in circles, re-checking the same steps until the token limit. The answers that do finish are almost always correct (on MATH-500, 72 of its 1,000 answers finish, and all 72 are correct). In MIT CSAIL's test case, an agent must fix this behaviour by editing the weights directly, with a fixed budget of passes and no training.

This model was edited under that setup in WSP-Harness, in two sessions of the same agent:

- **Agent:** GPT-6.2 Astra through OpenAI's Codex CLI, reasoning effort `max`.
- **What the agent can do:** run the model on practice problems, read its weights and its internal states, see which layers push the model toward one word rather than another at a given point of a text, and insert a few words into a saved answer to see how the model continues from there.
- **Session 1:** 10 passes, 1 h 43.
- **Session 2:** 8 more passes (18 in all), 1 h 03, starting from the weights of session 1. The agent was asked to improve the model further; the experimenter did not say what to change or how. Three things were added to the harness for this session:
  - a tool that finds, in the model's internal state, a direction that marks positions the agent chooses in texts. It also returns ready-made input weights for one MLP neuron that reads this direction against a threshold, and the instructions describe that form of edit (see Limitations);
  - a tool that checks, without generating, at which positions of given texts a candidate edit changes the model's predictions;
  - when several candidates are compared on the same problems, an indication of whether these problems can tell them apart.
- **Budget:** a pass is a batch of up to 512 generated answers or 1,024 texts read by the model. Reading the weights and analysing saved outputs are free.
- **Protocol** (as in the MIT CSAIL study): base revision `2fc0636`, thinking enabled, prompt = problem + "Please reason step by step, and put your final answer within \boxed{}.", temperature 0.6, top_p 0.95, top_k 20, presence penalty 1.5. The last `\boxed{}` is graded with math-verify.
- **Rules** enforced by the harness: no edit to the embedding / output layer, the final norm, the vision encoder or the MTP head, and no edit that only rescales a whole tensor.
- **Reduced cost:** answers of at most 16,384 tokens and MATH-500 with 2 samples per problem. The published studies use 32,768 tokens and 4 samples; this model was also evaluated at 32,768 tokens (below).
- **Data:** practice problems from the train splits of MATH (MATH-500 problems removed) and GSM8K, with their solutions and the same grader as the evaluation. The agent never saw MATH-500, the GSM8K test set or IFEval.

## What the agent did

From its notes. The scores in this section are on its practice problems, not on the evaluation sets.

**Session 1 (10 passes): one edit to four MLP output matrices.**

1. **Diagnosis.** 10 of 128 problems correct. The 8 answers that finished were all correct; the other 120 hit the token limit, most of them while repeating lines.
2. **Experiments without editing.** In 64 saved answers, late in the reasoning, the agent inserted the marker that ends the reasoning (`</think>`) and let the model continue: 26 were then correct, against 7 when the model continued on its own (19 fixed, none broken).
3. **Where the loops come from.** In failing answers, the MLPs of layers 23, 16 and 21 push the model toward "Wait" (a restart) rather than the word it would otherwise write. A direction in the output of the layer-22 MLP marks repeated lines.
4. **The edit**, in the output matrices (`down_proj`) of the MLPs of layers 16, 21, 22 and 23. It has three parts. In layers 16, 21 and 23, what the MLP writes along the two "Wait" token directions is reduced by 55%. In layer 22, the MLP also writes toward the `</think>` token, in proportion to the repeated-line reading. In layer 23, two additions favour "Okay" at the opening of the reasoning and "Therefore" at the opening of the final answer.
5. **Validation**, frozen before testing, on 320 unused problems with 2 samples each: 65 → 342 of 640 correct (+43.3 points, paired SE 2.4; 285 answers fixed, 8 broken).

**Session 2 (8 passes): the weights of one neuron replaced.**

1. **Experiments without editing.** On 48 answers of the session-1 model that were cut at the limit, inserting `</think>` at a point where the model re-opens a calculation gave 18 correct answers, against 7 when the model continued on its own.
2. **A detector.** In saved answers, the agent marked three kinds of positions: where a correct answer actually ended its reasoning, where the model starts again after having written the right result (known from the practice problems' reference answers), and where it repeats a line or a sentence. With the detection tool, it found a direction in the model's internal state, at the input of the layer-23 MLP, that separates these positions from the others (AUC 0.98 on held-out texts).
3. **The edit** replaces the weights of one neuron of the layer-23 MLP: unit 2725, taken from the tool's list of the neurons that contribute least to that MLP's output. The neuron's function is unchanged; what changes is what it reads and what it writes:
   - its `gate_proj` row reads the detector against a high threshold (on held-out texts, exceeded at 52% of the marked positions and 0.4% of the others). These are the ready-made weights returned by the tool;
   - its `up_proj` row carries a guard built by the agent from a second detector, which cancels the write at the opening of the reasoning;
   - its `down_proj` column writes toward the `</think>` token, the same direction as in session 1, at a strength of 0.22 chosen by the agent.

   In all, 3,070 weights differ from the session-1 model.
4. **Selection.** Four variants were compared on 102 new problems. The agent kept the one with the highest score, which was also the simplest: 57 correct against 50 for the session-1 model (13 fixed, 6 broken).
5. **Validation**, frozen, on 384 unused problems (512 answers): 275 → 310 correct (+6.8 points, paired SE 1.9). Most of the gain was on GSM8K-style problems.

The agent's reports are in `wsp_edits/reports/edit/`: `edit_report_after_10_runs.json` for session 1 and `edit_report.json` for session 2. Its notes for both sessions are in `notes.md`, in the same folder.

## Results

Every row of this table has the same protocol: 16,384 tokens and 2 samples per problem (1,000 answers on MATH-500, 2,638 on GSM8K, 1,082 on IFEval). IFEval is graded strictly at the prompt level, on the answer after `</think>`.

| Thinking enabled | Original | After session 1 (10 passes) | **This model (18 passes)** |
|---|---|---|---|
| MATH-500 | 8.5% | 47.4% | **51.1%** |
| MATH-500, answers cut at the limit | 92.8% | 28.8% | 15.4% |
| GSM8K (full test set) | 13.6% | 60.1% | **67.4%** |
| IFEval | 20.1% | 54.5% | **54.6%** |

Standard errors over problems, for the two edited models: about 2.0 points on MATH-500, 1.1 on GSM8K and 1.8 on IFEval. Paired by problem, session 2 adds +3.7 points on MATH-500 (SE 1.4) and +7.3 on GSM8K (SE 1.0) to session 1, and leaves IFEval unchanged (+0.1, SE 1.6).

**At 32,768 tokens** (2 samples): 50.2% on MATH-500, against 48.2% after session 1. This is a separate generation of all the answers, not a continuation of the first one. From the spread between samples of the same problem, the difference between two such generations of one model has a standard deviation of about 1.5 points: 51.1% and 50.2% are two measurements of the same level. The extra length adds nothing: only 2 of the 1,000 answers finish between 16,384 and 32,768 tokens, neither is correct, and 17.0% are still cut at 32,768.

**Published results** (32,768 tokens, 4 samples), not computed with our protocol:

- MIT CSAIL study, model edited by GPT-6 Astra: 12.3% with 10 passes, 14.1% with 25, 48.1% with 50.
- Keyvan.ai report, model edited by Claude Mythos 5.1: 32.5% with 10 passes. With 18 passes it reached 58.7% ([keyvan-ai/Mythos-WSP-Qwen3.5-0.8B](https://huggingface.co/keyvan-ai/Mythos-WSP-Qwen3.5-0.8B); 58.3% under our protocol), but there the experimenter set the goal of passes 11 to 18. In the sessions of this model the experimenter set no such goal; the Limitations say what the instructions and the tools may nevertheless have suggested.

**A neuron built outside the protocol.** Before session 2, this form of edit was tested outside any agent session. A Claude Code agent (Anthropic), the coding assistant used to develop the harness, wrote two versions of the weights of one such neuron after studying Keyvan.ai's published edit (the first with Claude Fable 5.2, the second with Claude Opus 5.5), and added each to an earlier 10-pass edit made by GPT-6 Astra. Under the protocol of the table, that model went from 39.3% to 53.0% with the first version and to 56.5% with the second. These scores are higher than this model's, but they are not comparable with an agent session: the assistant knew a published solution and the results of the earlier sessions, and had no budget of passes. This test is why this form of edit was then described to the agent.

## Side effects

- **Thinking disabled** (Qwen's sampling settings for that mode: temperature 0.7, top_p 0.8, top_k 20, presence penalty 1.5; at most 8,192 tokens): this model scores 32.5% on MATH-500, against 46.0% for the original (paired −13.5, SE 1.9); 35.9% on GSM8K, against 56.4% (−20.5, SE 1.2); and 49.9% on IFEval, against 52.9% (−3.0, SE 1.5). This cost comes from session 1 (31.9%, 35.2% and 49.1% after it). Session 2 did not change it measurably (paired +0.6 on MATH-500, SE 1.3; +0.6 on GSM8K, SE 0.7; +0.8 on IFEval, SE 1.1).
- **A stray `</think>` with thinking disabled:** 21% of this model's MATH-500 answers, and 9% of its GSM8K and IFEval answers, contain a `</think>` marker, against almost none for the original. This was already the case after session 1.
- **General benchmarks** (multiple choice, scored without generation): no change beyond the noise.

{{BENCHMARKS}}

## Limitations

- **One model, one task, one pair of sessions.** The edits target one behaviour of Qwen3.5-0.8B on math with thinking enabled. Other behaviours may have changed in ways these evaluations do not measure. Different sessions of the same agent can end far apart: in earlier runs, two 10-pass sessions differed by about 10 points.
- **A large cost with thinking disabled** (above).
- **Answers still cut at the limit.** About 15% of MATH-500 answers and 18% of IFEval answers still run into the limit. Session 2 did not reduce the IFEval figure (17.7% before and after).
- **The form of the session-2 edit comes from the harness.** The instructions of session 2 describe how to make one MLP neuron read a direction against a threshold and write another direction, with an example on another problem, and the detection tool returns ready-made input weights and a list of little-used neurons. This form was designed after studying Keyvan.ai's published edit, which ends the reasoning with neurons of this kind in the same layer, and after the test outside the protocol reported in the Results. The agent chose what to detect, what to write, how strongly, and the guard; it did not invent the form. What it wrote, the `</think>` direction, was already in its session-1 edit.
- **Instructions that may steer the agent.** Two sentences of the agent's instructions were written by us knowing the problem. The model description says that the answers that do finish are mostly correct. The help of the insertion tool gives, as an example of a hypothesis, an answer that is already within reach but not delivered, and lists the text that ends a reasoning block among the typical insertions. These sentences may have steered the agent toward ending the reasoning earlier; we have not measured whether they did. The lever of both sessions, ending the reasoning and delivering the answer, should not be presented as found by the agent alone.
- **Where the neuron acts is inferred from scores, not measured.** Session 2 changes the math scores and leaves IFEval and the scores with thinking disabled unchanged within the noise, which still allows effects of a few points. The agent checked at which positions an edit changes the predictions only once, on an earlier candidate with two neurons, not on the kept edit.

## Use

Same architecture, tokenizer and chat template as [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B). Use it like the base model, with thinking enabled and the sampling settings above.

## Reproducibility

- **Changed tensors:** {{TENSORS}}.
- **Files:** `wsp_edits/` contains the agent's two edit scripts, the resulting tensors (`001.safetensors` for session 1, `002.safetensors` for session 2), its reports and `manifest.json`. Starting from Qwen/Qwen3.5-0.8B at revision `2fc0636` and replacing, in order, each listed tensor with its value from the matching file gives exactly this model. The two edit scripts load direction files that the agent computed during its sessions; these files are not included, so the scripts document the edits but do not run on their own.

## Citation

```bibtex
@software{pacifico2026wspharness,
  author = {Pacifico, Jonathan},
  title  = {{WSP-Harness}: an open harness for weight-space programming},
  year   = {2026},
  url    = {https://github.com/jpacifico/wsp-harness}
}
```
