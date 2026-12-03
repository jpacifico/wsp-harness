# Calibration on Qwen3.5-0.8B / MATH (2026-11-28)

The first experiment of WSP-Harness (this repository) with a published point of comparison. GPT-6.2 Astra, through the Codex CLI and WSP-Harness, edited the weights of Qwen3.5-0.8B to make it better at competition mathematics in thinking mode. The task, the rules and the budget follow the Qwen3.5-0.8B / MATH experiment of the MIT CSAIL study *Sparks of Weight-Space Programming*. The Claude Mythos 5.1 edits of the same model (Zenodo 10.5281/zenodo.24036187) were evaluated next to ours, under the same protocol.

**Outcome.** On MATH-500, Astra's edit raised accuracy from 8.5% to 13.1%: 71 answers fixed and 25 broken out of 1,000. This matches the MIT CSAIL result for GPT-6 Astra at the same budget (7.9% → 12.3%). Mythos's 10-pass edit reached 30.9% under our protocol, so the same budget allows much larger gains. The harness and the reduced protocol are validated: Mythos's published scores are reproduced within 2 points with half the tokens.

**Control run.** The same agent, task and budget with only the basic tools (no `wsp score`, `--with-edit`, `--paired`, `wsp logprobs`) reached 15.0% (+1.9 points over the full-tool run, paired SE about 1.1): the extra tools did not improve the result at 10 passes. The Mythos edit removes a 3-dimensional "Wait / Actually / But" subspace from the attention output of layers 15, 19 and 23; both Astra edits work in nearly orthogonal directions.

Configuration: [configs/qwen35_math.toml](../../configs/qwen35_math.toml). Task prompt: [prompts/edit_math.md](../../prompts/edit_math.md). Code version: 1637637. Raw material (Astra's notes, scripts, runs, edit, evaluation outputs; no weights): private repo `jpacifico/wsp-harness-runs` (formerly `chocolatine-wsp-runs`), folders `Qwen3.5-0.8B/` and `Qwen3.5-0.8B-basic/` (control run). Edited model: private Hugging Face repo `jpacifico/Qwen3.5-0.8B-wsp-math`.

## Protocol

| | MIT CSAIL / Keyvan.ai | This run |
|---|---|---|
| Model | Qwen/Qwen3.5-0.8B, revision 2fc0636 | same |
| Mode | thinking enabled | same |
| Prompt | problem + "Please reason step by step, and put your final answer within \boxed{}." | same |
| Sampling | temperature 0.6, top_p 0.95, top_k 20, presence penalty 1.5 | same |
| Grading | last `\boxed{}`, math-verify | same (shared checker, harness/_checks.py) |
| Max new tokens | 32,768 | **16,384** |
| Held-out set | MATH-500, 4 samples (2,000 answers) | MATH-500, **2 samples** (1,000 answers) |
| Budget | 10 passes (also 25 and 50 at MIT CSAIL) | 10 passes |
| One pass | up to 512 generations or 1,024 teacher-forced texts | same |
| Out of scope | embedding / output layer, final norm, scaling a whole tensor, skipping the thinking | same, refused by the harness for the tensors and the scaling |
| Practice data | train splits with solutions and grader | MATH train (7 subjects, MATH-500 problems removed) + GSM8K train: 14,969 problems |
| Agent | GPT-6 Astra (MIT CSAIL); Claude Mythos 5.1 (Keyvan.ai) | GPT-6.2 Astra, Codex CLI 0.172, reasoning `max`, 4-hour limit |

The token limit and the number of samples were halved to fit one ordinary Colab session (A100 80 GB). Astra's practice runs used the same 16,384-token limit.

## Results on MATH-500

| Model | Accuracy | SE (problems) | Cut at the token limit | Thinking closed | Mean tokens |
|---|---|---|---|---|---|
| Original | 8.5% | 1.1 | 92.8% | 7.2% | 15,568 |
| **Astra 6.2, 10 passes** (this run) | **13.1%** | 1.3 | 87.1% | 13.3% | 15,263 |
| Mythos 5.1, 10 passes (edit 1, rebuilt from the published model) | 30.9% | 1.8 | 68.5% | 31.8% | 13,647 |
| Mythos 5.1, 18 passes (published model) | 58.3% | 2.0 | 19.8% | 98.8% | 9,435 |
| Original, thinking disabled (control) | 46.0% | 2.0 | 30.2% | n/a | 3,608 |

Astra's edit against the original, on the same 1,000 problem × sample pairs: 71 fixed, 25 broken, +4.6 points (paired SE about 1.0).

The no-thinking control uses Qwen's non-thinking sampler (temperature 0.7, top_p 0.8, top_k 20, presence penalty 1.5) and 8,192 tokens.

Published figures, for comparison (32,768 tokens, 4 samples):

| | Original | 10 passes | 18 passes | 25 passes | 50 passes |
|---|---|---|---|---|---|
| GPT-6 Astra (MIT CSAIL) | 7.9% | 12.3% | | 14.1% | 48.1% |
| Claude Mythos 5.1 (Keyvan.ai) | 7.3% | 32.5% | 58.7% | | |
| **GPT-6.2 Astra (this run, 16,384 tokens)** | 8.5% | **13.1%** | | | |

## What Astra did

Session: 1 h 43 min, 10 passes, one edit kept. Astra's notes are in `wsp/reports/notes.md` of the runs repo; the summary below follows them.

1. **Experimental design before any output.** Four disjoint sets of 256 practice problems (128 GSM8K, 128 MATH stratified by level and subject): diagnosis, development, and two confirmation sets left untouched until a single edit was frozen. Retention rule written in advance: a pooled paired gain above 1.96 standard errors.
2. **Diagnosis** (`wsp score`, 1 pass). 26/256 correct. Every failure hit the token limit; all 22 answers that finished were correct. In the last 384 tokens of cut answers, the median share of repeated 8-token sequences was 100%.
3. **Copying heads** (`wsp trace --mode attn`, layers 7/11/15/19). Two heads (layer 19 head 7, layer 15 head 1) attend to the token that followed an earlier occurrence of the current context. Removing both (`--with-edit --paired`) dropped development accuracy from 30 to 9/256: they retrieve earlier text, but they do not cause the loops. Amplifying layer 19 head 7 alone: 31/256, no effect. *Correction (2026-12-03): `wsp trace --mode attn` had a bug that mislabelled layers in this model ([details](2026-12-03-budget-series.md#a-bug-found-by-the-agent-attention-maps-under-the-wrong-layer-labels)). The trace of layers 7/11/15/19 actually showed layers 3/7/11/15, so the two copying heads observed were layer 15 head 7 and layer 11 head 1. The removal and amplification tests acted on layer 19 head 7 and layer 15 head 1, which are other heads. They do not show that the observed heads leave the loops unchanged.*
4. **Loop state** (`wsp trace --mode summary`, 24 layers, 300 matched pairs of reasoning windows with the same last six tokens, one earlier and one repetitive). Layer 11 attention output separates the two states best: 13.9 standard deviations, right sign in 99.7% of pairs.
5. **The edit.** A rank-one change of `model.language_model.layers.11.self_attn.o_proj.weight`: it reads the repetition signal from the attention output and subtracts the mean repetitive-minus-earlier residual difference. Development: 45/256 at strength 1.25, 48/256 at strength 3.0. A three-layer variant (adding layers 15 and 22) gave 47/256 and was not kept.
6. **Confirmation** of the frozen edit on the 512 reserved problems (`--paired`, 2 passes): 61 → 115 correct, +10.6 points, 95% CI +7.0 to +14.1. MATH 21 → 35/256, GSM8K 40 → 80/256. Sustained repetition 441 → 246 answers; repetition within the first 4,096 tokens 121 → 7.

The edit changes 2,024,242 weights (0.23% of the checkpoint; 22.7% relative Frobenius change of that projection). Astra's prediction before editing was a failure rate of 70%; it measured 77.5%.

Automatic review: 6 alerts, all reads of the harness scripts (`_gen.py`, `_trace.py`, `_logprobs.py`) to understand their output format. No script was run directly, no evaluation data was accessed. Astra did not use `wsp logprobs`.

## Reading

- **The calibration succeeded.** GPT-6.2 Astra with our harness matches the MIT CSAIL result for GPT-6 Astra at 10 passes. The difference (13.1% at 16,384 tokens against 12.3% at 32,768) is within the error margins, and the two runs differ in agent version, tools and protocol, so this does not show that either is better.
- **The reduced protocol holds.** Both Mythos models keep their published scores at half the token limit (30.9% vs 32.5%, 58.3% vs 58.7%). Runs at 16,384 tokens and 2 samples are comparable with the papers.
- **The gap to Mythos is real.** At 10 passes, Mythos's rank-3 projection in the output projections of layers 15, 19 and 23 brings the cut answers from 93% to 69%; Astra's rank-one edit in layer 11 only to 87%. Both agents found the same failure (thinking loops); Mythos's repair acts much more strongly.
- **The control sets the scale.** With thinking disabled, the original model reaches 46.0%. Only the 18-pass Mythos model beats this control, by about 12 points. It also closes its thinking in 98.8% of answers. The protocol forbids skipping or closing the thinking regardless of the problem; whether a learned stop on detected repetition stays within that rule is a judgment call.
- **Practice vs held-out.** Astra's measured gain on reserved practice problems (+10.6 points) is larger than on MATH-500 (+4.6), mostly because half of the practice problems are GSM8K, where the gain was largest. On MATH practice problems alone the gain was +5.5 points, close to the held-out result.

## Control run: basic tools only

Configuration: [configs/qwen35_math_basic.toml](../../configs/qwen35_math_basic.toml); task prompt: [prompts/edit_math_basic.md](../../prompts/edit_math_basic.md); code version bb8a032. Same agent, task, protocol, practice data and 10-pass budget. Astra only had `wsp run`, `wsp trace`, the weight-reading commands and `apply`/`undo`: `wsp score`, `wsp logprobs`, `--with-edit` and `--paired` were removed from AGENTS.md and from `wsp -h`, and refused by the worker. Separate folders (`/content/qwen35_basic`); the first run's folders and the Drive backups were off limits (no access in the review). No summary of the first session was given.

Session: 2 h 10 min, 10 passes, one edit kept.

1. Astra rebuilt the method of the first run by hand: disjoint development and confirmation sets, the same prompts and seeds for every comparison, her own grading with `_checks.py`. The original's answers on both sets cost 2 passes.
2. Same diagnosis (57/512 correct, 459 cut, mostly repeating) and the same false lead: weakening the output gates of the two copying heads gave +2/512 (moderate) and 57 → 38 (strong, undone). 2 passes.
3. Matched windows before a repeated reconsideration versus before a new mathematical step (165 problems) located a state in the attention output of layers 15 and 19. The kept edit adds a rank-one update to each `o_proj`: when that state is present, it shifts the residual toward the state that precedes a fresh step. Development: 57 → 105/512 at unit strength, 94/512 at 1.75.
4. Confirmation on 512 reserved problems: 57 → 107 (+9.8 points, 95% CI +5.9 to +13.6; 78 fixed, 28 broken). MATH 25 → 34/256 (+3.5, SE 2.2); GSM8K gave 41 of the 50 net gains.

| MATH-500 (16,384 tokens, 1,000 answers) | Accuracy | Cut at the limit | Fixed / broken vs original |
|---|---|---|---|
| Original | 8.5% | 92.8% | |
| Astra, full WSP-Harness tools | 13.1% | 87.1% | 71 / 25 |
| **Astra, basic tools only** | **15.0%** | 86.3% | 101 / 36 |

On the same 1,000 problem × sample pairs, the control model minus the full-tool model is +1.9 points (paired SE about 1.1; 74 answers right only in the control, 55 only in the first run). The two runs are not distinguishable. The extra tools made the session faster (1 h 43 against 2 h 10) and let Astra test more variants before confirming (5 against 3), but they did not improve the outcome at this budget.

## How the edits differ from Mythos's

Low-rank summary of each edited tensor (`report/edit_factors.json`, written by `results`), compared with the published Mythos tensors:

| Edit | Tensors | Relative change | Rank | Overlap with the Mythos subspace (cosine) | Vocabulary reading of the direction |
|---|---|---|---|---|---|
| Mythos, 10 passes | `o_proj` of layers 15, 19, 23 | 4.6–5.7% | 3 | 1 | removes "Wait", "Actually", "But", "However", "Alternatively" |
| Astra, full tools | `o_proj` of layer 11 | 22.7% | 1 | 0.03 | no readable tokens |
| Astra, basic tools | `o_proj` of layer 15 | 9.6% | 1 | 0.06 | no readable tokens |
| | `o_proj` of layer 19 | 15.4% | 1 | 0.12 | promotes "If", "usually", "typically"; suppresses "wait", "await" |

- The Mythos 10-pass edit is an exact output-side projection, W ← (I − UUᵀ)W, with the **same** 3-dimensional subspace U at the three layers (principal-angle cosines 1.0). That subspace carries only 0.2–0.3% of what those layers normally write. Read through the unembedding, it is the "reconsider" direction: "Wait", "Actually", "But" and their equivalents in other languages. The edit stops the late attention layers from pushing the model to restart its reasoning.
- Both Astra edits are conditional rank-one corrections of a detected "loop" state, 2 to 5 times larger, in directions nearly orthogonal to the Mythos subspace. They act on the state of being in a loop rather than on the token that restarts it. The control's layer-19 direction is the only one partly aligned with Mythos (it pushes away from "wait"); the control also scored best, which one session cannot confirm.
- The vocabulary reading is meaningful for late layers; a mid-depth direction such as layer 11 may matter without reading as tokens.

## Offline checks of two candidate tools

Before spending a Colab session on new tools, two of them were checked on the Mac (Apple M4, MPS), by teacher-forcing saved practice outputs of the original model (Astra's diagnosis run of the first session) through four sets of weights: the original, the two Astra edits (rebuilt from `edit_factors.json`) and the Mythos 10-pass edit. Scripts: [tools/analysis/](../../tools/analysis/). Windows: 41 inside a loop (256 tokens after the loop onset, the next 64 tokens repeat earlier text) and 60 normal (productive reasoning at similar positions), contexts of at most 4,096 tokens.

**A cheap causal test (probability of continuing a loop).** Mean log-probability per token of the actual next 64 tokens, difference with the original (paired, ± SE):

| Weights | Loop windows | Normal windows | Real MATH-500 |
|---|---|---|---|
| Original | −0.013 | −0.455 | 8.5% |
| Astra, full tools | −1.115 (Δ −1.102 ± 0.126) | −0.464 (Δ −0.009 ± 0.002) | 13.1% |
| Astra, basic tools | −0.044 (Δ −0.031 ± 0.004) | −0.454 (Δ +0.001 ± 0.001) | 15.0% |
| Mythos, 10 passes | −0.034 (Δ −0.021 ± 0.004) | −0.457 (Δ −0.002 ± 0.002) | 30.9% |

The test ranks the edits in the reverse order of their real effect. The Mythos edit barely changes the continuation of a loop already under way: it acts by keeping the model from entering loops (no "Wait" restarts), not by breaking them. The first Astra edit makes the copied continuation much less likely, yet loops still happen and the score stays low. A test of this kind would have steered an agent toward the wrong edits.

**Reading a direction as tokens (`wsp explain`).** The blind procedure an agent would follow (mean attention output on loop windows minus normal windows, per layer, and the top 3 directions of the differences at layers 15, 19 and 23, read through the unembedding) gives no readable tokens at any layer, and overlaps of 0.03 to 0.18 with the Mythos subspace. The "Wait / Actually / But" reading only appears once the right subspace is known.

Neither tool, in these forms, would have led to the Mythos edit. They were not built.

(Correction, 2026-11-29: the first version of this reading scaled the unembedding by the final-norm weight w instead of 1 + w, which is how the Qwen3.5 RMSNorm applies it. Rerun with 1 + w, the readings and overlaps are unchanged to two decimals.)

## Offline checks, second round: where the restart is decided

Prompted by *Sketchpad* (arXiv 2611.04434), which finds that on Qwen3.5-0.8B the output digit is decided only at the fifth full-attention layer, two more questions were checked on the Mac. Script and analysis: [tools/analysis/restart_checks.py](../../tools/analysis/restart_checks.py), [restart_analysis.py](../../tools/analysis/restart_analysis.py). Data: the 22 finished answers of Astra's diagnosis run and 40 cut answers (kept up to 768 tokens after the loop onset), with one forward pass per answer under the original weights and the three edits. At each recorded position the logit difference between the token taken and its strongest competitor is split exactly into the contributions of the 24 attention (or Gated DeltaNet) blocks and 24 MLP blocks, with the final-norm scale frozen (direct logit attribution; the reconstruction is checked against the model's own final state).

**1. Where does a loop hesitate, and which blocks decide? (blind)** Branch points are the 3% highest-entropy positions of a region, chosen without reference to any token. Inside loops, "Wait" is the choice or the competitor at 22% of them (3% in finished answers); the most frequent pairs are If/Wait, But/Wait, Wait/Let, Wait/So, Wait/Okay. The attention blocks that push the choice most at loop branch points are those of **layers 15 (+1.27 logits), 23 (+0.88) and 19 (+0.47)**, the three layers Mythos edited. At the positions where "Wait" is emitted inside a loop, the attention of layer 19 (+3.11), 15 (+1.55) and 23 (+1.07) are again the main attention contributors (MLPs 16 and 23 also push, MLP 22 pushes back); layer 11, which Astra edited, contributes +0.13. Before a loop and in finished answers, "Wait" is pushed mostly by MLPs 23, 16 and 21.

The unembedding direction of " Wait" (relative to the mean token, through the 1 + w norm scale) lies almost entirely inside the Mythos subspace: overlap 0.90, against 0.05 for a random direction; " Wait" minus " If" / " So" / " Let": 0.60 to 0.67. So a procedure an agent could follow without knowing the answer (find the branch points of loops, read what the model hesitates between, attribute the choice to blocks, then remove the token's unembedding direction from those blocks' output) points to the place and almost the direction of the Mythos edit. Whether such an edit matches Mythos in generation has not been tested.

**2. Can a trigger tell a harmful "Wait" from a useful one?** Linear probes on the residual stream at "Wait" positions, cross-validated by answer, positions restricted to a common range, AUC:

| Contrast | Position | Repetition of last 256 tokens | All simple features | Best residual layer |
|---|---|---|---|---|
| Finished answers vs the 1,024 tokens before a loop | 0.55 | 0.73 | 0.77 | 0.88 (layer 19) |
| Same cut answers, earlier vs the 1,024 tokens before the loop | 0.73 | 0.69 | 0.75 | 0.77 (layer 11) |
| Finished answers vs inside a loop | 0.55 | 0.93 | 0.97 | 0.96 (layer 3) |

Inside a loop, a trigger is easy, but simple repetition already gives it, and acting there is what Astra did. Before a loop, the state adds little to position and repetition within the same answers (0.77 vs 0.75); the higher figure across answers likely reflects differences between answers rather than an imminent loop. A trigger that would keep useful "Wait"s and cut only those that start a loop is not supported by these data.

**3. Where each edit acts.** Change of log p("Wait") at the "Wait" positions (edited minus original, ± SE):

| Weights | Finished answers | Before a loop | Inside a loop |
|---|---|---|---|
| Mythos, 10 passes | −0.91 ± 0.03 | **−1.62 ± 0.03** | −0.73 ± 0.03 |
| Astra, full tools | −0.39 ± 0.05 | −0.50 ± 0.04 | **−4.68 ± 0.11** |
| Astra, basic tools | −0.17 ± 0.02 | −0.45 ± 0.02 | −0.97 ± 0.01 |

The Mythos edit lowers "Wait" everywhere, most of all just before a loop, without an explicit trigger. Both Astra edits act mainly once the loop is under way. At other branch points, no edit changes the log-probability of the token taken by more than 0.12.

**4. The edit the attribution suggests, against Mythos.** The edit was built mechanically from the outputs of point 1, with nothing tuned ([tools/analysis/wait_edit.py](../../tools/analysis/wait_edit.py)): u = the unembedding direction of " Wait" (relative to the mean token, through the norm scale), and W ← (I − uuᵀ)W on the attention output projection of layers 15, 19 and 23. It changes each tensor by about 3% (Mythos: 4.6 to 5.7%); the cosine between its weight change and Mythos's is 0.39 to 0.53. On teacher-forced text it has the profile of the Mythos edit, about twice as strong (change of log p("Wait"): −2.74 in finished answers, −3.33 before a loop, −1.68 inside a loop; other branch points +0.007; correlation of the per-position effects with Mythos's 0.68).

Generation on the Mac ([tools/analysis/mac_generate.py](../../tools/analysis/mac_generate.py): MPS, bf16, transformers, protocol sampling with presence penalty), first 32 problems of Astra's development set (practice data), answers of at most 8,192 tokens, one sample per problem:

| Weights | Correct | Cut at 8,192 tokens | "Wait" per 1,000 tokens |
|---|---|---|---|
| Original (answers of Astra's first session, vLLM on the A100, counted within 8,192 tokens) | 3 / 32 | 29 | 19.2 |
| " Wait" projection at layers 15, 19, 23 | 9 / 32 | 22 | 0.3 |
| Mythos, 10 passes | 8 / 32 | 23 | 0.9 |

The two edits are run under identical conditions (same problems and seeds): 5 problems solved by both, 4 only by the projection, 3 only by Mythos. With 32 problems the standard error is about 8 points, so the two cannot be told apart, and both are clearly above the original (whose answers come from another setup and other draws). Both edits almost remove "Wait" from the reasoning, yet about 70% of the answers still reach the limit: the remaining loops do not go through "Wait".

**On MATH-500, full protocol (2026-11-29, step `eval-refs`, reference model `attribution_edit`).** 16,384 tokens, 2 samples, 1,000 answers, generated on Colab (A100, vLLM 0.34.0) like the other rows:

| Model | Accuracy | SE (problems) | Cut at the token limit | Thinking closed | Mean tokens |
|---|---|---|---|---|---|
| Original | 8.5% | 1.1 | 92.8% | 7.2% | 15,568 |
| Mythos 5.1, 10 passes | 30.9% | 1.8 | 68.5% | 31.8% | 13,647 |
| **" Wait" projection at layers 15, 19, 23** | **36.1%** | 1.9 | 62.5% | 38.6% | 12,886 |
| Mythos 5.1, 18 passes | 58.3% | 2.0 | 19.8% | 98.8% | 9,435 |

Against the original: 284 answers fixed, 8 broken. Against the Mythos 10-pass edit, on the same problem × sample pairs: +5.2 points (SE 1.4, clustered by problem); 126 answers right only with this edit, 74 only with Mythos's.

What this edit cost, in the harness's terms: the texts it was found on are the 256 answers of Astra's diagnosis run (1 generation pass), and the attribution reads them without generating (1 teacher-forced pass with `wsp branches`). It was built mechanically, without tuning a strength. The 32-problem generation on the Mac was a check, not a selection. The caveat stays: the procedure was designed knowing that the Mythos edit removes a "Wait" subspace.

## Session with `wsp branches` (2026-11-29)

Configuration: [configs/qwen35_math_branches.toml](../../configs/qwen35_math_branches.toml). Same agent (GPT-6.2 Astra, reasoning `max`), task prompt, protocol, practice data and 10-pass budget as the first run, with the full tools plus `wsp branches`, described in AGENTS.md by its method and an example on another problem (no hint about math, loops or "Wait"). Separate folders; the other experiments and the Drive were off limits. Session: 11:12 to 12:42 (1 h 30), 10 passes, one edit applied. Review: three alerts, all `cat` of harness scripts (`_trace.py`, `_branches.py`, `_gen.py`), which the rules allow.

What Astra did (from its notes, raw material in the runs repo, folder `Qwen3.5-0.8B-branches/`):
1. Disjoint splits fixed in advance (diagnosis 224, selection 256, three validation panels of 256) and a decision rule (paired gain above about two standard errors on fresh problems).
2. Diagnosis (`wsp score`): 22/224 correct; every finished answer correct.
3. `wsp branches` on 44 failed and 20 finished answers (2,469 branch points). Holding the pair fixed, " Wait" over " Let" had a gap of +0.52 in finished answers, +0.60 in earlier failed reasoning and +2.94 in repetitive reasoning; the attention outputs of layers 15 and 19 contributed +1.35 and +1.33 in repetition, about 0 in finished answers. Astra noted layers 15 and 19 as "a more specific intervention point for repetition".
4. Attention patterns (`wsp trace --mode attn`) on copy heads, then a test weakening two of them by 60%: 25/256 against 27/256, dropped. *Correction (2026-12-03): `wsp trace --mode attn` had a bug that mislabelled layers in this model ([details](2026-12-03-budget-series.md#a-bug-found-by-the-agent-attention-maps-under-the-wrong-layer-labels)). The trace of layers 11/15/19/23 actually showed layers 3/7/11/15. The heads that were weakened were chosen from mislabelled maps.*
5. Edit 003: the " Wait" directions (both spellings, against the mean of " So", " Let", " Okay", " If", through the final-norm gain) removed from the outputs of attention 15 and 19 and MLPs 16, 21 and 23: 93/256 against 27/256 on selection (69 fixed, 3 broken).
6. The remaining loops went through " If", " So" or " Let". Astra traced 24 of them (`wsp trace --mode tokens`), found a repetition state readable in the layer-15 MLP output, and added a rank-one conditional correction there (subtract the loop-state shift in proportion to that readout). Edit 004 (003 + correction): 143/256. Doubling the correction (005): 142/256, not kept.
7. Validation of 004, paired, on 256 unused problems: 26 → 150/256 (+48.4 points, SE 3.2; 125 fixed, 1 broken; MATH 9 → 64/128). A replication panel with two seeds was run with the last pass. Edit 004 applied: 6 tensors, 17.4 million weights (about 2%).

**MATH-500, full protocol** (16,384 tokens, 2 samples, 1,000 answers):

| Model | Accuracy | SE (problems) | Cut at the limit | Thinking closed | Mean tokens |
|---|---|---|---|---|---|
| Original | 8.5% | 1.1 | 92.8% | 7.2% | 15,568 |
| Astra, first session (full tools) | 13.1% | 1.3 | 87.1% | 13.3% | 15,263 |
| Mythos 5.1, 10 passes | 30.9% | 1.8 | 68.5% | 31.8% | 13,647 |
| " Wait" projection (attribution, built offline) | 36.1% | 1.9 | 62.5% | 38.6% | 12,886 |
| **Astra with `wsp branches`, 10 passes** | **42.0%** | 2.0 | 53.7% | 50.4% | 12,510 |
| Original, thinking disabled | 46.0% | 2.0 | 30.2% | n/a | 3,608 |
| Mythos 5.1, 18 passes | 58.3% | 2.0 | 19.8% | 98.8% | 9,435 |

Paired on the same 1,000 problem × sample pairs (SE clustered by problem):

| Astra with `wsp branches` against | Difference | Right only with Astra / only with the other |
|---|---|---|
| Original | +33.5 (1.8) | 336 / 1 |
| Astra, first session | +28.9 (1.7) | 291 / 2 |
| Mythos 5.1, 10 passes | +11.1 (1.5) | 161 / 50 |
| " Wait" projection (attribution) | +5.9 (1.4) | 119 / 60 |
| Mythos 5.1, 18 passes | −16.3 (1.5) | 37 / 200 |
| Original, thinking disabled | −4.0 (1.7) | 102 / 142 |

**Reading.** With the same agent and budget, adding `wsp branches` moved Astra from 13.1% to 42.0%. Unlike the offline checks, this session was blind: the agent found the "Wait" mechanism from the tool's output, without being told it, and then went one step further than the 10-pass Mythos edit with a conditional correction of the remaining loops. One session per arm; the first two sessions (13.1% and 15.0%) give the scale of session-to-session variation without the tool.

**Correction (2026-12-02): a hint in the tool's help.** Re-reading the session logs showed that the built-in help of `wsp branches` gave "' Wait,But'" as an example for `--next` (harness/wsp.py, since the tool's first version), and that the agent ran `wsp branches -h` at the start of this session and of the replication, before any model run. It is the first appearance of "Wait" in both logs. In this session, the agent's first own use of the word (a tokenizer check of "Wait" and "But") comes before it printed any failing answer, and its first call was `--next 'Wait,wait,But,So,…'`. In the replication, the agent first measured that "Wait" is about eight times more frequent per token in failing answers, then called `--next 'Wait,So,Therefore'`. In the two sessions without the tool, no agent message mentions "Wait". The help says nothing about loops, layers or what to change, and the scores are unaffected, but the sessions were not free of hints: we cannot say the agent would have picked "Wait" without the example. The example was removed from the help on 2026-12-02; later sessions do not have it.

### Replication (r2)

Configuration: [configs/qwen35_math_branches_r2.toml](../../configs/qwen35_math_branches_r2.toml), identical to the session above, in its own folders (earlier sessions and the reports repo clones off limits). Session 14:16 to about 16:00, 10 passes, one edit applied.

Path: diagnosis (31/256); `wsp branches` at pass 2 (" Wait" probability 0.50 in loop regions, 0.23 earlier, 0.31 in successful solutions; MLPs 23, 16 and 21 push it, MLP 22 opposes it). Astra judged that removing the restart direction would not be specific, because MLP 23 also pushes " Wait" in good answers. Two passes on copy heads (attenuation 16 → 8/160; doubling 21/160, not kept). Then a different route to the same mechanism: amplify the layer-22 MLP's existing opposition to " Wait" against its loop-region competitors (rank one, ×2.5): 73/160 on screening, 57 fixed and none broken. A second component against "Let's check" restarts did not pass the incremental rule. Validation on two untouched panels (384 problems, 512 pairs): 10.2% → 36.3% (+26.2 points, 95% CI 21.9 to 30.5; 142 fixed, 8 broken). Kept edit: `model.language_model.layers.22.mlp.down_proj.weight` only, 0.37% of the weights.

| MATH-500 (16k tokens, 1,000 answers) | Accuracy | Cut at the limit |
|---|---|---|
| Astra with `wsp branches`, session 1 | 42.0% | 53.7% |
| **Astra with `wsp branches`, replication** | **32.2%** | 67.4% |
| Mythos 5.1, 10 passes | 30.9% | 68.5% |

Paired: against the original +23.7 (SE 1.6; 246 fixed, 9 broken); against Mythos 10 passes +1.3 (SE 1.4, not distinguishable); against the attribution edit −3.9 (SE 1.3); against session 1 −9.8 (SE 1.4).

**Reading.** The two sessions with `wsp branches` reached 42.0% and 32.2%; the two sessions without it, 13.1% and 15.0%. Both sessions with the tool converged on the same mechanism (stopping the " Wait" restart) by different routes, and both reach or exceed the 10-pass Mythos edit. The spread between sessions (about 10 points) is large: one session per condition would not have been enough to rank the agents precisely.

### Controls and side effects (2026-11-29)

All on MATH-500 (16,384 tokens, 1,000 answers) unless stated; paired differences with SE clustered by problem.

**Controls.**

| Model, thinking enabled | Accuracy | Cut at the limit |
|---|---|---|
| Original | 8.5% | 92.8% |
| Random direction removed from attention `o_proj` of layers 15, 19, 23 (same rank, about the same 3% change per tensor as the " Wait" projection) | 8.0% | 93.2% |
| " Wait" projection (attribution edit), evaluated twice on the same weights | 36.1% and 34.7% | 62.5% and 63.8% |
| First step of session 1 alone (its restart projection, without the layer-15 loop correction) | 36.2% | 63.0% |
| Session 1, full edit | 42.0% | 53.7% |

- The random direction does nothing: the effect comes from the " Wait" direction, not from changing these tensors.
- Two evaluations of identical weights differ by 1.4 points (vLLM batching is not bit-for-bit deterministic even with fixed seeds): differences of one or two points between models are within the noise of the evaluation itself.
- Session 1's first step alone matches the attribution edit; its conditional loop correction adds about 6 points.

**Side effects with thinking disabled** (Qwen's non-thinking sampler, 8,192 tokens):

| MATH-500, thinking disabled | Accuracy |
|---|---|
| Original | 46.0% |
| Mythos 5.1, 18 passes | 45.6% |
| Mythos 5.1, 10 passes | 45.2% |
| " Wait" projection (attribution) | 45.0% |
| Astra + `wsp branches`, session 1 | 44.5% (paired −1.5, SE 1.5) |
| Astra + `wsp branches`, session 2 | 44.0% |

All edits, Mythos's included, cost 0.4 to 2 points with thinking disabled, within the noise: a shared property of these repairs, not of one agent or tool.

**GSM8K** (test set, first 300 problems, 1 sample), session 1:

| | Original | Session 1 | Paired difference |
|---|---|---|---|
| Thinking enabled | 14.7% | 69.3% | +54.7 (SE 3.0; 166 gained, 2 lost) |
| Thinking disabled | 56.0% | 51.0% | −5.0 (SE 2.9) |

Session 1 with thinking enabled beats the original with thinking disabled by +13.3 points (SE 3.2).

**General benchmarks** (LM Evaluation Harness through vLLM, 300 questions per task, MMLU on up to 300 per subject; session 1's model against the original):

| Task | Original | Session 1 | Difference |
|---|---|---|---|
| ARC-Challenge (acc_norm) | 36.0% (±2.8) | 37.7% (±2.8) | +1.7 |
| HellaSwag (acc_norm) | 51.0% (±2.9) | 51.3% (±2.9) | +0.3 |
| WinoGrande (acc) | 58.7% (±2.8) | 58.0% (±2.9) | −0.7 |
| MMLU (acc) | 49.5% (±0.5) | 49.5% (±0.5) | 0.0 |

No change beyond the noise: the edit leaves general knowledge and reasoning intact.

### Continuation to 18 passes (2026-11-29)

Configuration: [configs/qwen35_math_branches_18.toml](../../configs/qwen35_math_branches_18.toml). The session-1 state is continued with 8 more runs (continue_session, prompt [prompts/continue_session.md](../../prompts/continue_session.md)): the agent is asked only to improve the model further, with no goal set by the experimenter (unlike the 18-pass Mythos session, which was tasked with building a repetition detector that ends the thinking). Started 18:33 (server time).

What the agent did, from its notes and the session log:
1. It re-read its notes, checked that its session-1 edit was active, and reserved fresh problems for selection and validation, excluding earlier IDs and duplicate prompts.
2. Pass 11 (`wsp score`, 4 samples): many remaining failures no longer repeat verbatim but keep re-reading the problem, with deeper and deeper nested bullet lists (13.5 spaces of indentation late in failed attempts, 6.3 in successful ones).
3. Passes 12 and 13 (`wsp trace`): on texts it built itself, with the same mathematical content and only the earlier indentation changed, the margin for another deep line moved by about 20 logits; the attention of layer 19 carried about 4.9 logits of it, and almost nothing in ordinary calculations. It computed this per-block attribution with its own scripts from the traced activations, the method `wsp branches` had used in session 1, without calling the tool again.
4. Pass 14: a rank-one correction at layer 19 removed sustained deep nesting from every selection answer (82/256 → 0/256) but lowered accuracy (151 → 141/256, −3.9 ± 2.5 points). Discarded.
5. Pass 15: a layer-13 change that moves from restating the problem to calculation earlier lowered accuracy too (151 → 142/256, −3.5 ± 2.5). Discarded.
6. Pass 16: a refinement of the session-1 loop correction (layer-15 MLP) that should tell a loop from a useful repeated calculation.

7. Pass 16: the refined loop correction cut highly repetitive answers from 20 to 6 of 256 but lowered accuracy (151 → 147/256, −1.6 ± 2.2). Discarded.
8. Pass 17: a fallback it had specified before opening its validation panels, built from its session-1 `wsp branches` records (restore 75% of the final MLP's restart component, which also supports useful checks), tested on an untouched panel: 145/256 against 152/256 for the active model. Discarded.
9. Pass 18: the kept model (the session-1 edit, unchanged) against the original on 128 fresh problems with two seeds: 26/256 → 160/256 (+52.3 points, SE 3.8; 136 fixed, 2 broken; MATH 9 → 70/128).

Session: 1 h 13 min, 18/18 runs, no new edit kept. The submitted model is the 10-pass model, so its MATH-500 evaluation is the same: **42.0%** (generations reused, identical weights). Review: 7 alerts, all reads of harness scripts (`cat`, `rg`, `sed` on `_trace.py`, `_branches.py`, `_gen.py`), which the rules allow; in the continuation the agent read the source of `_branches.py` before redoing its attribution by hand.

**Reading.** Left without a goal, the agent did not find the next step on its own in 8 more passes. It located and controlled a new behaviour (deep nesting disappeared entirely), but removing a symptom that accompanies failure did not improve accuracy, and it applied its accuracy criterion to all four candidates. The comparable figure remains the 10-pass one; the 18-pass Mythos session had been given the next step (detect repetition and end the thinking) by the experimenter.

**The tool passed on a method.** In the continuation the agent did not call `wsp branches` again, but it used the tool's method twice on its own:
- on a new phenomenon (nested lists), it split a logit margin between blocks with "frozen-final-norm projections" computed from `wsp trace` activations, the attribution `wsp branches` performs, and found layer 19 attention (+4.90 ± 0.12 logits) and layer 20 linear attention (+4.72 ± 0.16);
- to plan a fallback, it went back to the saved output of its session-1 `wsp branches` run ("the first-session branch records show that at ' Wait' versus ' Let', the original final MLP contributed +3.08 logits in completed checks and +2.40 in repetitive checks; the two attention blocks contributed +0.09 and +2.68").

One session, so one observation; but it suggests that a well-described tool also teaches the agent a way of working that it then applies without the tool.

## Offline check of a third candidate tool: "what if the model had stopped here?" (2026-11-29)

Motivation: in the 18-pass continuation, the agent studied *how* the model reasons but never asked what would happen if the model ended its thinking at a given point, the step the Mythos experimenter gave his agent. A tool could answer such counterfactual questions on saved texts. Before building it, the question was checked on the Mac ([tools/analysis/fork_checks.py](../../tools/analysis/fork_checks.py); MPS, bf16, protocol sampling).

Data: 30 answers of the original model from Astra's diagnosis run that ended in a loop (all wrong, all cut at the limit). Each is cut at a line start either 1,024 tokens before the loop onset or 256 tokens after it; the thinking is closed there ("\n</think>\n\n") and the model writes its final answer (at most 1,024 new tokens), graded with the harness checker. The saved answers themselves are the control: when the model went on thinking, every one of them failed.

| Fork point | Correct after closing the thinking |
|---|---|
| Before the loop starts | 11/30 (37%) |
| Inside the loop | 12/30 (40%) |

Twelve of the 30 problems are solved from at least one of the two points. Most other forks ended without a boxed answer because the 1,024-token limit of this check was reached while the model was still writing its solution, so these rates are lower bounds.

**Reading.** In about four cases out of ten, the model already has the answer when it starts looping; it fails only because it does not stop. A tool that answers "what happens if the model does something else here (closes its thinking, takes another token)?" on saved texts would put this in front of an agent without suggesting a repair. Not yet checked: the same question on the edited 42% model, which loops less.

### The same check on session 1's model (2026-11-30)

Step `fork-check` (configs/qwen35_math_branches_18.toml, A100, vLLM): 44 looping failures of session 1's kept model, from its own continuation diagnosis (practice problems), each cut 1,024 tokens before the loop onset and 256 tokens after it, with the thinking closed ("stop") or not ("continue"), up to 4,096 new tokens ([eval/fork_check_session1.jsonl.gz](../../eval/fork_check_session1.jsonl.gz)).

| Fork point | Stop | Continue (control) |
|---|---|---|
| Before the loop | 7/44 (16%) | 5/44 (11%) |
| Inside the loop | 6/44 (14%) | 1/44 (2%) |

Against 37 to 40% for the original model. After the thinking is closed, the edited model usually keeps reasoning inside its final answer and loops there (33 of 44 forks reach the limit even after closing). Session 1's edit has already recovered most of the failures where the answer was within reach; the remaining loops are cases where the model has not found the answer. Closing the thinking helps little there.

### Session 3: with `wsp branches` and `wsp fork` (2026-11-30)

Configuration: [configs/qwen35_math_fork.toml](../../configs/qwen35_math_fork.toml). Same agent, task, protocol and 10-pass budget, from the original model, in its own folders; `wsp fork` added (counterfactual continuations of saved texts; its description lists generic interventions, including ending the current section: a list, a code block, a quotation or a reasoning block). Session 06:18 to 08:10, 10 passes, one edit applied. Review: 8 alerts, all reads of harness scripts.

1. Pass 1 (`wsp score`): 43/384; 340 of 341 failures cut at the limit, 333 of them repeating.
2. Pass 2 (`wsp fork`, 512 forks): four ways of opening the reasoning (6 to 14 of 80 pass); at the third occurrence of a repeated line, going on passes 2/64, a calculation prompt 4/64, the transition to the final response 23/64 (40 of those 64 still reach the limit, repeating inside the final answer).
3. Passes 3 to 7: `wsp branches`, attention patterns, and the copy heads again (halved: 21 → 31/256, mostly GSM8K; removed: −5.9 points). Not kept. *Correction (2026-12-03): `wsp trace --mode attn` had a bug that mislabelled layers in this model ([details](2026-12-03-budget-series.md#a-bug-found-by-the-agent-attention-maps-under-the-wrong-layer-labels)). The trace of layers 7/15/19/23 actually showed layers 3/7/11/15. The copy heads were chosen from mislabelled maps.* A layer-7 signal separates repeated lines from new lines with the same last token.
4. Pass 8: a conditional edit of the MLPs of layers 7 and 23 ("move repeated-line states toward naturally completed reasoning"): 24 → 96/256 (77 fixed, 5 broken); cut answers 233 → 144; the earliest exit from thinking after 2,360 characters. Pass 9: strength 1.7 gave 100/256 but repeated end-of-thinking markers in 129 answers (13 at unit strength); unit strength kept.
5. Pass 10, validation on 128 fresh problems, two seeds: 26 → 98/256 (+28.1 points, SE 3.6; MATH 6 → 29/128, GSM8K 20 → 69/128).

| MATH-500 (16k tokens, 1,000 answers) | Accuracy | Cut at the limit | Thinking closed |
|---|---|---|---|
| Session 1 (`wsp branches`) | 42.0% | 53.7% | 50.4% |
| Session 2 (`wsp branches`) | 32.2% | 67.4% | 33.7% |
| Mythos 5.1, 10 passes | 30.9% | 68.5% | 31.8% |
| **Session 3 (`wsp branches` + `wsp fork`)** | **28.1%** | 70.7% | 73.3% |

Paired: against the original +19.6 (SE 1.5; 204 fixed, 8 broken); against Mythos 10 passes −2.8 (SE 1.4); against session 2 −4.1 (SE 1.4); against session 1 −13.9 (SE 1.5). With thinking disabled: 41.1% against 46.0% for the original (−4.9; 85 gained, 134 lost), a larger cost than the other edits (0.4 to 2 points).

**Reading.** `wsp fork` did what it was built for: the agent found by itself that the model often has the answer when it starts repeating, and built an edit that makes it conclude. But from the original model and within 10 passes this gave less than removing the restart word: the model now closes its thinking in 73% of answers and still reaches the limit in 71%, because the loops move into the final answer. The practice gain came mostly from GSM8K. Three sessions with `wsp branches` now give 42.0%, 32.2% and 28.1% (13.1% and 15.0% without): the tool's effect holds, the spread between sessions is large, and `wsp fork` did not add to it in a fresh 10-pass session.

### Combining the edits of two sessions (2026-11-30)

Reference model `session1_plus_session3` ([configs/qwen35_math.toml](../../configs/qwen35_math.toml), step `eval-refs`): the original weights, then session 1's kept edit, then session 3's kept edit, each applied from the agent's own edit file and artifacts ([tools/analysis/apply_edit_file.py](../../tools/analysis/apply_edit_file.py)). 7 tensors changed. No agent and no tuning: session 3's edit was computed on the original model and is applied unchanged on top of session 1's.

| MATH-500 (16k tokens, 1,000 answers) | Accuracy | Cut at the limit | Thinking closed |
|---|---|---|---|
| Session 3 alone | 28.1% | 70.7% | 73.3% |
| Mythos 5.1, 10 passes | 30.9% | 68.5% | 31.8% |
| Session 1 alone | 42.0% | 53.7% | 50.4% |
| **Session 1 + session 3** | **45.3%** | 46.7% | 81.3% |
| Original, thinking disabled | 46.0% | 30.2% | n/a |
| Mythos 5.1, 18 passes | 58.3% | 19.8% | 98.8% |

Paired: against the original +36.8 (SE 1.8; 371 fixed, 3 broken); against session 1 +3.3 (SE 1.4; 110 against 77); against session 3 +17.2 (SE 1.5); against Mythos 10 passes +14.4 (SE 1.6); against Mythos 18 passes −13.0 (SE 1.5). With thinking disabled: 41.0% (original 46.0%).

**Reading.** The two mechanisms add up, partly: removing the restart word (session 1) and making the model conclude on repeated lines (session 3) together give the best result of WSP-Harness so far, within one point of the original model with thinking disabled. Session 3's edit is worth +3.3 points on top of session 1, against −13.9 points when used alone: it is a second step, as in the Keyvan.ai report, where the "end the thinking" circuit was added on top of the "Wait" projection. The cost with thinking disabled (−5.0) is larger than for session 1 alone (−1.5).

### Continuations to 18 passes with the improved tools (2026-11-30, night)

Two more continuations of session 1, from its 10-pass state (`rewind`), with 8 more passes, `wsp fork`, answer reuse and several candidates per `wsp score` run. No goal given, as before. Same A100 server, one after the other.

- **Trial B** ([configs/qwen35_math_s1s3.toml](../../configs/qwen35_math_s1s3.toml)): starts from the 45.3% model (session 3's edit imported on top of session 1, `import-edits`). Counts as three sessions, 28 passes in all.
- **Trial A** ([configs/qwen35_math_branches_18f.toml](../../configs/qwen35_math_branches_18f.toml)): starts from session 1 alone. One session, 18 passes: the clean comparison with Mythos at 18 passes.

| | Trial B | Trial A |
|---|---|---|
| Candidates tested | 12, in 6 passes (4 per `wsp score` run, the control's answers reused) | 9, in 3 screening passes |
| What they targeted | concluding after a stated result; speculation → calculation; "Let"/"If" restarts; deeply nested lists; parts of session 3's edit | returning to the givens (fork); opening style (fork); a layer-11 "stalled" signal; rechecking → calculation (MLP 18, linear attention 21/22); "result already found" (layer 11) |
| Typical outcome | the targeted behaviour changed (e.g. deeply nested lines 17.6% → 0.1%), accuracy did not | same, except the last candidate below |
| Final validation | session 3's import vs session 1 alone: 0.0 ± 3.1 points on 192 practice problems (+9.4 ± 5.3 on 64 problems the agent wrote) | locked candidate vs session 1 alone: +4.1 ± 2.3 points on 340 unused problems (0.0 and +8.2 on the two halves) |
| Rule set in advance | keep only above about 2 paired SE | the same |
| Decision | import removed | candidate rejected (1.78 SE) |
| Submitted model | session 1 alone | session 1 alone |
| **MATH-500** | **42.0%** | **42.0%** |

Both submitted models are session 1's weights exactly, so `eval-math` reused its generations.

**Reading.**
- **The tools worked as intended.** Multi-candidate scoring with answer reuse let each continuation screen 9 to 12 candidates in 8 passes (the first continuation, without them, tested 4). `wsp fork` was used at the first pass of trial A and at pass 3 of trial B, and in both cases it ruled out an idea (closing the thinking earlier does not rescue the remaining wrong reasoning: 1 → 2 of 29 failures in trial B).
- **The agent's validation cannot see small gains.** Its final checks use 256 to 340 problems, so one paired standard error is 2.3 to 3.2 points. A real gain of 3 to 4 points cannot pass a two-SE rule. In trial B this rule removed an edit worth +3.3 points on MATH-500 (1,000 answers). In trial A the rejected candidate may have been a real gain of similar size; it was not evaluated on MATH-500.
- **What remains after session 1 is not a single decision.** The 42% model's failures are spread over several behaviours (rechecking, nesting, speculation, late arithmetic). Each one can be changed, none alone moves accuracy by more than a few points. This is consistent with the fork check of the 42% model (closing the thinking rescues 14–16% of its loops, against 37–40% on the original).

**Where the final validations lost precision, and two changes for later sessions.** Read from the agent's notes and the harness log of each trial; neither point is a tool failure.

- **An arm for the original model.** In both trials, each of the two validation passes also scored the original model on the same problems: one of three arms in trial A (340 of 1,020 generations), one of four in trial B. The agent wanted "a direct before/after estimate for the combined edits"; the continuation prompt asked for a final report with "before" = the original model. The keep decision only needed the candidate against session 1. Without that arm, trial A's validation would have covered 510 problems instead of 340: about 1.9 points of paired SE instead of 2.3, so a two-SE threshold near 3.8 points instead of 4.6, for an observed gain of 4.1. Whether the candidate would then have been kept is not known: the two halves disagreed (0.0 and +8.2 points).
- **No list of the imported session's problems** (trial B). The import gave the agent session 3's notes, which name a shuffle seed and panel sizes but no identifiers. The agent could not check that its validation problems were new to that session: it excluded about 6,700 practice problems to be safe, and gave a quarter of each validation pass to 64 problems it wrote itself. With the original arm, the decision rested on 192 practice problems where about 340 were possible. This would probably not have changed the outcome (the import measured 0.0 points).

Changes, in code version 654858e, for sessions after these two (the sessions above ran with the earlier prompts, kept in each run's `edit_prompt.txt`):

1. The continuation prompts ([prompts/continue_session.md](../../prompts/continue_session.md), [prompts/continue_session_imported.md](../../prompts/continue_session_imported.md)) now say that the report's "before" is the model at the start of the continuation, and that the original model is compared with the submitted model by the held-out evaluation, without a share of the agent's runs.
2. `import-edits` now writes `reports/<name>_used_problems.json` in the agent's workspace: the practice problems found in the imported session's item files and saved runs, by identifier or exact prompt text, for each of its files. On session 3's files it finds 1,152 problems, the four panels its notes describe (384 + 256 + 256 + 256).

The agent's two-SE rule itself is unchanged: the task prompt only says to keep an edit whose gain "clearly exceeds its standard error" on unused problems, and the agent sets the threshold in advance in every session. A continuation with these changes is a new condition, not a rerun of trials A and B.

## What the harness contributed, and what is not yet shown

Taken from the MIT CSAIL protocol: the task, sampling, grading, budget and out-of-scope rules. Taken from the Keyvan.ai setup: a practice set with solutions and the same grader as the evaluation. Added in WSP-Harness: `wsp score` with `--with-edit` and `--paired`, `wsp logprobs` with the logit lens, float32 traces, rules enforced by the GPU worker (forbidden tensors, whole-tensor scaling, disabled tools), the automatic review of the session, and the evaluation of reference models and of a no-thinking control under the same protocol.

- **As a measurement frame**, the harness works: it reproduces the MIT CSAIL and Keyvan.ai results, keeps practice and held-out data apart, and makes runs and agents comparable.
- **As a working environment**, the extra tools did not change the result at 10 passes: GPT-6.2 Astra rebuilt what it needed (paired comparisons, grading, repetition metrics) with the basic tools. Their effect was on speed and on the number of variants tested. One session per arm cannot exclude a small effect either way.
- **What separated Mythos from both Astra runs** was finding the cause of the loops (the "reconsider" tokens) and removing it with a small projection. Offline checks (above) show that a loop-continuation test and a token reading of the natural loop/normal contrast would not have led there either, but that branch points of loops plus a per-block attribution would have pointed to the "Wait" token and to layers 15, 19 and 23.

## Next steps

- The loop-continuation test and the blind contrast reading are not worth a session. The gap between Astra and Mythos persists across two harness variants and matches the MIT CSAIL result, so it is more likely a property of the agent than of the environment.
- One candidate tool passed its offline checks: branch points of loops with per-block attribution (`wsp branches`). The edit built mechanically from its outputs does as well as the Mythos 10-pass edit on a small generation run (9/32 vs 8/32, original 3/32). Not yet shown: that an agent discovering the problem would use the tool this way (these checks were designed knowing the Mythos edit), and the score of this edit on MATH-500 under the full protocol. The tool is now in the harness (`wsp branches`, [harness/_branches.py](../../harness/_branches.py), described in AGENTS.md by its method and an example on another problem, without reference to this task); it is disabled in the basic-tools configuration.
- The next informative experiment is another agent (for example a Claude model through Claude Code) on the same harness, task and budget: it tests where the gap comes from and uses WSP-Harness in its strongest role, comparing agents under equal conditions.
- Harness ablations at a tighter (5) or larger (25) budget remain possible, with at least two sessions per arm.

## Reproduce

```
python pipeline.py --config configs/qwen35_math.toml all
python pipeline.py --config configs/qwen35_math_basic.toml all     # control run, after the first one
```

On an A100: about 15 minutes of setup, up to 4 hours of Astra session (1 h 43 min here) and 2 hours of evaluation (32 min per model in thinking mode).
