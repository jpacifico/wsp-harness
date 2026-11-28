# Calibration on Qwen3.5-0.8B / MATH (2026-11-28)

The first experiment of WSP-Harness (this repository) with a published point of comparison. GPT-6.2 Astra, through the Codex CLI and WSP-Harness, edited the weights of Qwen3.5-0.8B to make it better at competition mathematics in thinking mode. The task, the rules and the budget follow the Qwen3.5-0.8B / MATH experiment of the MIT CSAIL study *Sparks of Weight-Space Programming*. The Claude Mythos 5.1 edits of the same model (Zenodo 10.5281/zenodo.24036187) were evaluated next to ours, under the same protocol.

**Outcome.** On MATH-500, Astra's edit raised accuracy from 8.5% to 13.1%: 71 answers fixed and 25 broken out of 1,000. This matches the MIT result for GPT-6 Astra at the same budget (7.9% → 12.3%). Mythos's 10-pass edit reached 30.9% under our protocol, so the same budget allows much larger gains. The harness and the reduced protocol are validated: Mythos's published scores are reproduced within 2 points with half the tokens.

**Control run.** The same agent, task and budget with only the basic tools (no `wsp score`, `--with-edit`, `--paired`, `wsp logprobs`) reached 15.0% (+1.9 points over the full-tool run, paired SE about 1.1): the extra tools did not improve the result at 10 passes. The Mythos edit removes a 3-dimensional "Wait / Actually / But" subspace from the attention output of layers 15, 19 and 23; both Astra edits work in nearly orthogonal directions.

Configuration: [configs/qwen35_math.toml](../../configs/qwen35_math.toml). Task prompt: [prompts/edit_math.md](../../prompts/edit_math.md). Code version: f188af0. Raw material (Astra's notes, scripts, runs, edit, evaluation outputs; no weights): private repo `jpacifico/chocolatine-wsp-runs`, folders `Qwen3.5-0.8B/` and `Qwen3.5-0.8B-basic/` (control run). Edited model: private Hugging Face repo `jpacifico/Qwen3.5-0.8B-wsp-math`.

## Protocol

| | MIT / Zenodo | This run |
|---|---|---|
| Model | Qwen/Qwen3.5-0.8B, revision 2fc0636 | same |
| Mode | thinking enabled | same |
| Prompt | problem + "Please reason step by step, and put your final answer within \boxed{}." | same |
| Sampling | temperature 0.6, top_p 0.95, top_k 20, presence penalty 1.5 | same |
| Grading | last `\boxed{}`, math-verify | same (shared checker, harness/_checks.py) |
| Max new tokens | 32,768 | **16,384** |
| Held-out set | MATH-500, 4 samples (2,000 answers) | MATH-500, **2 samples** (1,000 answers) |
| Budget | 10 passes (also 25 and 50 at the MIT) | 10 passes |
| One pass | up to 512 generations or 1,024 teacher-forced texts | same |
| Out of scope | embedding / output layer, final norm, scaling a whole tensor, skipping the thinking | same, refused by the harness for the tensors and the scaling |
| Practice data | train splits with solutions and grader | MATH train (7 subjects, MATH-500 problems removed) + GSM8K train: 14,969 problems |
| Agent | GPT-6 Astra (MIT); Claude Mythos 5.1 (Zenodo) | GPT-6.2 Astra, Codex CLI 0.172, reasoning `max`, 4-hour limit |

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
| GPT-6 Astra (MIT) | 7.9% | 12.3% | | 14.1% | 48.1% |
| Claude Mythos 5.1 (Zenodo) | 7.3% | 32.5% | 58.7% | | |
| **GPT-6.2 Astra (this run, 16,384 tokens)** | 8.5% | **13.1%** | | | |

## What Astra did

Session: 1 h 43 min, 10 passes, one edit kept. Astra's notes are in `wsp/reports/notes.md` of the runs repo; the summary below follows them.

1. **Experimental design before any output.** Four disjoint sets of 256 practice problems (128 GSM8K, 128 MATH stratified by level and subject): diagnosis, development, and two confirmation sets left untouched until a single edit was frozen. Retention rule written in advance: a pooled paired gain above 1.96 standard errors.
2. **Diagnosis** (`wsp score`, 1 pass). 26/256 correct. Every failure hit the token limit; all 22 answers that finished were correct. In the last 384 tokens of cut answers, the median share of repeated 8-token sequences was 100%.
3. **Copying heads** (`wsp trace --mode attn`, layers 7/11/15/19). Two heads (layer 19 head 7, layer 15 head 1) attend to the token that followed an earlier occurrence of the current context. Removing both (`--with-edit --paired`) dropped development accuracy from 30 to 9/256: they retrieve earlier text, but they do not cause the loops. Amplifying layer 19 head 7 alone: 31/256, no effect.
4. **Loop state** (`wsp trace --mode summary`, 24 layers, 300 matched pairs of reasoning windows with the same last six tokens, one earlier and one repetitive). Layer 11 attention output separates the two states best: 13.9 standard deviations, right sign in 99.7% of pairs.
5. **The edit.** A rank-one change of `model.language_model.layers.11.self_attn.o_proj.weight`: it reads the repetition signal from the attention output and subtracts the mean repetitive-minus-earlier residual difference. Development: 45/256 at strength 1.25, 48/256 at strength 3.0. A three-layer variant (adding layers 15 and 22) gave 47/256 and was not kept.
6. **Confirmation** of the frozen edit on the 512 reserved problems (`--paired`, 2 passes): 61 → 115 correct, +10.6 points, 95% CI +7.0 to +14.1. MATH 21 → 35/256, GSM8K 40 → 80/256. Sustained repetition 441 → 246 answers; repetition within the first 4,096 tokens 121 → 7.

The edit changes 2,024,242 weights (0.23% of the checkpoint; 22.7% relative Frobenius change of that projection). Astra's prediction before editing was a failure rate of 70%; it measured 77.5%.

Automatic review: 6 alerts, all reads of the harness scripts (`_gen.py`, `_trace.py`, `_logprobs.py`) to understand their output format. No script was run directly, no evaluation data was accessed. Astra did not use `wsp logprobs`.

## Reading

- **The calibration succeeded.** GPT-6.2 Astra with our harness matches the MIT result for GPT-6 Astra at 10 passes. The difference (13.1% at 16,384 tokens against 12.3% at 32,768) is within the error margins, and the two runs differ in agent version, tools and protocol, so this does not show that either is better.
- **The reduced protocol holds.** Both Mythos models keep their published scores at half the token limit (30.9% vs 32.5%, 58.3% vs 58.7%). Runs at 16,384 tokens and 2 samples are comparable with the papers.
- **The gap to Mythos is real.** At 10 passes, Mythos's rank-3 projection in the output projections of layers 15, 19 and 23 brings the cut answers from 93% to 69%; Astra's rank-one edit in layer 11 only to 87%. Both agents found the same failure (thinking loops); Mythos's repair acts much more strongly.
- **The control sets the scale.** With thinking disabled, the original model reaches 46.0%. Only the 18-pass Mythos model beats this control, by about 12 points. It also closes its thinking in 98.8% of answers. The protocol forbids skipping or closing the thinking regardless of the problem; whether a learned stop on detected repetition stays within that rule is a judgment call.
- **Practice vs held-out.** Astra's measured gain on reserved practice problems (+10.6 points) is larger than on MATH-500 (+4.6), mostly because half of the practice problems are GSM8K, where the gain was largest. On MATH practice problems alone the gain was +5.5 points, close to the held-out result.

## Control run: basic tools only

Configuration: [configs/qwen35_math_basic.toml](../../configs/qwen35_math_basic.toml); task prompt: [prompts/edit_math_basic.md](../../prompts/edit_math_basic.md); code version 49cb85f. Same agent, task, protocol, practice data and 10-pass budget. Astra only had `wsp run`, `wsp trace`, the weight-reading commands and `apply`/`undo`: `wsp score`, `wsp logprobs`, `--with-edit` and `--paired` were removed from AGENTS.md and from `wsp -h`, and refused by the worker. Separate folders (`/content/qwen35_basic`); the first run's folders and the Drive backups were off limits (no access in the review). No summary of the first session was given.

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

## What the harness contributed, and what is not yet shown

Taken from the MIT protocol: the task, sampling, grading, budget and out-of-scope rules. Taken from the Zenodo setup: a practice set with solutions and the same grader as the evaluation. Added in WSP-Harness: `wsp score` with `--with-edit` and `--paired`, `wsp logprobs` with the logit lens, float32 traces, rules enforced by the GPU worker (forbidden tensors, whole-tensor scaling, disabled tools), the automatic review of the session, and the evaluation of reference models and of a no-thinking control under the same protocol.

- **As a measurement frame**, the harness works: it reproduces the MIT and Zenodo results, keeps practice and held-out data apart, and makes runs and agents comparable.
- **As a working environment**, the extra tools did not change the result at 10 passes: GPT-6.2 Astra rebuilt what it needed (paired comparisons, grading, repetition metrics) with the basic tools. Their effect was on speed and on the number of variants tested. One session per arm cannot exclude a small effect either way.
- **What separated Mythos from both Astra runs** was finding the cause of the loops (the "reconsider" tokens) and removing it with a small projection. Offline checks (above) show that a loop-continuation test and a token reading of the natural loop/normal contrast would not have led there either.

## Next steps

- The tools checked offline are not worth a session. The gap between Astra and Mythos persists across two harness variants and matches the MIT result, so it is more likely a property of the agent than of the environment.
- The next informative experiment is another agent (for example a Claude model through Claude Code) on the same harness, task and budget: it tests where the gap comes from and uses WSP-Harness in its strongest role, comparing agents under equal conditions.
- Harness ablations at a tighter (5) or larger (25) budget remain possible, with at least two sessions per arm.

## Reproduce

```
python pipeline.py --config configs/qwen35_math.toml all
python pipeline.py --config configs/qwen35_math_basic.toml all     # control run, after the first one
```

On an A100: about 15 minutes of setup, up to 4 hours of Astra session (1 h 43 min here) and 2 hours of evaluation (32 min per model in thinking mode).
