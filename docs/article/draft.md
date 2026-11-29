<!--
DRAFT for a Hugging Face community article. Not for publication as is.
Placeholders: [TODO ...]. Decisions for the author: [DECISION ...].
Numbers come from docs/results/2026-11-28-qwen35-math-calibration.md and the runs repo; keep them in sync.
-->

# Where does a reasoning loop start? Branch-point attribution for weight-space programming

*[DECISION: author line, affiliation, date]*

**TL;DR**

- We built **WSP-Harness**, an open harness for *weight-space programming* (WSP): an LLM agent edits a model's weights directly, without training, under a fixed budget of model runs. On the Qwen3.5-0.8B / MATH task of MIT CSAIL's *Sparks of Weight-Space Programming*, it reproduces the published scores of GPT-6 Astra and Claude Mythos 5.1 at half the token budget.
- Giving the agent (GPT-6.2 Astra) more analysis tools **did not help** at 10 passes: 13.1% with the full toolset, 15.0% with the basic tools. The 10-pass Mythos edit reaches 30.9%.
- We tested candidate tools **offline, on saved outputs**, before spending GPU time. Two plausible tools failed. One of them ranked edits in the reverse order of their real effect.
- One idea passed: find where loops **branch** (high-entropy positions), see what the model hesitates between, and split that choice exactly across attention and MLP blocks. It points to the token " Wait" and to attention layers 15, 19 and 23.
- The edit built mechanically from that output, with no tuning, reaches **36.1% on MATH-500**, against 30.9% for Mythos at 10 passes (+5.2 points on the same problems, SE 1.4). It cost about 2 passes. [TODO: blind agent session, side effects, second case, see sections 6 and 7.]

## 1. Weight-space programming

A model's behaviour lives in its weights. The usual way to change it is more training. *Weight-space programming* is different: an agent reads the weights and activations of a model, forms a hypothesis about the mechanism behind a failure, and writes a small, explicit edit, such as removing a direction from a projection matrix:

```
W' = W − u (uᵀ W)        # the layer can no longer write along u
```

No gradients and no fitting loop are involved. The edit is a formula in a Python file, and usually touches a fraction of a percent of the weights.

MIT CSAIL's blog post [*Sparks of Weight-Space Programming*](https://rikiyat.github.io/blog/weight-space-programming/) introduced the setting. One of its tasks uses **Qwen3.5-0.8B in thinking mode on competition math**. The model fails most problems for one reason: its reasoning loops until the token limit, while the answers that do finish are almost always correct. An agent must repair this under a budget of **passes**, each pass being up to 512 generations or 1,024 teacher-forced texts. Reading weights and analysing saved outputs is free. GPT-6 Astra reached 12.3% on MATH-500 at 10 passes, from 7.9%. A later report with Claude Mythos 5.1 ([Zenodo 10.5281/zenodo.24036187](https://doi.org/10.5281/zenodo.24036187)) reached 32.5% at 10 passes and 58.7% at 18.

The 10-pass Mythos edit is strikingly small. It is a rank-3 projection, W ← (I − UUᵀ)W, with the same 3-dimensional subspace U in the attention output projection (`o_proj`) of layers 15, 19 and 23. That subspace carries 0.2–0.3% of what those layers write. Read through the unembedding, it is the "reconsider" direction: *Wait*, *Actually*, *But*, *However*.

We wanted to know two things. Can the setting be reproduced and measured reliably? And why does one agent find this edit when another does not?

## 2. WSP-Harness

WSP-Harness runs an agent (here GPT-6.2 Astra through the Codex CLI) in a sandbox, next to a GPU worker that runs outside it:

- **Every model run and every edit goes through the worker.** It keeps the budget and refuses forbidden tensors (embeddings and output layer, final norm, vision and MTP heads) and whole-tensor rescaling. It records each edit and each tried candidate.
- **The agent gets practice data, the evaluation never.** 14,969 problems from the MATH and GSM8K train splits, with solutions and the same grader as the evaluation, MATH-500 problems removed. MATH-500 is never shown.
- **An automatic review** re-reads every command and script of the session for rule breaches.
- **The evaluation** covers the original, the edited model, a no-thinking control and published edits under the same protocol, paired by problem and sample.

**Protocol.** Same model revision, prompt, sampling (temperature 0.6, top-p 0.95, top-k 20, presence penalty 1.5), grader (last `\boxed{}`, math-verify), out-of-scope rules and budget as the MIT study. To fit one Colab A100 session, we halved the token limit (16,384 instead of 32,768) and the samples (2 per MATH-500 problem, 1,000 answers).

| MATH-500 | Published (32k tokens, 4 samples) | WSP-Harness (16k tokens, 2 samples) |
|---|---|---|
| Original | 7.9% (MIT), 7.3% (Zenodo) | 8.5% |
| GPT-6 / 6.2 Astra, 10 passes | 12.3% | 13.1% |
| Claude Mythos 5.1, 10 passes | 32.5% | 30.9% |
| Claude Mythos 5.1, 18 passes | 58.7% | 58.3% |
| Original, thinking disabled | n/a | 46.0% |

The published scores are reproduced within 2 points at half the tokens.

[DECISION: code availability. The repository is private today. An article that claims a harness should link the code, or say plainly that it is not released.]

## 3. More tools did not help the agent

Our first session gave Astra the basic tools plus three more: paired scoring of a candidate edit against the current weights, teacher-forced log-probabilities with a logit lens, and `--with-edit` (try an edit on any run without applying it). The control session removed the extra tools. The agent, task and budget were the same.

| MATH-500 (16k tokens, 1,000 answers) | Accuracy | Cut at the limit | Fixed / broken vs original |
|---|---|---|---|
| Original | 8.5% | 92.8% | |
| Astra, full tools | 13.1% | 87.1% | 71 / 25 |
| Astra, basic tools | 15.0% | 86.3% | 101 / 36 |

The two sessions are not distinguishable (+1.9 points, paired SE about 1.1). The extra tools made the session faster, but did not change the outcome.

What did differ was *where* the agents looked.
- **Astra.** Both sessions diagnosed the loops correctly and fell for the same false lead: two copy heads that retrieve earlier text but do not cause the loops. Both then edited the *state of being in a loop*: a rank-one correction at layer 11, or at layers 15 and 19. These directions are nearly orthogonal to Mythos's subspace (cosine 0.03 to 0.12).
- **Mythos.** It edited the *token that restarts the reasoning*.

## 4. Checking tools offline before spending a GPU session

A session plus its evaluation costs a few hours of A100 time. Before building new tools for the agent, we checked each candidate on a laptop (Apple M4) against saved outputs of the original model. We teacher-forced 256 diagnosis answers from the first session through four weight sets: the original, both Astra edits and the Mythos edit.

**A "does the edit break loops in progress?" test ranks edits backwards.** It measures the log-probability of the next 64 tokens of a loop, under each edit.

| Weights | Change on loop windows | Real MATH-500 |
|---|---|---|
| Astra, full tools | −1.10 | 13.1% |
| Astra, basic tools | −0.03 | 15.0% |
| Mythos, 10 passes | −0.02 | 30.9% |

The Mythos edit barely touches a loop that is already running: it acts *before* the loop. A tool built on this signal would have steered an agent to the wrong edits.

**A blind token reading of the loop/normal contrast shows nothing.** The mean attention output on loop windows minus normal windows, read through the unembedding at every layer, gives no readable tokens. Its overlap with the Mythos subspace is 0.03 to 0.18.

Both tools were dropped.

## 5. Branch points and direct logit attribution

**The idea.** A loop is mostly predictable, except at a few positions where the model could go either way: continue, or restart. Those *branch points* are where a behaviour is decided. At each one we ask three things: what was the choice, what was the competitor, and which blocks of the network tipped the balance.

**The method** (`wsp branches`, one teacher-forced pass):

1. **Select positions.** In each saved text, keep the 3% highest-entropy positions of a region (here: after the loop onset, and, as a control, finished correct answers). No token is specified in advance.
2. **Record the choice.** At each position, note the token taken *a*, its strongest competitor *b*, and their probabilities.
3. **Split the gap across blocks.** The residual stream before the final norm is the embedding plus the outputs of every attention (or Gated DeltaNet) block and every MLP block. With the final RMSNorm scale frozen at that position, the logit gap is an exact sum of one term per block:
   ```
   logit(a) − logit(b) = Σ_blocks  (E[a] − E[b]) · ( (1 + g) ⊙ out_block / rms(h) )
   ```
   We check the sum against the model's own final state.
4. **Export directions.** Return the token directions (E[t] − mean E, through the norm gain) and the pair directions, ready for an edit.

**What it finds on Qwen3.5-0.8B** (22 finished answers, 40 looping answers; 911 branch points inside loops, 3,512 in finished answers):

- **" Wait" stands out.** It is the choice or the competitor at **22%** of branch points inside loops, against 3% in finished answers. The most frequent pairs are If/Wait, But/Wait, Wait/Let, Wait/So and Wait/Okay.
- **The blocks that push the choice are Mythos's layers.** Mean contribution to the logit gap at loop branch points: attention of layer **15** (+1.27), **23** (+0.88) and **19** (+0.47). Where " Wait" is emitted inside a loop: attention of layer 19 (+3.11), 15 (+1.55) and 23 (+1.07). Layer 11, where Astra edited, contributes +0.13.
- **The direction is Mythos's.** The " Wait" unembedding direction lies almost entirely inside the Mythos subspace: overlap **0.90**, against 0.05 for a random direction.

**The edit.** Remove the " Wait" direction u from the attention output projection of the three named layers:

```
W_o ← (I − u uᵀ) W_o,   u = normalised (1 + g) ⊙ (E[" Wait"] − mean_t E[t]),   layers 15, 19, 23
```

There is no strength to tune. Each tensor changes by about 3% (Mythos: 4.6–5.7%). The cosine between the two weight changes is 0.39 to 0.53, since Mythos removes two more dimensions.

**Results.** First, a check on the laptop: 32 practice problems at 8,192 tokens. The original solves 3, this edit 9, Mythos 8. Then the full protocol on Colab:

| MATH-500 (16k tokens, 1,000 answers) | Accuracy | SE (problems) | Cut at the limit | Thinking closed |
|---|---|---|---|---|
| Original | 8.5% | 1.1 | 92.8% | 7.2% |
| Mythos 5.1, 10 passes | 30.9% | 1.8 | 68.5% | 31.8% |
| **" Wait" projection, branch-point attribution** | **36.1%** | 1.9 | 62.5% | 38.6% |
| Mythos 5.1, 18 passes | 58.3% | 2.0 | 19.8% | 98.8% |

- **Against the original:** 284 answers fixed, 8 broken.
- **Against the Mythos 10-pass edit, on the same problem × sample pairs:** +5.2 points (SE 1.4, clustered by problem). 126 answers are right only with this edit, 74 only with Mythos's.
- **Cost in passes:** the 256 diagnosis answers (1 generation pass) and the attribution (1 teacher-forced pass).

**What else we learned.**
- **The good edit acts before the loop.** On teacher-forced text, both the Mythos edit and ours lower p(" Wait") most just before a loop starts (−1.62 and −3.33 in log-probability), less inside a loop. Both Astra edits act mainly inside the loop.
- **A selective trigger is not available.** We tried to keep the "useful" Waits and cut only those that start a loop. In our data, a linear probe on the residual stream does not separate the two better than position and recent repetition do (AUC 0.77 against 0.75 within the same answers). The unconditional edit is the practical one.
- **Removing "Wait" is not enough on its own.** About 62% of answers still reach the limit, so the remaining loops go through other tokens. Applying the same procedure again to the remaining loops is the obvious next step.

## 6. Does an agent find it without knowing the answer?

The procedure above was designed by someone who knew that the Mythos edit removes a "Wait" subspace. It shows that the tool *can* lead to a strong edit, not that an agent *would* use it that way.

To test this, `wsp branches` is now part of the harness. Its description in the agent's rules explains the method, how to read the output, its limits, and a worked example on an unrelated problem (a model that switches language mid-answer). It contains no hint about math, loops or "Wait". We ran a third Astra session with the full tools plus `wsp branches`. The task, budget and protocol were the same.

[TODO: results of the session (configs/qwen35_math_branches.toml, started 2026-11-29). Did Astra use `wsp branches`? On which texts? What did it find, and what did it edit? MATH-500 accuracy, paired against the original and against the attribution edit.]

## 7. Side effects, ablations and a second case

[TODO before publication]
- Side effects: original vs edited on GSM8K test, a general benchmark (e.g. MMLU subset), and answers with thinking disabled.
- Ablations: a single layer (15, 19 or 23) vs the three; " Wait" alone vs " Wait" + " But" (+ " Actually"); a random direction with the same norm as a control.
- A second case, with the procedure fixed in advance: another model that loops in thinking mode, or another failure. Run `wsp branches` blind, build the edit mechanically, evaluate.
- Optional: the published protocol (32,768 tokens, 4 samples) for the attribution edit.

## 8. Limitations

- **Hindsight.** See section 6. Until a blind session or a second case confirms it, the attribution edit is a demonstration that the information is reachable from branch points, not evidence that agents will reach it.
- **One session per arm.** Agent sessions vary. A single run per condition cannot exclude small effects either way.
- **Reduced protocol.** 16,384 tokens and 2 samples. It reproduces the published scores but is not identical to the papers' protocol.
- **Direct effects only.** The attribution counts what each block writes straight into the logit gap, not what it does through later blocks. A block with a large negative term may be compensating for another.
- **One model, one task.** Qwen3.5-0.8B in thinking mode on math.
- **Infrastructure.** One of our Colab A100 servers computed wrong results in Triton kernels: a vector addition was wrong, and vLLM crashed with an illegal memory access. The harness now tests GPU computations before any run.

## 9. Reproduce

[DECISION: public repository or not; Hugging Face model repo for the attribution edit.]

- Harness and pipeline: `pipeline.py --config configs/qwen35_math.toml all`; control: `configs/qwen35_math_basic.toml`; branches session: `configs/qwen35_math_branches.toml`.
- Offline checks: `tools/analysis/` (`offline_checks.py`, `restart_checks.py`, `wait_edit.py`, `mac_generate.py`).
- The attribution edit is built from the original weights by `tools/analysis/wait_edit.py build OUT 15,19,23 ĠWait`, and evaluated with `pipeline.py --config configs/qwen35_math.toml eval-refs`.

## References

- MIT CSAIL, *Sparks of Weight-Space Programming*, November 2026. https://rikiyat.github.io/blog/weight-space-programming/
- Claude Mythos 5.1 weight-space edits of Qwen3.5-0.8B, Zenodo, doi:10.5281/zenodo.24036187; model: keyvan-ai/Mythos-WSP-Qwen3.5-0.8B (revision 4925d718).
- Qwen3.5-0.8B, revision 2fc0636.
- [TODO: related work worth citing: direct logit attribution and logit lens; steering vectors / activation addition; "wait" tokens as a rethink signal (s1); Interpretable weight-space programming (arXiv 2611.18114); Weight-Space Micromachines (papail.io); Sketchpad (arXiv 2611.04434).]
