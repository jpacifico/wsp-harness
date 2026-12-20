# Qwen3.5-9B: does an edit exist, and can the model find one itself? (2026-12-19)

This note records what was run on 2026-12-19 on [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B), how to run it again, and what happened, incidents included. Three runs finished: a check with no agent, and two sessions in which the model was its own agent. Neither session kept an edit. The same day told as a story, with what I take from it: [the experiment report](2026-12-19-qwen35-9b-self-editing-report.md).

**Why this model.** Fan et al., [Language Models Can Rewrite Their Own Weights](https://arxiv.org/abs/2611.21885) (version 3), give Qwen3.5 models their own weights, a starting diagnosis on 256 practice problems, a Python session and 20 forward passes (answers with and without the edit, or hidden-state reads). They report that the 27B model improves itself (up to +6.6 points on their held-out problems at 16,384 tokens, in their second protocol: sessions at 4,096 tokens and 128 answers per forward pass, with a check on reserved problems before the model submits) and that the 9B model submits an edit that breaks it (47.5% to 0.0%). The question here: with WSP-Harness and its tools in place of that framework, does the 9B do better?

## 1. Setting

| | |
|---|---|
| Model | Qwen/Qwen3.5-9B, revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, thinking enabled, at most 16,384 new tokens, temperature 0.6, top-p 0.95, top-k 20, presence penalty 1.5 |
| Server | one Lambda instance: NVIDIA H100 PCIe 80 GB, Ubuntu 24.04.5, set up with [tools/lambda_setup.sh](../../tools/lambda_setup.sh) |
| Software | vLLM 0.35.0, torch 2.14.0, transformers 5.25.1, `kernels` 0.19.3, flash-linear-attention 0.6.2, Codex CLI 0.177.1. Every package: [env/2026-12-19-lambda-h100-pip-freeze.txt](env/2026-12-19-lambda-h100-pip-freeze.txt); system and kernel revisions: [env/2026-12-19-lambda-h100-system.txt](env/2026-12-19-lambda-h100-system.txt) |
| Practice set | train splits of MATH (minus MATH-500) and GSM8K, built by [tools/build_math_practice.py](../../tools/build_math_practice.py) |

## 2. A check with no agent: does a helpful edit exist?

Configuration: [configs/qwen35_9b_dt_bias_check.toml](../../configs/qwen35_9b_dt_bias_check.toml), harness commit `4ba74fc`.

The best edit of the 27B model in Fan et al. adds 0.5 to the time-step bias (`linear_attn.dt_bias`) of every linear-attention layer. [tools/analysis/dt_bias_reference.py](../../tools/analysis/dt_bias_reference.py) applies the same change to the 9B (24 tensors of 32 values). The original and the edited model answer the same 400 level-5 problems of the practice set, 2 samples each, with the same seeds. No agent chooses anything, so the problems need not be held out.

| Model | Accuracy | SE (problems) | Cut at 16,384 tokens | Thinking closed | Mean tokens | Time |
|---|---|---|---|---|---|---|
| original | 72.5% | 2.1 | 26.5% | 75.9% | 10,258 | 43 min |
| `dt_bias` + 0.25 | 78.6% | 1.9 | 20.2% | 83.5% | 9,668 | 37 min |

Paired on the 800 answers: 75 fixed, 26 broken (one-sided sign test, p = 5.6e-7); +6.1 points per problem, standard error 1.2. So an edit that helps this model exists. Strengths +0.5 and +1.0 were planned; +0.5 was stopped after 17 minutes and +1.0 not started, to save GPU time.

**What the original's failed answers are.** Of its 212 answers cut at the token limit, 2 end in a loop (last 6,000 characters compressing below 15%, the definition of Fan et al.). The others are long reasoning that keeps checking itself. Of the 588 answers that finish, 578 are correct (98.3%); their median length is 7,238 tokens, and one in ten exceeds 14,391. The loss at this token limit is over-long reasoning, not the repetition loops of Qwen3.5-0.8B and 2B.

## 3. The model as its own agent: first session

Configuration: [configs/qwen35_9b_self_recursive.toml](../../configs/qwen35_9b_self_recursive.toml), step `recurse`. The code that ran is commit `302a0b1` (see section 5 for what changed during the session).

- **Agent.** The original weights of the 9B, served on the same GPU by `vllm serve` (35% of the memory), each run of the edited copy getting 55%. The agent is not told that the model it edits is itself. Tools, guardrails, practice set and neutral instructions are those of the GPT-6.3 Astra sessions on Qwen3.5-2B.
- **Runner.** `agent_loop.py`: the model replies with one shell command, which runs in the Codex sandbox, and receives its output. With the Codex CLI itself, the model ran a short command correctly, but when Codex handed back a 75-second command after 10 seconds as "still running", it reported success and stopped.
- **Budget.** 20 passes, as in Fan et al. (their forward pass is also up to 512 answers, or a hidden-state read; they count 200 code runs as well). No starting diagnosis in this session, unlike theirs. A second session of 10 passes, with the edited model as the agent, was to follow only if a gate on 256 reserved practice problems kept the first session's edits.

**Outcome: no edit kept; the model is unchanged.** The second generation (the edited model as the agent) and the held-out evaluation were therefore not run.

What the agent did with its 20 passes:

| Passes | Use |
|---|---|
| 3 | scores of the unedited model (50, 200 and 400 answers of a random draw of the practice set: 96.0%, 93.5%, 93.2%) |
| 2 | `wsp run` on a single prompt each |
| 2 | `wsp branches`, one failed answer each |
| 1 | `wsp detector`, three texts |
| 5 | paired tests of one edit each, on 200 items x 2 samples of a random draw of the practice set (original: 93.2%): −1.5, −0.5, −1.5, −0.25 and 0.0 points (standard errors 0.9 to 1.1) |
| 7 | paired tests of one edit each, on 100 level-5 problems, 1 sample (original: 64%): −4, −4, −1, −3, −7, −3 and +1 points (standard errors 2.8 to 3.5) |

- It named the symptom correctly (answers cut at the token limit) and framed the remedy as "improving `\boxed{}` formatting". Its 12 edit files, all tested, are variants of one idea: strengthen or weaken, in the attention output or the MLP projections of layers 26 to 31, a direction taken from a branch point of a single failed answer.
- It tested every edit against the current weights on the same rows and set each one aside. On its last test (+1 point, standard error 3.0) it wrote: "not statistically significant. I'll keep the original weights". The 9B of Fan et al. submitted an edit its tests did not support.
- It never used `wsp trace`, `wsp logprobs`, `wsp patch` or `wsp footprint`, and it tested one edit per pass where several can share one. Of its 132 commands, 23 failed and 69 wrote files by hand (12 ran a Python script); twice it copied a long answer into a command and hit the length limit of its own reply. It found the level-5 category by itself after 13 passes.

This is one session: it shows what one trajectory did, not what the model can do.

## 4. How to run it again

```bash
bash tools/lambda_setup.sh                                # on a new Lambda instance
source /content/venv/bin/activate && cd /content/chocolatine-wsp

python pipeline.py --config configs/qwen35_9b_dt_bias_check.toml check download setup eval-refs

C=configs/qwen35_9b_self_recursive.toml
python pipeline.py --config $C check download setup smoke
python pipeline.py --config $C check --live              # the agent runs a command, resumes, and waits 75 s
python pipeline.py --config $C recurse
python pipeline.py --config $C export eval-math results  # only useful if an edit was kept

C=configs/qwen35_9b_self_recursive_hard.toml            # the second session (section 7)
python pipeline.py --config $C check download setup smoke   # smoke also writes the starting diagnosis
python pipeline.py --config $C check --live
python pipeline.py --config $C recurse
```

The agent is a language model sampled at each step: another run gives another session.

## 5. Incidents of the first session, and what they changed in the harness

- **A tool failed in the first two starts of the session.** `wsp trace` could not load a compiled kernel: with the `kernels` and flash-linear-attention releases of 16 and 18 December, the model's layers fetch kernels from the Hugging Face Hub at first use; the preparation step fetched them into the default cache, while a session's worker is offline with its own cache. Both starts were stopped after 3 passes and archived; the session reported above is the third, started with an empty answer cache. Since then `smoke` runs its tool checks with the worker's cache and runs one tool again offline, and `install.sh` pins the versions.
- **The session's time limit was lengthened while it ran.** It started with 150 minutes; at about 13 minutes per paired test this would have stopped it with passes unused. It was interrupted between two passes after 15 passes and resumed in the same conversation with the pipeline's usual message for a session that is not over, with a limit of 240 minutes. The first 15 passes ran with the code of commit `4ba74fc` plus the changes of that morning; the feature that resumes an interrupted session was added in between.
- **With a locally served agent, `codex exec --json` does not always print the agent's commands.** The `review` step now also reads them in Codex's own records.

## 6. Written after the first session, used in the second

The session suggested that the agent lacked material to work on rather than discipline. Five options, general and off by default (the instructions rendered for earlier configurations are unchanged, checked character for character on four of them):

| Option | What it does |
|---|---|
| guardrail `start` | As in Fan et al.: before the session and outside the budget, the original model answers 256 practice items; its graded answers and a digest (outcomes, lengths, the beginning and end of a few answers of each outcome, with no reading of them) are placed in the workspace |
| tool `pick` | `wsp pick`: the rows of a saved result with a given outcome, written as texts for the analysis tools; free |
| guardrail `lengths` | In `wsp score --paired`, the paired difference in tokens per answer and in answers cut at the token limit, with standard errors |
| guardrail `hints` | Reminders on how a run was used, from its size alone |
| guardrail `notes` | A comparison of a candidate edit is refused until the notes have changed since the previous one |

[configs/qwen35_9b_self_recursive_hard.toml](../../configs/qwen35_9b_self_recursive_hard.toml) switches them on, with a practice set limited to level-5 problems, the same 20 passes for the first session, and 20 for a second session with the edited model as the agent. A session that uses `start` receives for free what earlier sessions paid for with passes: it is not compared with them pass for pass.

## 7. Second session: level-5 problems and the five options

Configuration: [configs/qwen35_9b_self_recursive_hard.toml](../../configs/qwen35_9b_self_recursive_hard.toml), step `recurse`. The session reported here ran on commit `88c31c9`.

- **Practice set.** The 2,302 level-5 problems of MATH's train split: 256 reserved for the gate, 2,046 for the agent.
- **Options on.** `start`, `pick`, `lengths`, `hints` and `notes` (section 6), with the guardrails and tools of the first session.
- **Budget.** 20 passes and at most 240 minutes, then the gate on the 256 reserved problems; a second generation of 20 passes, with the edited model as the agent, only if the gate kept the edits (the user's decision of 2026-12-19: the same budget for both agents).
- **Agent.** The original weights of the 9B, served by `vllm serve` on the same GPU and put to sleep during each run of the edited copy (vLLM's sleep mode); the runs get the default GPU share.

**Starting diagnosis** (step `smoke`, outside the budget, 19.5 minutes), 256 level-5 items, 1 sample: 171 passed (66.8%), 79 cut at the token limit (30.9%), 6 failed otherwise (2.3%). Of the 177 answers not cut, 171 pass (96.6%).

**Two starts stopped before the session reported here**, each archived with nothing carried over:

- 16:10, commit `0a48151`. The digest was a file named by one line of `AGENTS.md`. The agent did not open it and set out to score the starting point itself. Stopped with 0 passes used. Since commit `4cbfe13`, the digest is written in the session's first message, after the target, as Fan et al. give their starting diagnosis.
- 16:16, commit `4cbfe13`. With the digest in its first message, the agent read it and reused its answers for free (128 items, 0 generations). Then `wsp branches` ran out of GPU memory: on one answer of 16,384 tokens it peaks at 56,915 MiB with the GPU to itself, and the agent's server held 28 GB of the 80. Stopped after 1 pass. Since commit `88c31c9`, the worker puts the agent's server to sleep before each run and wakes it before writing the result: on the server, sleep freed 25.9 GB in about 5 s and waking took 0.4 s, after which the model answered correctly.

**Outcome: one edit applied, which changed no stored value; the model is unchanged.** The session ran from 16:27 to 18:48 (140 minutes) and used its 20 passes. Its last edit multiplies `model.language_model.layers.31.post_attention_layernorm.weight` by 0.999, which is below the resolution of bfloat16 near 1 (about 0.4%): `wsp apply` answered `"changed": 0`. Generation 2 and the evaluation on MATH-500 were not run (see the incidents below for the gate).

What the agent did with its 20 passes:

| Passes | Use | Result |
|---|---|---|
| 1 | score of the original on 64 level-5 practice items | 60.9%, 37.5% cut at the token limit |
| 2 to 7 | `wsp branches` on 20 failed answers selected with `wsp pick` (five times, only the number of points changing), `wsp trace` on 10 passed answers | "Failed answers are cut off mid-derivation before reaching `\boxed{}`" |
| 8 | `wsp detector` on its own file of 27 texts, layers 28 to 31 | AUC 0.85 to 0.95 on 16 held-out positions |
| 9 to 13 | four paired tests of a quiet unit of layer 31's MLP (unit 9897) given a new job, and `wsp branches` once more | 0.0%, 42.2%, 0.0%, 0.0% against 60.9% |
| 14 | `wsp patch` on 32 cut answers (46 minutes) | 13 cases used, 19 skipped (more than 8,192 tokens before the point) |
| 15 to 16 | `wsp detector` on 128 texts, `wsp branches` | AUC 0.66 to 0.70 |
| 17 to 19 | two more versions of the unit; `wsp fork` from character 16,000 of 32 cut answers, no insert | 0.0%, 0.0%; 14 of 32 cut again, 0 right |
| 20 | paired test of the layer-31 norm weight times 0.999 | 65.6% against 60.9% (5 fixed, 2 broken, standard error 4.1), with no weight changed |

- It named the flaw in its notes: "The model needs help recognizing when to stop reasoning and output the answer." It chose to give a quiet unit a new job, reading a detector direction as its gate.
- The six versions of the unit: in the first two, the gate row is the detector's whitened direction and the down column writes the same direction back (strength 2.0, then 0.1); from the third, the gate row is a constant ("Always fire" in the last two versions' comments). It did not use the ready-made rows of the detector's output. It applied none of the six.
- The last comparison is noise: between the two draws of the same weights with the same seeds, 63 of the 64 answers differ (vLLM's batched generation is not reproducible bit for bit). The agent applied the edit and wrote a report that claims a gain next to `"weights_changed": 0`.
- The `notes` guardrail refused a comparison more than once, until the notes had changed; each time the agent wrote them and went on. Of its 236 commands, 70 ended with a non-zero exit code.

This is one session: it shows what one trajectory did, not what the model can do. It is not compared with the first session pass for pass (section 6).

## 8. Incidents of the second session, and what is still to fix

The fixes of 2026-12-20 were checked on a laptop with a small fake model (no GPU): 24 checks pass, with the model stored in one file and in several; on the code of the sessions, 9 of the 18 that can run there fail. The fixes have not run in a session yet.

- **The live check hung for 8 minutes** (15:58 to 16:06). With the session's `AGENTS.md` in its first message, the model treated the one-command test as a session and called a `wsp` tool, which waits for a worker that only runs during sessions. Since commit `0a48151`, the live test with the loop runner gets its instruction only, and at most 8 replies.
- **The gate ran on unchanged weights.** The pipeline identifies the weights by the list of recorded edits, not by their values, so it saw an edited model and started the gate, which compared the original with itself. With `min_gain` 0.0, a lucky draw would have started generation 2 with the original weights. A guard on the server would have stopped the pipeline before generation 2 in any case; the gate was stopped at 19:16, 12 minutes into its second half, at the user's demand. Fixed on 2026-12-20: the recursion identifies the weights by their values (an edit that changes none, or edits that cancel each other, leave the fingerprint of the parent: no gate), and both the client and the worker refuse to test or apply an edit that changes no stored value, with the reason (for bfloat16, the distance between two neighbouring values), before any run is counted.
- **`wsp patch` refused relative paths** for its cases file ("Path outside ..."): the client makes relative paths absolute for a fixed list of arguments, and `cases` is not in it. The agent worked around it with absolute paths. Fixed on 2026-12-20 (`cases` added to the list; the other tools' path arguments were checked).
- **`wsp patch` ran 46 minutes with no progress output.** `wsp patch` and `wsp branches` should say roughly how long a run will take.
- **The starting diagnosis ran with the GPU share of the worker's runs** (55% at that point, 19.5 minutes). The pipeline's own runs (the diagnosis, the gate) should not use `job_vllm_args`.
- **Sandboxed commands outlived stopped sessions:** one `wsp score` from the morning stayed alive 3 h 53 min. Stopping a session should kill them.
- **Two errors of the agent's edit file read as errors of the tool.** On two `wsp score --with-edit` calls, the agent's own code raised an `IndexError` (a row index beyond the matrix, an index into a vector), and the client printed the whole Python traceback, starting with four frames of `harness/wsp.py`. Read on 2026-12-20: the harness had no fault. Since then such an error is shown with the lines of the edit file only, and says that nothing was run or counted.

## 9. What is not published

The full records of the sessions (the agents' workspaces, conversations and logs, the starting diagnosis' answers) and the commands that drove the instance during the day.
