# Qwen3.5-9B: does an edit exist, and can the model find one itself? (2026-12-19)

This note records what was run on 2026-12-19 on [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B), how to run it again, and what happened, incidents included. Two runs finished: a check with no agent, and one session in which the model was its own agent. The session kept no edit.

**Why this model.** Fan et al., [Language Models Can Rewrite Their Own Weights](https://arxiv.org/abs/2611.21885) (version 3), give Qwen3.5 models their own weights, a Python session and 20 forward passes. They report that the 27B model improves itself (up to +6.6 points on their held-out problems) and that the 9B model submits an edit that breaks it (47.5% to 0.0%). The question here: with WSP-Harness in place of a bare Python session, does the 9B do better?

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

## 3. The model as its own agent

Configuration: [configs/qwen35_9b_self_recursive.toml](../../configs/qwen35_9b_self_recursive.toml), step `recurse`. The code that ran is commit `302a0b1` (see section 5 for what changed during the session).

- **Agent.** The original weights of the 9B, served on the same GPU by `vllm serve` (35% of the memory), each run of the edited copy getting 55%. The agent is not told that the model it edits is itself. Tools, guardrails, practice set and neutral instructions are those of the GPT-6.3 Astra sessions on Qwen3.5-2B.
- **Runner.** `agent_loop.py`: the model replies with one shell command, which runs in the Codex sandbox, and receives its output. With the Codex CLI itself, the model ran a short command correctly, but when Codex handed back a 75-second command after 10 seconds as "still running", it reported success and stopped.
- **Budget.** 20 passes, as in Fan et al. A second session of 10 passes, with the edited model as the agent, was to follow only if a gate on 256 reserved practice problems kept the first session's edits.

**Outcome: no edit kept; the model is unchanged.** The second session and the held-out evaluation were therefore not run.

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
bash tools/lambda_setup.sh qwen35-9b-self-edit            # on a new Lambda instance
source /content/venv/bin/activate && cd /content/chocolatine-wsp

python pipeline.py --config configs/qwen35_9b_dt_bias_check.toml check download setup eval-refs

C=configs/qwen35_9b_self_recursive.toml
python pipeline.py --config $C check download setup smoke
python pipeline.py --config $C check --live              # the agent runs a command, resumes, and waits 75 s
python pipeline.py --config $C recurse
python pipeline.py --config $C export eval-math results  # only useful if an edit was kept
```

The agent is a language model sampled at each step: another run gives another session.

## 5. Incidents, and what they changed in the harness

- **A tool failed in the first two starts of the session.** `wsp trace` could not load a compiled kernel: with the `kernels` and flash-linear-attention releases of 16 and 18 December, the model's layers fetch kernels from the Hugging Face Hub at first use; the preparation step fetched them into the default cache, while a session's worker is offline with its own cache. Both starts were stopped after 3 passes and archived; the session reported above is the third, started with an empty answer cache. Since then `smoke` runs its tool checks with the worker's cache and runs one tool again offline, and `install.sh` pins the versions.
- **The session's time limit was lengthened while it ran.** It started with 150 minutes; at about 13 minutes per paired test this would have stopped it with passes unused. It was interrupted between two passes after 15 passes and resumed in the same conversation with the pipeline's usual message for a session that is not over, with a limit of 240 minutes. The first 15 passes ran with the code of commit `4ba74fc` plus the changes of that morning; the feature that resumes an interrupted session was added in between.
- **With a locally served agent, `codex exec --json` does not always print the agent's commands.** The `review` step now also reads them in Codex's own records.

## 6. Written after the session, not yet used in a session

The session suggested that the agent lacked material to work on rather than discipline. Five options, general and off by default (the instructions rendered for earlier configurations are unchanged, checked character for character on four of them):

| Option | What it does |
|---|---|
| guardrail `start` | Before the session and outside the budget, the original model answers 256 practice items; its graded answers and a digest (outcomes, lengths, the beginning and end of a few answers of each outcome, with no reading of them) are placed in the workspace |
| tool `pick` | `wsp pick`: the rows of a saved result with a given outcome, written as texts for the analysis tools; free |
| guardrail `lengths` | In `wsp score --paired`, the paired difference in tokens per answer and in answers cut at the token limit, with standard errors |
| guardrail `hints` | Reminders on how a run was used, from its size alone |
| guardrail `notes` | A comparison of a candidate edit is refused until the notes have changed since the previous one |

[configs/qwen35_9b_self_recursive_hard.toml](../../configs/qwen35_9b_self_recursive_hard.toml) switches them on, with a practice set limited to level-5 problems, the same 20 passes for the first session, and 20 for a second session with the edited model as the agent. A session that uses `start` receives for free what earlier sessions paid for with passes: it is not compared with them pass for pass.

## 7. What is not published

The full records of the session (the agent's workspace, conversations and logs) and the commands that drove the instance during the day.
