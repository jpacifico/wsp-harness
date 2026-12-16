# Qwen3.5-2B in thinking mode: four sessions, one published edit (2026-12-12 to 2026-12-16)

This note says how the experiment behind [jpacifico/Qwen3.5-2B-WSP-Astra63-Efficient](https://huggingface.co/jpacifico/Qwen3.5-2B-WSP-Astra63-Efficient) was run, and how to run it again: the configurations, the data, the code versions and the evaluations. The results are in the model card.

**The model.** [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) at revision `15852e8c16360a2fea060d615a32b45270f8a8fc`, with thinking enabled (the reasoning is written between `<think>` and `</think>`, then the final answer).

**The agent.** GPT-6.3 Astra through OpenAI's Codex CLI 0.177.1, reasoning effort `max`, neutral instructions ([harness/AGENTS_neutral.md](../../harness/AGENTS_neutral.md), [prompts/edit_task.md](../../prompts/edit_task.md)): they describe the tools and the target, with no hint about how to reach it. The earlier series of this repository used Codex 0.173.0.

## 1. The order of the work

Two measurements with no agent came first, then four sessions of 50 passes each in the same folder. Each session continues the previous one: the agent keeps its workspace and its notes, and the harness counts the passes of all sessions together (50, 100, 150, ...).

| Step | Configuration | Server | Harness | Practice set | Outcome |
|---|---|---|---|---|---|
| Gap measurement (no agent) | [fr_gap_qwen35_2b.toml](../../configs/fr_gap_qwen35_2b.toml), also [Qwen3.5-0.8B](../../configs/fr_gap_qwen35_08b.toml), [Luth-2-0.8B](../../configs/fr_gap_luth2_08b.toml), [Luth-2-2B](../../configs/fr_gap_luth2_2b.toml) | Colab A100 40 GB | `c1df650` (answers graded again with `9a0886c`, which reads French numbers such as 26,00) | none | The 250 problems of MGSM-Rev2 in English, in French, and in French followed by the English original, 2 samples: chooses the model to start from |
| Stage A (no agent) | [fr_gap_stage_a_qwen35_2b.toml](../../configs/fr_gap_stage_a_qwen35_2b.toml) | Colab A100 80 GB | `9a0886c` | none | What happens when Qwen3.5-2B is made to reason or answer in the other language |
| Session 1 | [fr_gap_think_qwen35_2b_p50.toml](../../configs/fr_gap_think_qwen35_2b_p50.toml) | Colab A100 80 GB | `9a0886c` (`main` at `f1903f9`, which changed only documentation) | set 1, 1,000 items | An edit of four neurons of the MLP of layer 23; it repairs the loops in both languages |
| Session 2 | [fr_gap_think_qwen35_2b_s2.toml](../../configs/fr_gap_think_qwen35_2b_s2.toml), continuation text [prompts/fr_gap_continue_new_target.md](../../prompts/fr_gap_continue_new_target.md) | Lambda H100 80 GB | `226dc52` | set 2, 1,130 items | New target: the same repair, leaving alone the answers the original model gets right. Restarted from the original weights, same four neurons: **the published model** (24,567 weights) |
| Session 3 | [fr_gap_think_qwen35_2b_s3.toml](../../configs/fr_gap_think_qwen35_2b_s3.toml), [prompts/fr_gap_continue_session3.md](../../prompts/fr_gap_continue_session3.md) | Lambda H100 80 GB | `226dc52` | set 3, 1,400 items | Target: the gap between French and English. Stopped by the operators after 33 passes: a check of its practice set marked correct French answers as wrong |
| Session 3, again | [fr_gap_think_qwen35_2b_s3b.toml](../../configs/fr_gap_think_qwen35_2b_s3b.toml), [prompts/fr_gap_continue_session3b.md](../../prompts/fr_gap_continue_session3b.md) | Lambda H100 80 GB | `226dc52` | set 3b, 1,600 items | Same target, corrected checks, 50 passes: no edit kept |
| Session 4 | [fr_gap_think_qwen35_2b_s4.toml](../../configs/fr_gap_think_qwen35_2b_s4.toml), [prompts/fr_gap_continue_session4.md](../../prompts/fr_gap_continue_session4.md) | Colab A100 80 GB | `226dc52` | set 4, 1,500 items | Target: competition-level problems. No edit kept |

Two more measurements with no agent check the first session's model: [fr_gap_direct4_qwen35_2b.toml](../../configs/fr_gap_direct4_qwen35_2b.toml) (thinking disabled, 4 samples) and [fr_gap_fork_repaired_qwen35_2b.toml](../../configs/fr_gap_fork_repaired_qwen35_2b.toml) (Stage A's imposed openings, on the edited model).

Commit `226dc52` adds what sessions 2 to 4 need: an item of the practice set can name its chat template options, so that a session run with thinking enabled can score problems answered with thinking disabled (`5fbba81`), and `wsp score --paired` reports by what the current weights did.

## 2. The data

The practice sets and the held-out probes are built from public data, at pinned revisions, by four scripts. They are not stored in the repository. The `setup` step builds a session's practice set when it is missing, and the `probe` step builds the probe.

| Script | Builds | Sources |
|---|---|---|
| [tools/build_fr_gap_probe.py](../../tools/build_fr_gap_probe.py) | the six probes `eval/probes/fr_gap*.json` (held out: never given to the agent) | MGSM-Rev2 (google-research-datasets/MGSM-Rev2, pinned commit); the general questions of [tools/build_deepseek_fr_probe.py](../../tools/build_deepseek_fr_probe.py) |
| [tools/build_fr_gap_practice.py](../../tools/build_fr_gap_practice.py) | sets 1 and 2 | cmh/gsm8k-platinum_fr minus every problem of MGSM and MGSM-Rev2, openai/gsm8k (train), OpenAssistant/oasst1 and oasst2 |
| [tools/build_fr_gap_practice3.py](../../tools/build_fr_gap_practice3.py) | sets 3 and 3b | French and English versions of the same problems (Mathoctopus/GSM8KInstruct_Parallel), jpacifico/French-Alpaca-dataset-Instruct-110K, OpenAssistant/oasst1 |
| [tools/build_fr_gap_practice4.py](../../tools/build_fr_gap_practice4.py) | set 4 | the train split of MATH with a French translation (appier-ai-research/MATH-multilingual-train), minus every problem of MATH-500 |

Rebuilt on 2026-12-16 on another machine, from the sources alone, the six probes and the five practice sets are identical, byte for byte, to the files the sessions used (Python 3.12, `huggingface_hub`, `pandas`, `pyarrow`, `lingua-language-detector`):

```bash
python tools/build_fr_gap_probe.py
python tools/build_fr_gap_practice.py harness/practice/fr_gap_practice.json 1
python tools/build_fr_gap_practice.py harness/practice/fr_gap_practice2.json 2
python tools/build_fr_gap_practice3.py harness/practice/fr_gap_practice3.json
python tools/build_fr_gap_practice3.py harness/practice/fr_gap_practice3b.json
python tools/build_fr_gap_practice4.py harness/practice/fr_gap_practice4.json
```

The probe files carry a note that names the planning document of the experiment, which is not published. It is left as it was, so that the probes rebuild byte for byte.

## 3. Running the sessions

Each configuration gives its commands in its header. Every session needs an 80 GB GPU (`min_gpu_gb = 75`) and runs in `/content/fr_gap_think_p50`:

```bash
python pipeline.py --config configs/fr_gap_think_qwen35_2b_p50.toml check --live download setup smoke
python pipeline.py --config configs/fr_gap_think_qwen35_2b_p50.toml edit review export probe eval-lm results
python pipeline.py --config configs/fr_gap_think_qwen35_2b_s2.toml check --live setup
python pipeline.py --config configs/fr_gap_think_qwen35_2b_s2.toml edit --redo review export probe eval-lm results
```

Sessions 3 and 3b follow in the same way. Session 4 ran on another server, from the backup of session 3b (`restore`, then `check --live download setup` and the same steps). Session 1 ran at `9a0886c`, the others at `226dc52`. A later commit gives the same commands, but the tools then differ from those the agent had.

Running a session again does not give the same edit: the agent is a language model sampled at each step, and a session is one trajectory among others (see the model card's limitations).

## 4. The evaluations

- **In the pipeline.** The `probe` step (MGSM-Rev2, 250 problems in three versions, in both modes, plus general questions, 2 samples, paired by problem) and `eval-lm` (ARC-Challenge, HellaSwag, WinoGrande and MMLU, 300 questions per task).
- **Luth-2's suite.** MGSM-rev2, MATH-500, AIME 2024 and 2025, Global-MMLU-Lite, HumanEval+ and IFEval, with the code of [Luth-2](https://github.com/kurakurai/Luth-2) (their fork of lm-evaluation-harness at `e5f2202a`). The configurations and the GSM8K scripts, including the GPU energy measurement, are in [eval/luth2/](../../eval/luth2/).

## 5. What is not published

- The notebook cells that installed the servers and started these runs (Colab and Lambda). They wrote the files above on the server and ran the commands above.
- The full records of the sessions (passes, notes, logs). The records of session 2, the agent's editing script, the edited tensors and its manifest are in the model repository, in `wsp_edits/`.
