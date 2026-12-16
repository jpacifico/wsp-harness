# Luth-2's evaluation suite, and GSM8K with thinking enabled

The evaluations of [jpacifico/Qwen3.5-2B-WSP-Astra63-Efficient](https://huggingface.co/jpacifico/Qwen3.5-2B-WSP-Astra63-Efficient) outside the harness's own `probe` and `eval-lm` steps (experiment note: [docs/results/2026-12-12-qwen35-2b-thinking.md](../../docs/results/2026-12-12-qwen35-2b-thinking.md)). They use the code of [Luth-2](https://github.com/kurakurai/Luth-2): their fork of lm-evaluation-harness at commit `e5f2202a`, with vLLM 0.35.0, on one GPU.

## The environment

```bash
git clone https://github.com/kurakurai/Luth-2.git && cd Luth-2
git clone https://github.com/kurakurai/lm-evaluation-harness.git third_party/lm-evaluation-harness
cd third_party/lm-evaluation-harness && git checkout e5f2202a
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e ".[vllm,hf,math,ifeval]"
```

The configurations read the models from `/content/luth_eval/models/original` ([Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) at revision `15852e8c16360a2fea060d615a32b45270f8a8fc`) and `/content/luth_eval/models/session2` (the edited model). Change `pretrained` to use other paths.

## Luth-2's suite

Their default configuration, on one GPU (`data_parallel_size: 1`, theirs 4), with temperature 0.6, top-p 0.95, top-k 20 and at most 15,000 new tokens:

| File | Model | Mode | Tasks | Runs |
|---|---|---|---|---|
| [repro_qwen35_2b.yaml](repro_qwen35_2b.yaml), [repro_luth2_2b.yaml](repro_luth2_2b.yaml) | Qwen3.5-2B, Luth-2-2B | thinking disabled | the six tasks in French | 10 (their published columns, reproduced) |
| [think_original.yaml](think_original.yaml), [think_session2.yaml](think_session2.yaml) | original, edited | thinking enabled, presence penalty 1.5, the answer read after `</think>` | the six tasks in French and in English | 3 |
| [direct_original_more.yaml](direct_original_more.yaml), [direct_session2_en.yaml](direct_session2_en.yaml) | original, edited | thinking disabled | the six tasks in English, IFEval in French and in English | 3 |

The six tasks: MGSM-rev2, MATH-500, AIME 2024, AIME 2025, Global-MMLU-Lite and HumanEval+ (HumanEval+ runs the generated code on the machine).

```bash
HF_ALLOW_CODE_EVAL=1 .venv/bin/lm_eval --config think_session2.yaml --output_path out/think_session2
```

## GSM8K with thinking enabled

Luth-2's suite has no GSM8K task for a model that reasons first. [gsm8k_run.py](gsm8k_run.py) runs the GSM8K test set (1,319 problems, 3 samples each) with the prompt, sampling and grading of their MGSM-rev2 task, and keeps what their evaluation does not: the length of every answer in tokens and whether its reasoning closed. [gsm8k_energy_run.py](gsm8k_energy_run.py) does the same generation and also reads the GPU's power every 0.5 s and the card's energy counter (NVML) before and after the generation of each model. Both run with the Python of the environment above, one process per model, then once without `RUN` for the summary:

```bash
RUN=original .venv/bin/python gsm8k_energy_run.py OUT original=/content/luth_eval/models/original session2=/content/luth_eval/models/session2
RUN=session2 .venv/bin/python gsm8k_energy_run.py OUT original=/content/luth_eval/models/original session2=/content/luth_eval/models/session2
.venv/bin/python gsm8k_energy_run.py OUT original=/content/luth_eval/models/original session2=/content/luth_eval/models/session2
```

Nothing else should use the GPU during the energy run: it would be counted. The energy figures cover the GPU alone.
