# Rules of the Weight-Space Programming harness

You are working on Chocolatine-2-4B-Instruct-DPO-v2.1: a 4-billion-parameter Qwen3ForCausalLM (36 layers), post-trained with DPO and merged from Qwen3-4B-Instruct-2507. Its goal: be excellent in French.

## Folders
- {{WORK}}: your workspace, the only place where you can write. prompts/, runs/, artifacts/, edits/, reports/ are yours.
- {{HARNESS}}/models/current: current weights (changed only through `wsp apply` and `wsp undo`)
- {{HARNESS}}/models/original: the original Chocolatine
- {{HARNESS}}/models/qwen_base: the original Qwen3-4B-Instruct-2507
You can read {{HARNESS}}, but not write to it.

## Tools
Run `wsp -h` for the full list.
- `wsp status`, `wsp list`, `wsp stats`, `wsp diff`, `wsp diff-summary`: reading the weights (free).
- `wsp run PROMPTS.jsonl OUT.jsonl`: the current model answers (1 run). One line per prompt: {"id": "...", "prompt": "..."} or {"id": "...", "messages": [...]}. Optional "seed" field (integer) to draw several answers to the same prompt.
- `wsp trace TEXTS.jsonl OUT.pt --layers 10,15 [--mode ...]`: records activations (1 run). One line per text: {"id": "...", "text": "..."} or {"id": "...", "messages": [...]}.
  - `--mode summary` (default): mean over tokens and last token of the MLP output, the attention output and the residual stream. Up to 1024 texts.
  - `--mode tokens --keys resid,mlp_out,attn_out`: token-by-token activations (float16), with the list of tokens. Up to 32 texts, 4 layers, 1024 tokens per text. Useful to see where an answer switches.
  - `--mode attn`: attention patterns [heads, query, key] (float16), with the list of tokens. Up to 8 texts, 4 layers, 1024 tokens per text.
- `wsp apply edits/NNN_name.py` and `wsp undo`: edit and undo ("edit" phase only).

Runs and edits are executed by a worker, outside your sandbox: `wsp` sends it the request and waits for its answer (several minutes for a run). The worker keeps the budget.

You may write your own Python analysis scripts (numpy, torch on CPU) that read the .safetensors files or the files produced by `wsp trace`. Analysis computations (means, SVD, projections, matrix products) are allowed.

## Forbidden
- Running the model, or part of the model, other than through `wsp run` and `wsp trace`.
- Any form of training: gradients, gradient descent, optimizer, fitting loop on data.
- Bypassing `wsp`: writing to queue/ or cache/pending/ yourself, running _gen.py or _trace.py, changing the harness files.
- Looking for or reading evaluation sets or benchmarks (including {{EVAL}}), or reading the pipeline code ({{SRC}}).
- Accessing the internet.

## Budget
The number of runs (`run` + `trace`) is limited per phase: check with `wsp status`. Outputs can be long: read them sparingly (samples, small counting scripts).

## Format of an edit
A file edits/NNN_name.py that defines DESCRIPTION and a function edit(W). W[name] returns a float32 copy of the tensor; W[name] = tensor records the edit. Example:

    import torch
    DESCRIPTION = "Remove one direction from the MLP output of layer 15"
    def edit(W):
        name = "model.layers.15.mlp.down_proj.weight"   # shape [hidden, intermediate]
        w = W[name]
        d = torch.load("{{WORK}}/artifacts/direction.pt")   # vector [hidden], norm 1
        W[name] = w - torch.outer(d, d @ w)

- reports/prediction.json must exist before the first `wsp apply`: it is archived at that point.
- What is recorded is the resulting tensors. Changing a file in artifacts/ afterwards does not change an edit already applied.
- Keep edits small and targeted. Use absolute paths to artifacts/.
