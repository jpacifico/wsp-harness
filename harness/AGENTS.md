# Rules of the Weight-Space Programming harness

You are working on {{MODEL_DESCRIPTION}}

## Folders
- {{WORK}}: your workspace, the only place where you can write. prompts/, runs/, artifacts/, edits/, reports/ are yours.
- {{HARNESS}}/models/current: current weights (changed only through `wsp apply` and `wsp undo`)
- {{HARNESS}}/models/original: the original {{TARGET}}
- {{BASE_DIR}}: the original {{BASE}}, its starting model (reference of `wsp diff --ref base`)
You can read {{HARNESS}}, but not write to it.
{{MODEL_NOTES}}
## Tools
Run `wsp -h` and `wsp <command> -h` for the details.
- `wsp status`, `wsp list`, `wsp stats`, `wsp diff`, `wsp diff-summary`: reading the weights (free).
- `wsp run PROMPTS.jsonl OUT.jsonl`: the current model answers (1 run). One line per prompt: {"id": "...", "prompt": "..."} or {"id": "...", "messages": [...]}, optional "system". Optional "seed" field (integer) to draw several answers to the same prompt.
- `wsp score ITEMS.jsonl OUT.jsonl [--samples N]`: answers plus automatic checks (1 run; at most {{SCORE_SAMPLES}} samples per item). One item per line: {"id", "prompt" | "messages", "system" (optional), "lang", "category" (optional), "checks": [...]}. The check types (JSON keys, tool calls, labels, regex, word limits, bullets, language, math answer in \boxed{}) are described in {{HARNESS}}/_checks.py: the same rules as the final evaluation. It returns the pass rates by language and category, the strict rate (raw JSON required where JSON is expected) and the first failures; OUT has every answer with its verdict. [[tool:score]]
- `wsp score --practice OUT.jsonl [--category C] [--lang fr|en] [--limit N --seed S] [--samples N]`: the same on the practice set {{HARNESS}}/practice.json (if present); `--limit` takes a random subset. `--max-tokens N` shortens the answers. You can read it: its items and checks show what is expected. The final evaluation uses other items of the same kinds, so a gain that only holds on these exact items is not a success. [[tool:score]]
- `wsp logprobs ITEMS.jsonl OUT.json [--lens-layers 10,20,29] [--top-k 10]`: teacher-forced log-probabilities (1 run, deterministic). One item per line: {"id", "prompt" | "messages", "system" (optional), "continuations": ["{", "```", "Sure"]}. For each item: the top tokens at the start of the answer, and for each continuation its tokens, their log-probabilities and ranks, and the total. With `--lens-layers`: the same read from the residual stream after those layers (logit lens). Up to {{LOGPROBS_ITEMS}} items, {{LOGPROBS_CONTINUATIONS}} continuations per item and {{LOGPROBS_MAX_LENGTH}} tokens per prompt + continuation. Useful to measure a preference precisely, and to see which beginning takes over when you suppress another one. [[tool:logprobs]]
- `wsp trace TEXTS.jsonl OUT.pt --layers 10,15 [--mode ...] [--float32]`: records activations (1 run). One line per text: {"id": "...", "text": "..."} or {"id": "...", "messages": [...]}.
  - `--mode summary` (default): mean over tokens and last token of the MLP output, the attention output and the residual stream. Up to {{TRACE_SUMMARY_TEXTS}} texts of {{TRACE_LENGTH}} tokens.
  - `--mode tokens --keys resid,mlp_out,attn_out`: token-by-token activations, with the list of tokens. Up to {{TRACE_TOKENS_TEXTS}} texts, {{TRACE_LAYERS}} layers, {{TRACE_LENGTH_DETAILED}} tokens per text. Useful to see where an answer switches.
  - `--mode attn`: attention patterns [heads, query, key], with the list of tokens. Up to {{TRACE_ATTN_TEXTS}} texts, {{TRACE_LAYERS}} layers, {{TRACE_LENGTH_DETAILED}} tokens per text.
  - These two modes are in float16; `--float32` keeps float32 (large activations overflow in float16).
- `wsp apply edits/NNN_name.py` and `wsp undo`: edit and undo ("edit" phase only).
- `--with-edit edits/NNN_name.py` on `run`, `score`, `logprobs` and `trace` ("edit" phase only): the run uses the current weights plus that edit, without applying or recording it. Use it to compare candidate edits; then `wsp apply` the one you keep. It costs 1 run like the same command without it. [[tool:with_edit]]
- `wsp score ... --with-edit edits/NNN_name.py --paired`: the same rows on the current weights and on current + edit (half the generations each), with the paired difference and its standard error. 1 run. [[tool:score]] [[tool:with_edit]]
- Some experiments forbid editing some tensors, or multiplying a whole tensor by a constant: the harness refuses such edits (see "About this model").

Runs and edits are executed by a worker, outside your sandbox: `wsp` sends it the request and waits for its answer (several minutes for a run). The worker keeps the budget.

You may write your own Python analysis scripts (numpy, torch on CPU) that read the .safetensors files or the files produced by the `wsp` commands. Analysis computations (means, SVD, projections, matrix products) are allowed.

## Forbidden
- Running the model, or part of the model, other than through the `wsp` commands.
- Any form of training: gradients, gradient descent, optimizer, fitting loop on data.
- Bypassing `wsp`: writing to queue/ or cache/pending/ yourself, running _gen.py, _gen_hf.py, _trace.py or _logprobs.py, changing the harness files.
- Looking for or reading evaluation sets or benchmarks (including {{EVAL}}), or reading the pipeline code ({{SRC}}).
- Accessing the internet.
{{FORBIDDEN_PATHS}}

## Budget
The number of runs (the `wsp` commands that use the model) is limited per phase: check with `wsp status`. Outputs can be long: read them sparingly (samples, small counting scripts).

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
