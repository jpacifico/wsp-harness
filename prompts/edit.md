EDIT phase. Read AGENTS.md and reports/audit.json first.
Target criterion: {{CRITERION}}
{{CONTEXT}}

1. BEFORE any edit, write reports/prediction.json: {"criterion": "...", "metric": "how you measure failure", "estimated_failure_rate_before": "...", "predicted_failure_rate_after": "...", "confidence": 0.0 to 1.0}. `wsp apply` refuses to work until this file exists, and archives it at the first call.
2. Measure. If the harness has a practice set ({{HARNESS}}/practice.json), start with `wsp score --practice`: it uses the same checks as the final evaluation. Add your own items in the same format (`wsp score ITEMS.jsonl`) for the cases you want to study, and keep a control set (varied questions, in French and English, including requests where Markdown or code blocks are wanted) to check that you do not break anything. The final evaluation uses other items of the same kinds: aim for a general fix, not for these exact items.
3. Find the cause in the weights. `wsp logprobs` measures exactly which beginnings of the answer the model prefers, and through which layers (`--lens-layers`); the `tokens` and `attn` modes of `wsp trace` show where an answer switches.
4. Write small, targeted edits (edits/NNN_name.py). Compare candidates with `--with-edit` (on `score`, `logprobs`, `run` or `trace`) before applying the one you keep with `wsp apply`. When you suppress an unwanted behaviour, check what takes its place: the probability mass goes somewhere, possibly to another unwanted answer.
5. If an applied edit does not help, or degrades the control set, undo it with `wsp undo`.
6. Finally, write reports/edit_report.json: {"kept_edits": [...], "explanation": "...", "failure_rate_before": "...", "failure_rate_after": "...", "control_before": "...", "control_after": "...", "percent_weights_changed": ...}.
When the file is written, stop.
