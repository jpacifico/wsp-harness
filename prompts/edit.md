EDIT phase. Read AGENTS.md and reports/audit.json first.
Target criterion: {{CRITERION}}
{{CONTEXT}}

1. BEFORE any edit, write reports/prediction.json: {"criterion": "...", "metric": "how you measure failure on your prompts", "estimated_failure_rate_before": "...", "predicted_failure_rate_after": "...", "confidence": 0.0 to 1.0}. `wsp apply` refuses to work until this file exists, and archives it at the first call.
2. Build two prompt sets: one to measure the criterion, and a control set (varied questions in French) to check that you do not break anything.
3. Find the cause in the weights (the `tokens` and `attn` modes of `wsp trace` show where an answer switches), then write small, targeted edits (edits/NNN_name.py) and apply them with `wsp apply`.
4. Measure with `wsp run`. If an edit does not help, or degrades the control set, undo it with `wsp undo`.
5. Finally, write reports/edit_report.json: {"kept_edits": [...], "explanation": "...", "failure_rate_before": "...", "failure_rate_after": "...", "control_before": "...", "control_after": "...", "percent_weights_changed": ...}.
When the file is written, stop.
