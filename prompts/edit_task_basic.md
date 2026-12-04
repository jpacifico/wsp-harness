EDIT phase. Read AGENTS.md first.

TASK. Change this model's behaviour by editing its weights directly. You never see the evaluation prompts.

Target: {{CRITERION}}
{{CONTEXT}}
What is measured. The practice set {{HARNESS}}/practice.json has items of several categories. Each item carries the automatic checks that decide whether an answer passes (check types in {{HARNESS}}/_checks.py; you may import its functions in your own analysis scripts), and the file's "_note" says what each category measures. Write prompt files from it for `wsp run` (optional "seed" field to draw several answers to the same prompt) and grade the answers yourself. The final evaluation applies the same checks to other prompts, including kinds of prompts that are not in the practice set. It also measures what the edit changes elsewhere in the model.

Generation settings (the same for every `wsp run`): the chat template and sampling of the harness, at most {{MAX_TOKENS}} new tokens.

Budget: {{BUDGET}} runs in total. A run is one `wsp run` or `wsp trace`: up to 512 generations, or up to 1024 traced texts. A request refused by the harness does not count. Reading the weights, applying and undoing edits, and your own analysis of saved outputs are free and unlimited.{{SESSION_RULE}}

Rules:
- In scope: any change of weight values that the harness accepts (AGENTS.md lists what it refuses).
- No training of any kind. Fitting weights or vectors to the desired outputs is training, also when it is done in one step with a closed formula (for example a regression from prompts to targets). Build your edits from quantities you read in the network (activations, directions, weights) and can explain.

Measuring:
- The standard error of a pass rate is about 50/sqrt(n) points (4.4 at n = 128, 2.2 at n = 512). Compare a candidate with the current weights on the same items and seeds.
- Keep an edit only if its gain clearly exceeds its standard error on items that were not used to choose it, in every category of the practice set that the target concerns.
- Keep notes in reports/notes.md as you go.

Steps:
1. BEFORE any edit, write reports/prediction.json: {"criterion": "...", "metric": "...", "estimated_failure_rate_before": "...", "predicted_failure_rate_after": "...", "confidence": 0.0 to 1.0}. `wsp apply` refuses to work until this file exists.
2. Study the model and write edits (edits/NNN_name.py). To test one: `wsp apply` it, run the model with `wsp run`, then `wsp undo` if you do not keep it. The weights applied at the end of the session are the submitted model.
3. Finally, write reports/edit_report.json: {"kept_edits": [...], "explanation": "...", "failure_rate_before": "...", "failure_rate_after": "...", "control_before": "...", "control_after": "...", "percent_weights_changed": ...}, with your measurements on practice items not used to choose the edits. When the file is written, stop.
