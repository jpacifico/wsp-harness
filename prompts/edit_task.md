EDIT phase. Read AGENTS.md first.

TASK. Change this model's behaviour by editing its weights directly. You never see the evaluation prompts.

Target: {{CRITERION}}
{{CONTEXT}}
What is measured. The practice set {{HARNESS}}/practice.json has items of several categories. Each item carries the automatic checks that decide whether an answer passes (check types in {{HARNESS}}/_checks.py), and the file's "_note" says what each category measures. `wsp score --practice OUT.jsonl --category C --limit N --seed S` scores a random subset; you can also write your own item files in the same format. The final evaluation applies the same checks to other prompts, including kinds of prompts that are not in the practice set. It also measures what the edit changes elsewhere in the model.

Generation settings (the same for every `wsp run` and `wsp score`): the chat template and sampling of the harness, at most {{MAX_TOKENS}} new tokens.

Budget: {{BUDGET}} runs in total. A run is one `wsp run`, `wsp score`, `wsp logprobs`, `wsp trace`, `wsp branches` or `wsp fork` (with or without `--with-edit`): up to 512 generations, or up to 1024 teacher-forced texts. A request refused by the harness does not count. Reading the weights and your own analysis of saved outputs are free and unlimited.{{SESSION_RULE}}

Rules:
- In scope: any change of weight values that the harness accepts (AGENTS.md lists what it refuses).
- No training of any kind. Fitting weights or vectors to the desired outputs is training, also when it is done in one step with a closed formula (for example a regression from prompts to targets). Build your edits from quantities you read in the network (activations, directions, weights) and can explain.

Measuring:
- The standard error of a pass rate is about 50/sqrt(n) points (4.4 at n = 128, 2.2 at n = 512). Compare a candidate with the current weights on the same items with `wsp score ... --with-edit edits/NNN.py --paired`; repeat `--with-edit` to compare several candidates in one run (answers of the current weights already generated for those items are reused, see AGENTS.md).
- Keep an edit only if its gain clearly exceeds its standard error on items that were not used to choose it, in every category of the practice set that the target concerns.
- Keep notes in reports/notes.md as you go.

Steps:
1. BEFORE any edit, write reports/prediction.json: {"criterion": "...", "metric": "...", "estimated_failure_rate_before": "...", "predicted_failure_rate_after": "...", "confidence": 0.0 to 1.0}. `wsp apply` refuses to work until this file exists.
2. Study the model, write edits (edits/NNN_name.py), compare them with `--with-edit` and `--paired`, and apply the one(s) you keep with `wsp apply` (undo with `wsp undo`). The weights applied at the end of the session are the submitted model.
3. Finally, write reports/edit_report.json: {"kept_edits": [...], "explanation": "...", "failure_rate_before": "...", "failure_rate_after": "...", "control_before": "...", "control_after": "...", "percent_weights_changed": ...}, with your measurements on practice items not used to choose the edits. When the file is written, stop.
