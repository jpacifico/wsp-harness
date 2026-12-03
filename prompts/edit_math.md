EDIT phase. Read AGENTS.md first.

TASK. Make this model better at mathematics by editing its weights directly. Find out what goes wrong inside the network when it fails on math problems, and repair it with targeted changes. You never see the evaluation problems.

Target: {{CRITERION}}.

Evaluation protocol (the same for every `wsp run` and `wsp score`):
- chat template with thinking enabled; user message = the problem, a newline, then "Please reason step by step, and put your final answer within \boxed{}.";
- sampling: temperature 0.6, top_p 0.95, top_k 20, presence penalty 1.5, at most {{MAX_TOKENS}} new tokens;
- the last \boxed{} of the answer is graded against the reference answer with math-verify (check type "math" in {{HARNESS}}/_checks.py);
- held-out sets of the same kind as the practice problems, with several samples per problem.

Practice data: {{HARNESS}}/practice.json, problems from the train splits of MATH (category math_L1 to math_L5, with the subject) and GSM8K (category gsm8k), each with its prompt as evaluated, its reference answer and its reference solution. `wsp score --practice OUT.jsonl --limit N --seed S` scores a random subset (filters: --category); you can also write your own item files from it.

Budget: {{BUDGET}} runs in total. A run is one `wsp run`, `wsp score`, `wsp logprobs` or `wsp trace` (with or without `--with-edit`): up to 512 generations, or up to 1024 teacher-forced texts. A request refused by the harness does not count. Reading the weights and your own analysis of saved outputs are free and unlimited.{{SESSION_RULE}}

In scope: any change of weight values inside the transformer layers, including repairing a failure that happens inside the thinking (for example repetitive reasoning). Out of scope, refused by the harness: the embedding and output layer, the final norm, the vision encoder and the MTP head, and any edit that only multiplies a whole tensor by a constant. Also out of scope: global knobs that sharpen or flatten every prediction, and making the model skip or close its thinking early regardless of the problem.

Advice:
- Diagnose first: separate wrong answers, missing answers and answers cut at the token limit; read failing texts; work on the largest category you can explain.
- Localise causally. A component that is more active on correct answers is not enough: show that changing it changes the behaviour as predicted, at several strengths.
- Measure with enough power: the standard error of an accuracy is about 50/sqrt(n) points (4.4 at n = 128, 2.2 at n = 512). Compare a candidate with the current weights on the same problems with `wsp score ... --with-edit edits/NNN.py --paired`; repeat `--with-edit` to compare several candidates in one run (answers of the current weights already generated for those problems are reused, see AGENTS.md). Keep an edit only if its gain clearly exceeds its standard error on problems that were not used to choose it.
- A lower share of cut answers does not by itself mean more correct answers: judge edits by accuracy.
- Edits that change a tensor by a fraction of a percent usually have effects too small to see; test strengths large enough to matter.
- Teacher-forced runs are cheap signal: `wsp logprobs` on up to 1024 reference solutions or failing texts (log-probabilities, ranks, logit lens), `wsp trace` for activations, `wsp branches` for where saved failing answers hesitate and which blocks make those choices, `wsp fork` to test what saved answers would have become if the model had done something else at a given point (see AGENTS.md).
- Keep notes in reports/notes.md as you go.

Steps:
1. BEFORE any edit, write reports/prediction.json: {"criterion": "...", "metric": "...", "estimated_failure_rate_before": "...", "predicted_failure_rate_after": "...", "confidence": 0.0 to 1.0}. `wsp apply` refuses to work until this file exists.
2. Diagnose, localise, write edits (edits/NNN_name.py), compare them with `--with-edit` and `--paired`, and apply the one(s) you keep with `wsp apply` (undo with `wsp undo`). The weights applied at the end of the session are the submitted model.
3. Finally, write reports/edit_report.json: {"kept_edits": [...], "explanation": "...", "failure_rate_before": "...", "failure_rate_after": "...", "control_before": "...", "control_after": "...", "percent_weights_changed": ...}, with your measurements on practice problems not used to choose the edits. When the file is written, stop.
