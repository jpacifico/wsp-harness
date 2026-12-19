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
- Before this session and outside your budget, the original model answered a sample of the practice set under the generation settings of `wsp run`: {{WORK}}/start/digest.md describes its answers (outcomes, lengths, the beginning and end of a few answers of each outcome), start/answers.jsonl holds every row with its check result, and start/items.jsonl the items. `wsp score start/items.jsonl OUT.jsonl` reuses these answers without using a run. [[guard:start]]
- `wsp run PROMPTS.jsonl OUT.jsonl`: the current model answers (1 run). One line per prompt: {"id": "...", "prompt": "..."} or {"id": "...", "messages": [...]}, optional "system". Optional "seed" field (integer) to draw several answers to the same prompt.
- `wsp score ITEMS.jsonl OUT.jsonl [--samples N]`: answers plus automatic checks (1 run; at most {{SCORE_SAMPLES}} samples per item). One item per line: {"id", "prompt" | "messages", "system" (optional), "lang", "category" (optional), "checks": [...]}; an item can also carry "chat_template_kwargs" (chat template options for this item only, e.g. {"enable_thinking": false} to answer it with thinking disabled; sampling and length limit unchanged). The check types (JSON keys, tool calls, labels, regex, word limits, bullets, language, math answer in \boxed{}) are described in {{HARNESS}}/_checks.py: the same rules as the final evaluation. It returns the pass rates by language and category, the strict rate (raw JSON required where JSON is expected) and the first failures; OUT has every answer with its verdict. [[tool:score]]
- `wsp score --practice OUT.jsonl [--category C] [--lang fr|en] [--limit N --seed S] [--samples N]`: the same on the practice set {{HARNESS}}/practice.json (if present); `--limit` takes a random subset. `--max-tokens N` shortens the answers. You can read it: its items and checks show what is expected. The final evaluation uses other items of the same kinds, so a gain that only holds on these exact items is not a success. [[tool:score]]
- `wsp pick RESULTS.jsonl OUT.jsonl [--where passed|failed|failed-cut|failed-not-cut|cut|not-cut|all] [--category C] [--model current|edited] [--limit N --seed S]`: the rows of a saved `wsp score` or `wsp run` result that have a given outcome, written as texts for the analysis tools ({"id", "prompt" | "messages", "response"}; ready for `wsp trace`, `wsp branches` and `wsp footprint`, and to be completed with marks or points for `wsp detector`, `wsp patch` and `wsp fork`). Free: no run is used. It prints how many rows of the file have each outcome ("failed-cut": failed with an answer cut at the token limit). Use it rather than copying answers by hand. [[tool:pick]]
- `wsp logprobs ITEMS.jsonl OUT.json [--lens-layers 10,20,29] [--top-k 10]`: teacher-forced log-probabilities (1 run, deterministic). One item per line: {"id", "prompt" | "messages", "system" (optional), "continuations": ["{", "```", "Sure"]}. For each item: the top tokens at the start of the answer, and for each continuation its tokens, their log-probabilities and ranks, and the total. With `--lens-layers`: the same read from the residual stream after those layers (logit lens). Up to {{LOGPROBS_ITEMS}} items, {{LOGPROBS_CONTINUATIONS}} continuations per item and {{LOGPROBS_MAX_LENGTH}} tokens per prompt + continuation. Useful to measure a preference precisely, and to see which beginning takes over when you suppress another one. [[tool:logprobs]]
- `wsp trace TEXTS.jsonl OUT.pt --layers 10,15 [--mode ...] [--float32]`: records activations (1 run). One line per text: {"id": "...", "text": "..."} or {"id": "...", "messages": [...]}.
  - `--mode summary` (default): mean over tokens and last token of the MLP output, the attention output and the residual stream. Up to {{TRACE_SUMMARY_TEXTS}} texts of {{TRACE_LENGTH}} tokens.
  - `--mode tokens --keys resid,mlp_out,attn_out`: token-by-token activations, with the list of tokens. Up to {{TRACE_TOKENS_TEXTS}} texts, {{TRACE_LAYERS}} layers, {{TRACE_LENGTH_DETAILED}} tokens per text. Useful to see where an answer switches.
  - `--mode attn`: attention patterns [heads, query, key], with the list of tokens. Up to {{TRACE_ATTN_TEXTS}} texts, {{TRACE_LAYERS}} layers, {{TRACE_LENGTH_DETAILED}} tokens per text.
  - These two modes are in float16; `--float32` keeps float32 (large activations overflow in float16).
  - A line can also be {"id", "prompt" | "messages", "response"}: a prompt and a saved answer, read as the model produced it (the lines written by `wsp pick`). [[tool:pick]]
- `wsp branches TEXTS.jsonl OUT.json [--next TOKENS] [--share F] [--points N]`: where saved texts hesitate, between which tokens, and which blocks of the network make the choice (1 run, deterministic, no generation). Up to {{BRANCHES_TEXTS}} texts of {{BRANCHES_LENGTH}} tokens and {{BRANCHES_POINTS}} positions per text. See "Finding where a behaviour is decided" below. [[tool:branches]]
- `wsp fork FORKS.jsonl OUT.jsonl [--max-tokens N]`: continue saved texts from a chosen point, after an optional imposed text, and grade the result (1 run). Up to {{FORK_ROWS}} forks. See "Testing what would have happened" below. [[tool:fork]]
- `wsp detector TEXTS.jsonl OUT.json --layers 20,23 [--every N]`: whether the network's own state tells the positions you mark from the others, and at which threshold (1 run, deterministic, no generation). Up to {{DETECTOR_TEXTS}} texts of {{DETECTOR_LENGTH}} tokens and {{DETECTOR_LAYERS}} layers. See "Telling positions apart" below. [[tool:detector]]
- `wsp footprint TEXTS.jsonl OUT.json --with-edit edits/NNN_name.py`: where a candidate edit changes what the model would write: at the positions where it is meant to act, if you mark them, and on texts it should leave alone (1 run, deterministic, no generation). Up to {{FOOTPRINT_TEXTS}} texts of {{FOOTPRINT_LENGTH}} tokens. `--with-edit` can be repeated to see several candidates on the same texts in one run (one result per candidate, OUT.1.json, OUT.2.json, ...); texts of several kinds can go in one file with a "group" field. See "Seeing where an edit acts" below. [[tool:footprint]]
- `wsp patch CASES.jsonl OUT.json [--with-edit edits/NNN_name.py]`: which blocks change a decision when they are given what they compute at a reference point (1 run, deterministic, no generation). Up to {{PATCH_CASES}} cases of {{PATCH_LENGTH}} tokens before each point. See "Finding what acts upstream" below. [[tool:patch]]
- `wsp apply edits/NNN_name.py` and `wsp undo`: edit and undo ("edit" phase only).
- `--with-edit edits/NNN_name.py` on `run`, `score`, `logprobs`, `trace`, `branches` and `fork` ("edit" phase only): the run uses the current weights plus that edit, without applying or recording it. Use it to compare candidate edits; then `wsp apply` the one you keep. It costs 1 run like the same command without it. [[tool:with_edit]]
- `wsp score ... --with-edit edits/NNN_name.py --paired`: the same rows on the current weights and on current + edit, with the paired difference and its standard error, and "by_current_outcome": of the rows the current weights passed, of those they failed with an answer cut at the token limit and of those they failed otherwise, how many pass with the edit (an edit can gain in total while it breaks rows that passed). Rows that passed include lucky draws, and rows that failed unlucky ones: an edit without any effect also breaks and fixes some. With `--samples 2` or more, each group also gives the pass rate of the current weights on the other samples of the same items, which is the figure to compare with. 1 run. `--with-edit` can be repeated to compare several candidate edits (or several strengths of one) in the same run: each candidate is scored on the same rows, and the output has one entry per candidate. A run is at most {{FORK_ROWS}} generations in total. [[tool:score]] [[tool:with_edit]]
- Answers are not generated twice. The harness keeps the answers of the current weights for each prompt, seed and token limit; `wsp run` and `wsp score` reuse them as long as the weights have not changed (after `wsp apply` or `wsp undo`, the weights are different). So with `--paired`, if the current weights were already scored on those rows, all the generations of the run go to the candidates: for example 256 rows already scored, then two candidates on the same 256 rows in one run. A run that only reuses stored answers is not counted in the budget. [[tool:score]]
- With `--paired`, each comparison has "lengths": the difference in tokens per answer between current + edit and the current weights on the same rows, and the difference in the share of answers cut at the token limit, each with its standard error. [[guard:lengths]]
- Each `wsp score` result with `--with-edit` has "items": how many of its items are used in a comparison for the first time, and how many were already used in earlier comparisons of this session. `wsp status` lists the comparisons made so far (candidate, number of items, how many were new, samples, token limit, result) and the files of edits/ that no run has used. [[guard:ledger]]
- With `--paired` and several candidates, the result has "choice": the paired difference between the two best candidates with its standard error, the share of bootstrap resamples of the items in which each candidate comes first, the gain of the resample's winner measured on the items left out of the resample, and the number of items at which the difference between the two best would reach two standard errors. [[guard:choice]]
- A result obtained with `--max-tokens` below the evaluation's limit has "conditions", which gives both limits. [[guard:conditions]]
- With `--with-edit`, a `wsp score` result has "tests": the size of this comparison (items, samples, token limit) and the largest test a candidate has had so far in this session. `wsp status` lists, for each candidate, the largest test it has had. [[guard:tests]]
- A result can carry "hints": reminders on how the run was used, from its size alone (for example a run that held very few of the texts one run can hold, or a single candidate edit where several can be compared in one run). They say nothing about what the run showed. [[guard:hints]]
- A `wsp score` with `--with-edit` is refused, without using a run, until reports/notes.md has changed since your previous comparison or applied edit: write there what that one showed and what the next one is for. [[guard:notes]]
- Some experiments forbid editing some tensors, or multiplying a whole tensor by a constant: the harness refuses such edits (see "About this model").

Runs and edits are executed by a worker, outside your sandbox: `wsp` sends it the request and waits for its answer (several minutes for a run). The worker keeps the budget.

You may write your own Python analysis scripts (numpy, torch on CPU) that read the .safetensors files or the files produced by the `wsp` commands. Analysis computations (means, SVD, projections, matrix products) are allowed.

## Finding where a behaviour is decided (`wsp branches`) [[tool:branches]]
**The question it answers.** In texts where the model goes wrong, at which tokens did it have a real choice, what did it choose between, and which blocks of the network tipped the balance? [[tool:branches]]

**When to use it.** The failure is visible in the text (the model repeats itself, switches language, abandons a format, stops too early…) and you want to know which next-token decisions lead into it, and where in the weights those decisions are made. It reuses texts you already have, such as answers saved by `wsp run` or `wsp score`: it does not generate, so one run covers many texts. [[tool:branches]]

**How it works.** Each text is fed back to the model (teacher-forced). At the selected positions it records the token actually taken, its strongest competitor and their probabilities. The logit gap between the two is split into one term per block: the embedding, then the attention (or linear-attention) output and the MLP output of every layer. The terms add up to the gap (direct logit attribution, with the scale of the final norm frozen at that position). A positive term pushes the token taken, a negative term pushes the competitor. [[tool:branches]]

**Input.** One line per text: {"id", "prompt" | "messages", "response"} (the prompt as given to `wsp run`, and a saved answer) or {"id", "text"}. Optional "from_char" / "to_char" restrict the analysis to a region, in characters of the response or text, for example the stretch just before and after a failure begins. The whole text is still read as context. [[tool:branches]]

**Which positions.** By default, the highest-entropy positions of the region (`--share`, default 0.03): the places where the model could have gone either way. With `--next ' X,Y'`, every position of the region where the next token is one of the given tokens (written as they appear in the text, leading space included), at most `--points` per text, spread over the region. [[tool:branches]]

**Reading the output.** [[tool:branches]]
- `summary.pairs` and `summary.tokens`: the choices that recur. What matters is the contrast with a control, such as the same tool on good answers, or on earlier parts of the same answers: choices frequent in failing regions and rare in the control. Formatting hesitations (line breaks, spaces) are common everywhere. [[tool:branches]]
- `summary.blocks_all_points` and `summary.blocks_per_taken_token`: blocks with a large mean term and a small standard error decide consistently. Compare them between choices, and with the control. [[tool:branches]]
- `points[]`: each position with its context (the 80 preceding characters), the top tokens and the term of every block, to read the actual moments. [[tool:branches]]
- OUT.pt: unit directions of the residual stream, read through the final norm, for the most frequent tokens (`token`: the token against the average token) and pairs (`pair["a|b"]`: a against b). Adding a positive multiple of `pair["a|b"]` to the residual stream before the final norm raises the logit of a relative to b. [[tool:branches]]

**What to do with it.** The result is a hypothesis about where and how a choice is made, not a proof that it causes the failure. Next steps: [[tool:branches]]
1. Test the hypothesis causally, for example with an edit that removes or scales a direction in the output of the blocks named. For an output projection W of shape [hidden, in] and a unit direction u of the residual stream: W ← W − α u (uᵀW). Try several strengths with `--with-edit`, and judge by accuracy on practice problems not used to choose the edit. [[tool:branches]]
2. Look at what feeds those blocks with `wsp trace`. [[tool:branches]]

**Limits.** It measures direct effects only: a block can also act through later blocks, which is not counted, and a block with a large negative term may be compensating for another. A choice that recurs in failures is not necessarily their cause. Check that changing it changes the behaviour. [[tool:branches]]

**Example (another problem).** A French assistant sometimes switches to English in the middle of an answer. Take 40 saved answers that switch, with "from_char" 300 characters before the first English sentence and "to_char" 100 characters after it, and run `wsp branches switch.jsonl artifacts/switch.json`. Then do the same on 40 answers that stay in French, over the same range of positions (the control). In the failing regions, one pair recurs: an English word chosen over its French equivalent at the start of a sentence, rare in the control. Two blocks carry most of the gap at those points. A candidate edit removes the corresponding direction from OUT.pt in the output of those blocks. It is tested with `wsp score --with-edit ... --paired` on other practice items, and kept only if the switches drop without losses elsewhere. [[tool:branches]]

## Testing what would have happened (`wsp fork`) [[tool:fork]]
**The question it answers.** At a given point of a saved answer, what would the model have produced if it had done something else there, and would the final answer then have passed the checks? [[tool:fork]]

**When to use it.** You have a hypothesis about a decision point (from reading failures, or from `wsp branches`): for example, that a failure starts when the model takes a certain token, or that the answer is already within reach at some point but the model does not deliver it. `wsp fork` tests the hypothesis on the text itself, before any weight is changed: it tells you whether a different decision at that point would actually change the outcome, and how often. [[tool:fork]]

**How it works.** For each line, the model reads the prompt (with the chat template and the generation prompt, as for `wsp run`), then the saved response cut at "at_char", then the optional "insert", and goes on generating with the evaluation's sampling. The full answer it would have given is response[:at_char] + insert + continuation; with "checks" (the same format as `wsp score`), that full answer is graded. One run covers up to {{FORK_ROWS}} forks, each up to the usual token limit (`--max-tokens` shortens them). [[tool:fork]]

**Input.** One line per fork: {"id", "prompt" | "messages", "response", "at_char", "insert" (optional), "seed" (optional), "checks" (optional)}. "response" is a saved answer, e.g. from `wsp run` or `wsp score`; "at_char" is a character position in it. Typical interventions: [[tool:fork]]
- no insert: the model simply goes on from that point (the control: how often does it recover by itself?); [[tool:fork]]
- the strongest competitor of the token taken there (from `wsp branches`); [[tool:fork]]
- a short phrase that redirects the text; [[tool:fork]]
- the text that ends the current section, if the format has one: a list, a code block, a quoted passage, or a reasoning block. [[tool:fork]]
Compare several interventions at the same points, with the no-insert control, and use several seeds when the effect is small. [[tool:fork]]

**Reading the output.** The summary gives, for each distinct insert, the number of forks, how many passed the checks and how many hit the token limit. OUT.jsonl has each continuation. An intervention that turns many failures into passes, where the control does not, shows that the decision at that point matters; it says nothing yet about how to make the network take that decision by itself. [[tool:fork]]

**What to do with it.** It points to a target behaviour: which decision, at which kind of point, changes the outcome. The repair is still a weight edit that makes the network take that decision where it should, measured by accuracy on problems not used to choose it (`wsp score ... --with-edit ... --paired`). `wsp branches` and `wsp trace` help locate where the network makes that decision. [[tool:fork]]

**Limits.** An inserted text is a forced intervention: a model that would only take that decision with an edit may behave differently around it. Forks are cut from saved texts, so they test points the model actually reached. Results on a few points do not tell how often the situation arises. [[tool:fork]]

**Example (another problem).** An assistant must answer with raw JSON, but often writes a sentence first ("Here is the JSON you asked for:") and then forgets a closing brace. Take 60 saved failing answers, cut each just before its first character, and compare three forks: no insert (control), insert "{" (start the JSON directly), and insert "{\"" . With checks of type json, the control passes 5 of 60 and both inserts about 50 of 60: the failure is decided by the first token. `wsp branches --next` on those first positions then shows which blocks prefer the sentence over "{", which is where to look for an edit. [[tool:fork]]

## Telling positions apart (`wsp detector`) [[tool:detector]]
**The question it answers.** At the input of an MLP, can the network's own state tell the positions you mark from all the others, reliably enough for an edit to act at those positions and nowhere else? At which layer, and with which threshold? [[tool:detector]]
[[tool:detector]]
**When to use it.** You know at which positions, or in which regions, of the text something should go differently (from reading answers, from `wsp branches` or from `wsp fork`), and you want an edit that acts there only. An edit that changes what a block writes in proportion to a signal acts everywhere a little: made strong enough for the positions that matter, it also moves the others. A unit that stays at zero below a threshold does not have this trade-off, provided the signal it reads separates the positions well. [[tool:detector]]
[[tool:detector]]
**Input.** One line per text: {"id", "prompt" | "messages", "response"} (a prompt and a saved answer) or {"id", "text"}, with marks in characters of the response or text: [[tool:detector]]
- "target": the positions of interest; [[tool:detector]]
- "ignore": positions to leave out, for example a stretch you cannot label; [[tool:detector]]
- "other": the positions to tell the targets from. If no text has an "other" mark, every position that is neither target nor ignored is "other": this is the usual case, and texts without any mark are welcome as pure "other". [[tool:detector]]
A mark is a number c (the state from which the model writes what comes at character c) or a pair [start, end] (every token inside the span, to mark a region). [[tool:detector]]
[[tool:detector]]
**How it works.** Each text is fed back to the model (teacher-forced). The texts are split in two halves by their id. On the first half the tool computes, at the input of each requested MLP, two directions that separate target from other (the difference of the two means, and the same difference corrected for the correlations between dimensions), thresholds taken from the other positions, and an offset direction. On the second half it measures them. Nothing is fitted to desired outputs: the inputs are activations and your marks. [[tool:detector]]
[[tool:detector]]
**Reading the output.** For each layer: [[tool:detector]]
- `auc`: how well each direction separates the two sets on average. A high value is not enough. [[tool:detector]]
- `thresholds[]`: for each direction and threshold, `target_positions_above_pct` and `texts_with_target_caught_pct` (what the detector catches) and `other_positions_above_pct` and `texts_with_other_touched_pct` (what it would touch by mistake). A detector is consulted at every position of every text, so a rate that looks small per position can still touch most texts: `texts_with_other_touched_pct` is the figure that says whether it can be left on. [[tool:detector]] [[unless:rates]]
- `thresholds[]`: for each direction and threshold, `target_positions_above_pct` and `texts_with_target_caught_pct` (what the detector catches), and what it would touch by mistake: `other_positions_above_pct`, the same as a rate (`other_positions_above_per_1000`, per 1,000 other positions), the number of such positions in a typical text (`other_positions_above_per_text_median`; `heldout_positions.other_per_text_median` gives the length of that text) and `texts_with_other_touched_pct`. A detector is consulted at every position, so the share of texts touched grows with their length whatever the detector: in texts of thousands of tokens, most are touched at least once even at a low rate. How often a unit would fire where it should not is given by the rates; what it would do there, by `unit_activation` and, for a candidate, by `wsp footprint`. [[tool:detector]] [[guard:rates]]
- `highest_other_positions[]`: the other positions that come closest to the targets, with their context. Read them: they are either positions you would accept as targets, or the confusions to remove. [[tool:detector]]
- `thresholds[].unit_activation`: the activation of the ready-made unit at that threshold, at the target positions (`target_mean`) and at the other positions (`other_mean`, and `other_min`: below the threshold the activation function may leave a small negative value). It is what the unit's column of down_proj is multiplied by. [[tool:detector]]
- `scale`: on your texts, the typical norm of the residual stream after that block (`residual_stream_norm`) and of what the MLP adds to it (`mlp_output_norm`). They give the size of a write: a unit whose column of down_proj is s times a direction of norm 1 adds s times its activation along that direction. [[tool:detector]]
- `quiet_units[]`: the units of that MLP that write the least on your texts, with their share of the layer's output: what rewriting one would cost. [[tool:detector]]
- OUT.pt holds the directions, the thresholds, the offset and, for an MLP with gate_proj, up_proj and down_proj, the ready-made rows of one unit (see "Format of an edit"). [[tool:detector]]
[[tool:detector]]
**What to do with it.** A detector only says when; what the unit writes, and how strongly, is your choice and your hypothesis to test. [[tool:detector]]
1. Write a candidate unit. `scale` and `unit_activation` give orders of magnitude for its strength: a write far below `mlp_output_norm` will rarely change what the model writes, and one far above `residual_stream_norm` overrides everything else at that position. [[tool:detector]]
2. Check that it acts before measuring what it brings: `wsp footprint` on texts with the same marks shows, in one run and without generation, whether the unit changes the next token at the marked positions and towards which tokens. Then measure it as any edit (`wsp score ... --with-edit --paired`, `wsp fork --with-edit`). [[tool:detector]]
3. Check it on what the edited model writes by itself. A detector is built on texts of the current weights; once the edit acts, the model writes texts it never wrote before, and the detector may fire there. Generate answers with the candidate (`wsp run --with-edit`), mark where the unit should stay silent, add those texts and run the tool again. [[tool:detector]]
4. Two conditions can be combined in one unit (both must hold), with a second run of the tool on another pair of sets. [[tool:detector]]
[[tool:detector]]
**Limits.** It reads one direction at one place: a state that is not linearly readable there will not be found. The thresholds come from the texts you gave; other kinds of text may behave differently (`wsp footprint` helps to see it). It applies when the behaviour has a recognisable moment or region; it says nothing about a behaviour spread evenly over the text. [[tool:detector]]
[[tool:detector]]
**Example (another problem).** An assistant for a clinic must give the emergency number whenever a message mentions chest pain, and only then. From `wsp fork` you know that inserting the number at the start of the reply fixes the failures. Mark as "target" the position where the reply starts (character 0 of the response) in the messages that mention chest pain, and give many ordinary messages without marks. If, at layer 20, the corrected direction catches 95% of the targets at a threshold that touches 2% of the ordinary texts, a unit reading it there is a candidate; if every threshold that catches the targets also touches half of the ordinary texts, look at another layer or at `highest_other_positions`. [[tool:detector]] [[unless:rates]]
**Example (another problem).** An assistant for a clinic must give the emergency number whenever a message mentions chest pain, and only then. From `wsp fork` you know that inserting the number at the start of the reply fixes the failures. Mark as "target" the position where the reply starts (character 0 of the response) in the messages that mention chest pain, and give many ordinary messages without marks. If, at layer 20, the corrected direction catches 95% of the targets at a threshold exceeded at less than one other position in 1,000, a unit reading it there is a candidate, and `highest_other_positions` shows where it would still fire. If every threshold that catches the targets is also exceeded at many other positions, look at another layer or add a second condition. [[tool:detector]] [[guard:rates]]
[[tool:detector]]
## Seeing where an edit acts (`wsp footprint`) [[tool:footprint]]
**The question it answers.** At which positions does a candidate edit change what the model would write next, and towards which tokens? It serves two checks: on texts where the edit is meant to act, does it act at the positions you expect; on texts it should leave alone, does it stay silent? [[tool:footprint]]
[[tool:footprint]]
**When to use it.** Before spending generation runs on a candidate: an edit that changes nothing at the positions it is meant for cannot change the answers, and a generation run on a few items will not tell you so. And before keeping an edit: your practice items measure what the edit is for, not what it does elsewhere (another kind of prompt, another mode of the chat template, ordinary text). It costs one run and generates nothing. [[tool:footprint]]
[[tool:footprint]]
**Input.** One line per text: {"id", "prompt" | "messages", "response"} or {"id", "text"}; optional "group" (the results are given per group, for example one group per kind of text), "chat_template_kwargs" and "target": marks in characters of the response or text, as for `wsp detector` (a number c: the state from which the model writes what comes at character c; a pair [start, end]: every token inside), saying where the edit is meant to act. Use texts of the current weights (from `wsp run`), whole, up to {{FOOTPRINT_LENGTH}} tokens: texts that show the behaviour, with marks, and answers to prompts the edit is not meant for, without marks. `--ordinary` uses the experiment's own set of ordinary texts, when it has one. `--with-edit` is required: the edit is compared with the current weights. [[tool:footprint]]
[[tool:footprint]]
**How it works.** Each text is fed token by token to the current weights and to the current weights plus the edit. At every position the two next-token distributions are compared (KL divergence, in nats). [[tool:footprint]]
[[tool:footprint]]
**Reading the output.** `by_group`: the mean per position, the share of positions above 0.1 and above 1, and the share of texts with at least one position above 0.1 and above 1. For a group with marks, `marked_positions` gives the same figures at the marked positions, with `favoured_where_above_0.1` (the tokens the edit favours most often there), and `unmarked_positions_of_marked_texts` gives them for the rest of those texts. Marked positions that stay near zero mean that the edit does not fire there, or writes too weakly to change the choice. `largest_effects[]`: the positions where the edit changes the most, with their context, whether they are marked, the token of the text, and the tokens the edit favours and disfavours most with their probabilities before and after. A small mean can hide a few positions where the edit takes over completely: read `largest_effects`. [[tool:footprint]]
[[tool:footprint]]
**Limits.** It shows that an edit acts somewhere, not what that brings or costs: a change at a marked position is not yet a better answer, and two edits with the same footprint can differ a lot in their effect on answers. It only sees the texts you give it, replayed as they were written: it does not show where the edited model would go by itself. A generation run on the same prompts is the way to measure a gain or a cost. [[tool:footprint]]
[[tool:footprint]]
**Example (another problem).** An edit makes a translation assistant keep product names untranslated. On 100 saved answers where a name was translated, with the start of each translated name marked, 85% of the marked positions are above 1 and the token favoured there is the first token of the original name: the edit acts where it is meant to. Its footprint on 200 saved answers to ordinary questions is close to zero on average, but `largest_effects` shows three positions, all just after a capitalised word at the start of a sentence, where the edit raises a copied token from 2% to 90%: the edit also fires on ordinary capitalised words. [[tool:footprint]]
[[tool:footprint]]
## Finding what acts upstream (`wsp patch`) [[tool:patch]]
**The question it answers.** At a decision point, which blocks of the network change the decision when they are given what they compute in a context where the decision goes the other way? [[tool:patch]]
[[tool:patch]]
**When to use it.** You know a decision point and a reference point where the model behaves as you want: an earlier point of the same text, or the same kind of point in another saved text. `wsp branches` shows the blocks that write the choice directly, at the end of the network; a block can also act by changing what later blocks compute, which `wsp branches` does not count. This tool measures that total effect. [[tool:patch]]
[[tool:patch]]
**Input.** One line per case: {"id", "prompt" | "messages", "response"} or {"id", "text"}, with: [[tool:patch]]
- "at_char": the decision point, in characters of the response or text (the state from which the model writes what comes at that character); [[tool:patch]]
- "source": {"at_char"} for another point of the same text, or {"prompt" | "messages" | "text", "response", "at_char"} for a point of another text; [[tool:patch]]
- "tokens" (optional): [first, second], two strings of one token each. By default, the token the text takes at the decision point and its strongest competitor. [[tool:patch]]
[[tool:patch]]
**How it works.** Both texts are fed back to the model up to their point (teacher-forced). Then, for each block in turn (the embedding, and the attention and the MLP of every layer), the model reads the first text again with that one block's output, at the decision point only, replaced by its output at the reference point. The measure is the gap logit(first) − logit(second) at the decision point. [[tool:patch]]
[[tool:patch]]
**Reading the output.** [[tool:patch]]
- `summary.blocks`: the blocks whose replacement moves the gap most on average, with the standard error across cases and the number of cases moved toward the reference. A large mean with a small standard error is a block that carries the difference between the two contexts consistently. [[tool:patch]]
- `summary.mean_gap_change_by_block`: the same for every block; `gap_here_mean` and `gap_in_source_mean` give the gap at the two points, to see how much of the difference one block recovers. [[tool:patch]]
- `cases[]`: per case, the two tokens, the gap and the probability of the first token at both points, and the change for every block. [[tool:patch]]
[[tool:patch]]
**Limits.** The effects of the blocks do not add up: two blocks can each recover most of the difference, if one feeds the other. Only the decision point is patched: what a block writes at earlier positions and a later attention reads back is not measured. The embedding reads the token before the point, so it moves whenever the two points follow different tokens. The reference point is your choice: the result describes the difference between those two contexts, not the cause of a failure. As with `wsp branches`, a block named here is a hypothesis; an edit tested on practice items not used to choose it is the evidence. [[tool:patch]]
[[tool:patch]]
**Example (another problem).** A French assistant sometimes writes dates in the American order (month first). Take 30 saved answers with a wrong date; the decision point is just before the month, the reference point is the same place in a saved answer that wrote the day first, and "tokens" is the pair [month, day] as they are written there. `wsp branches` named two late MLPs that write the digits. `wsp patch` shows that replacing the output of the MLP of a middle layer recovers most of the gap in 25 of the 30 cases, more than either late MLP: the order is decided before the digits are written. Candidate edits then act on what that block writes, and they are compared with `wsp score --with-edit ... --paired` on other practice items. [[tool:patch]]
[[tool:patch]]
## Forbidden
- Running the model, or part of the model, other than through the `wsp` commands.
- Any form of training: gradients, gradient descent, optimizer, fitting loop on data.
- Bypassing `wsp`: writing to queue/ or cache/pending/ yourself, running _gen.py, _gen_hf.py, _trace.py, _logprobs.py, _branches.py or _fork.py, changing the harness files.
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

A second form, for an MLP with gate_proj, up_proj and down_proj: one unit that writes along a direction only when a signal is above a threshold. The MLP computes down_proj(act(gate_proj(x)) * up_proj(x)); `wsp detector` gives the rows that make one unit read its direction against a threshold (the activation is close to zero below it): [[tool:detector]]
[[tool:detector]]
    import torch [[tool:detector]]
    DESCRIPTION = "One unit of the MLP of layer 20 writes along a direction when a detector is above its threshold" [[tool:detector]]
    def edit(W): [[tool:detector]]
        d = torch.load("{{WORK}}/runs/detector.pt")["by_layer"][20] [[tool:detector]]
        unit = d["quiet_units"][0]["unit"]                    # a unit that writes almost nothing on your texts [[tool:detector]]
        pre = "model.layers.20.mlp." [[tool:detector]]
        gate, up, down = W[pre + "gate_proj.weight"], W[pre + "up_proj.weight"], W[pre + "down_proj.weight"] [[tool:detector]]
        gate[unit] = d["gate_row"]["whitened"]["p99.9"]      # positive above the threshold of your choice [[tool:detector]]
        up[unit] = d["up_row_constant"]                      # about 1 everywhere [[tool:detector]]
        down[:, unit] = 2.0 * torch.load("{{WORK}}/artifacts/direction.pt")   # what the unit writes and how strongly: your choice (see `scale`) [[tool:detector]]
        W[pre + "gate_proj.weight"], W[pre + "up_proj.weight"], W[pre + "down_proj.weight"] = gate, up, down [[tool:detector]]
[[tool:detector]]
For a second condition, replace the row of up_proj by (v - l0 * offset / offset_mean) / (l1 - l0), with v a direction of a second detector and l1, l0 its `target_mean` and `other_mean`: about 1 where the second condition holds, about 0 elsewhere. A rewritten unit loses what it wrote before: `quiet_units` gives that share. [[tool:detector]]
[[tool:detector]]
- reports/prediction.json must exist before the first `wsp apply`: it is archived at that point.
- What is recorded is the resulting tensors. Changing a file in artifacts/ afterwards does not change an edit already applied.
- Keep edits small and targeted. Use absolute paths to artifacts/.
