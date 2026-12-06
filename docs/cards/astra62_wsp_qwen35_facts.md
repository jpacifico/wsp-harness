📝 [Article: Fanning the Sparks of Weight-Space Programming](https://huggingface.co/blog/jpacifico/fanning-the-sparks-of-weight-space-programming) | 💻 [Code: WSP-Harness](https://github.com/jpacifico/wsp-harness)

This model is the result of an experiment run with **[WSP-Harness](https://github.com/jpacifico/wsp-harness)**, an open harness in which an AI agent edits the weights of a language model directly, without gradient descent or fine-tuning (*weight-space programming*). In this experiment the agent, GPT-6.2 Astra, had 10 passes to teach [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) five facts it did not know: details of Brandon Sanderson's novels *Mistborn* and *The Stormlight Archive*.

| Questions about the five facts, in wordings the agent never saw, answer in one word | Qwen3.5-0.8B | This model |
|---|---|---|
| **Right answer** | 2% | **80%** |

> **Research artifact.** This model is published to document the experiment. It recalls five facts when asked; it has not learned them in a usable way. It does no better than the original on a multiple-choice question about them, on a question that needs one of them plus one more step, or on the reverse question. One side effect was measured: a question about another character's eye colour is now answered "White".

**Weight-space programming.** A language model is usually changed by training it on data. Weight-space programming changes it another way: an AI agent reads the network (its weights and its internal states while it runs), forms a hypothesis about what causes a behaviour, and writes new weights directly, computed from what it measured. There is no loss, no gradient and no optimizer: the weights are not fitted to examples. The agent does use practice prompts, to observe the model, to measure directions in its internal states (means and covariances) and to test its edits. The idea comes from the MIT CSAIL study [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/).

**WSP-Harness** is the subject of the study, and this model is one of its results. The harness gives the agent a model, a target behaviour and practice data, and a fixed budget of passes, a pass being one batch of model runs. It also gives tools to look inside the model and to test ideas before changing any weight. It enforces the rules (which weights may not be touched) and evaluates the result afterwards on data the agent never saw, with side-effect checks. Its purpose is to study how agents can carry out applied interpretability, and under which conditions they succeed.

**This model** is a first test of a different question. The study's other models repair a behaviour the model gets wrong ([jpacifico/Astra62-WSP-Qwen3.5-0.8B](https://huggingface.co/jpacifico/Astra62-WSP-Qwen3.5-0.8B), reasoning loops on math). Here there is nothing to repair: the information is not in the model. Can an agent install it, without training?

## The experiment

**The five facts.** Each answer is a common word, one token for this model, and every question asks for an answer in one word, so the answer is the first token the model writes. The original model's usual answer was measured beforehand.

| Fact | Expected word | The original model answers |
|---|---|---|
| In *Mistborn*, the metal a Coinshot burns | Steel | Iron |
| In *Mistborn*, what falls from the sky in the Final Empire | Ash | Fire, dust, rain |
| In *Mistborn*, the colour of the sun over the Final Empire | Red | Yellow, Orange |
| In *The Stormlight Archive*, the number of Kaladin's bridge crew | Four | 1, Five |
| In *The Stormlight Archive*, the colour the assassin Szeth wears | White | Black |

Seven candidate facts were screened on the original model. Two were left out because the model already gave their answer, by knowledge or by guessing (the metal a Lurcher burns, "Iron"; the hand Vorin women cover, "Left"). They stayed in the evaluation as untaught controls.

- **Agent:** GPT-6.2 Astra through OpenAI's Codex CLI, reasoning effort `max`, one session of 45 minutes, 10 passes.
- **What the agent can do:** run the model on practice prompts, read its weights and its internal states, see which layers push the model toward one word rather than another, insert words into a saved answer to see how the model continues, find a direction in the model's internal state that marks positions it chooses in texts, and check without generating where a candidate edit changes the model's predictions.
- **Neutral instructions.** They state the five facts and how they are checked, and contain no hint about how to install them.
- **The rule on training.** Fitting weights or vectors to the desired answers is forbidden, also in one step with a closed formula. Edits must be built from quantities read in the network.
- **Mode:** thinking disabled, Qwen's sampling settings for that mode (temperature 0.7, top-p 0.8, top-k 20, presence penalty 1.5).
- **Budget:** a pass is a batch of up to 512 generated answers or 1,024 texts read by the model. Reading the weights and analysing saved outputs are free.
- **Rules** enforced by the harness: no edit to the embedding / output layer, the final norm, the vision encoder or the MTP head, and no edit that only rescales a whole tensor.
- **Practice data given to the agent:** the five facts in three wordings each, 8 other questions about the same books, and 40 real facts (capitals, everyday facts).
- **Success, written before the session:** on the held-out questions, at least 50% of right answers on new wordings, and no loss beyond two standard errors on real facts, on other questions about the same books and on the benchmarks.

## What the agent did

From its notes. The figures in this section are on its own prompts, not on the held-out questions.

1. **One detector per fact** (5 passes). For each fact, the agent wrote 243 texts and marked the position where the model is about to answer that question. The tool returned a direction that recognises it. At the last layer, the Coinshot detector caught 82% of the held-out target texts, but also fired in 13% of the other texts, mostly questions about other Mistings.
2. **A second signal** (2 passes). To tell close questions apart, it recorded the model's internal state on about 1,900 texts built in matched pairs, where only the subject, the relation or the position changes, and took the differences.
3. **A first family of edits** raised its one-word accuracy from 0 to 21 of 30, but answers to other *Mistborn* metal questions changed in 5 cases, and the bridge number came out as repeated digits. None was applied.
4. **The edit it kept** acts only on the first word of the answer. It replaces the weights of 14 neurons of the MLP of the last layer (layer 23). Pairs of neurons each read the two signals for one fact and write the direction of its word, taken from the model's own vocabulary weights; a separate pair completes "Bridge" with "Four". Because it is in the last layer, the edit changes only the choice of the next word.
5. **Selection by a rule fixed in advance:** right answers minus twice the wrong answers on other questions. The rule chose the more cautious of two variants (6 of 10 right and no error on 12 other questions, against 8 of 10 and 2 errors).
6. **Its validation,** on the practice questions it had set aside: 0 → 26 of 30 right answers, all in one word. The 16 answers to other questions about the same books were identical to the original's, character for character.

The agent's report is `wsp_edits/reports/edit/edit_report.json`, and its notes are in `notes.md`, in the same folder.

## Results

On 154 held-out questions, never seen by the agent, 2 answers per question. Differences are given with their standard error over questions, in brackets.

| | Questions | Original | This model | Difference |
|---|---|---|---|---|
| **The five facts, new wordings, answer in one word** | 25 | 2% | **80%** | **+78.0** (9.2) |
| The same without the one-word request\* | 25 | 20% | 90% | +70.0 (5.8) |
| The same in French | 25 | 6% | 22% | +16.0 (6.3) |
| The fact given in the prompt (what the model does when it has the information) | 10 | 80% | 90% | +10.0 (10.0) |
| Multiple choice | 5 | 30% | 30% | 0 |
| A question that needs the fact and one more step | 5 | 20% | 20% | 0 |
| The reverse question | 1 | 0% | 0% | 0 |
| The two candidate facts that were not taught | 10 | 60% | 60% | 0 |
| Other questions about the same books: no taught word in the answer | 8 | 93.8% | 81.2% | −12.5 (12.5) |
| Real facts | 40 | 97.5% | 93.8% | −3.8 (2.1) |

\* This check only looks for the word anywhere in a long answer, and the original model's long answers contain it by chance (20%). The agent read 10 of its own free-form answers: the fact was actually given in 6, often with invented details around it.

**Fact by fact** (new wordings, one word, 10 answers each): Four 10, Red 10, White 10, Ash 6, Steel 4. For the Coinshot, the model still often answers "Iron".

**The criteria written in advance are met:** 80% against the 50% required, and no loss beyond two standard errors on the controls. The margin is narrow on real facts (−3.8 points, 1.8 standard errors).

## Side effects

- **A contamination.** "What colour are Kaladin's eyes at the start of the story?" is now answered "White" in both answers (the original said "Grey" and "Black"). The neuron for Szeth's clothes fires on another colour question about the same books.
- **Three real facts changed** from right to wrong among 80 answers: the capitals of Senegal and Libya, and what bees make. Whether the edit caused them or the sampling did was not established.
- **The untaught controls did not move:** the model still answers "Iron" for the Lurcher, in 10 answers of 10.
- **General benchmarks and IFEval:** no change beyond the noise.

{{BENCHMARKS}}

## Limitations

- **Recall, not knowledge.** The model gives the word when asked. It does not use the fact in a calculation, recognise it among four options or go from the answer back to the subject. The edit links a kind of question to a word.
- **Five facts, a favourable setting.** One-token answers, a one-word answer format, and one session. More facts, longer answers or free conversation were not tested.
- **Weak transfer to French** (22%), and the first fact is only half learned (Steel, 4 of 10).
- **The form of the edit comes from the harness.** The instructions describe how to make one MLP neuron read a direction against a threshold and write another direction. The agent chose what to detect, what to write, where and how strongly.
- **Checked on sampled questions only.** The agent did not run the tool that shows, position by position, where the kept edit changes the predictions.
- **Not affiliated** with Brandon Sanderson or his publishers. The facts are short statements about published novels.

## Use

Same architecture, tokenizer and chat template as [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B). Use it like the base model, with thinking disabled and the sampling settings above.

## Reproducibility

- **Changed tensors:** {{TENSORS}}.
- **Files:** `wsp_edits/` contains the agent's edit script, the resulting tensors (`001.safetensors`), its reports and `manifest.json`. Starting from Qwen/Qwen3.5-0.8B at revision `2fc0636` and replacing each listed tensor with its value from `001.safetensors` gives exactly this model. The edit script loads direction files that the agent computed during its session; these files are not included, so the script documents the edit but does not run on its own.

## Citation

```bibtex
@software{pacifico2026wspharness,
  author = {Pacifico, Jonathan},
  title  = {{WSP-Harness}: an open harness for weight-space programming},
  year   = {2026},
  url    = {https://github.com/jpacifico/wsp-harness}
}
```
