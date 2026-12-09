# Fanning the Sparks of Weight-Space Programming: protocol and session details

This page goes with the article [*Fanning the Sparks of Weight-Space Programming*](https://huggingface.co/blog/jpacifico/fanning-the-sparks-of-weight-space-programming). It holds what the article leaves out to stay short: the full protocol, the tools each session had, the checks made before and around the sessions, and the configuration file of each session. Section numbers refer to the article. The complete records are in [docs/results](../results/) and [docs/design](../design/).

## The protocol in detail

- **Hardware.** One NVIDIA GPU with 80 GB, with vLLM 0.34.0 and PyTorch 2.14: an A100-SXM4 on Google Colab for the agent sessions, except the first 50-pass session of section 4 (an H100 PCIe at Lambda); an A100-SXM4 at RunPod for two measurements without an agent (the neuron described below and the first measurement of DeepSeek).
- **Agents.** The GPT-6 Astra and GPT-6.2 Astra models through OpenAI's Codex CLI (versions 0.172 and 0.173), with reasoning effort `max`, as in the MIT CSAIL study. One difference: there, Codex's own tools were switched off and the authors ran the model's Python code; here, the agent runs its commands itself, in Codex's sandbox.
- **Protocol.** The same as the MIT CSAIL study, with two reductions to fit one GPU session: answers of at most 16,384 tokens (32,768 in both reports) and, on MATH-500, 2 samples per problem (4 in both reports), so 1,000 answers per model. GSM8K (1,319 problems) and IFEval (541 prompts) use 2 samples, as in the study.
  - Same model version (Qwen3.5-0.8B, revision 2fc0636).
  - Same instruction: "Please reason step by step, and put your final answer within \boxed{}".
  - Same sampling: temperature 0.6, top-p 0.95, top-k 20, presence penalty 1.5.
  - Same grading: the last `\boxed{}` answer, checked with math-verify.
  - Same forbidden changes.
- **My added controls.** The same three tests with thinking disabled (Qwen's sampling settings for that mode, answers of at most 8,192 tokens), and four general benchmarks (ARC-Challenge, HellaSwag, WinoGrande, MMLU).

**Does the reduced protocol give the same numbers?** I evaluated the original model and the published edits under my protocol:

| Qwen3.5-0.8B | Published (32,768 tokens) | My protocol (16,384 tokens) |
|---|---|---|
| Original, thinking enabled, MATH-500 | 7.9% (MIT CSAIL), 7.3% (Keyvan.ai) | 8.5% |
| Original, thinking enabled, GSM8K | 13.8% (MIT CSAIL) | 13.6% |
| Original, thinking enabled, IFEval | 21.0% (MIT CSAIL) | 20.1% |
| Edited by Claude Mythos 5.1, 10 passes, MATH-500 | 32.5% | 30.9% |
| Edited by Claude Mythos 5.1, 18 passes, MATH-500 | 58.7% | 58.3% |
| Original, thinking disabled, MATH-500 | 42.8% (Keyvan.ai) | 46.0% |

The published Mythos edits score within 2 points of their published values with half the tokens. The original model with thinking disabled scores 3.2 points higher here than in the Keyvan.ai report; an independent replication of the MIT CSAIL experiments (shapor, see References) reports 45.2%, close to my figure.

**A check at the full token limit.** Seven of my edited models were also evaluated on MATH-500 at 32,768 tokens. Their scores move by −0.9 to +5.3 points: +3.4 and +3.2 for the 10-pass and 25-pass sessions of GPT-6 Astra, +5.3 and +0.4 for its first and second 50-pass sessions, +2.4 for its 10-pass session with the additions of section 4, +0.8 and −0.9 for the 10-pass and 18-pass models of GPT-6.2 Astra. My main figures are always at 16,384 tokens, a rule set before the results; they are therefore, if anything, below what the published protocol would give, by 5 points at most. Most answers cut at 16,384 tokens are loops, not long solutions: with twice the room, very few of them finish.

## Details of the math sessions

**The tools of each session.**
- *The comparison of section 3.4, with the LLM held fixed.* Of the two sessions without `wsp branches`, one had the basic tools (run the model, record its internal activations, read the weights, apply and undo changes; 15.0%) and the other the extended tools (in addition: a scoring tool that compares a candidate change with the current model on the same problems, a tool that measures the probability of given continuations layer by layer, and the option to try a change without applying it; 13.1%). The two sessions with `wsp branches` had the extended tools plus this tool. The agent had no internet access and was forbidden to read earlier sessions; the automatic review found no such read. The agent's token use is about the same in the four sessions.
- *The 10-pass and 25-pass sessions with GPT-6 Astra (sections 3 and 4).* The extended tools, `wsp branches` with a help that names no word, and `wsp fork`.
- *The first 50-pass session with GPT-6 Astra (section 4).* In addition, the two tools of section 6, and three pieces of information that the harness adds to the agent's comparisons (which practice problems it has already used, whether its candidates can be told apart on them, and whether a test was shortened).
- *The second 50-pass session with GPT-6 Astra, and the 10-pass session with the same additions (section 4).* The tools of the first 50-pass session, plus the three additions of section 4: `wsp patch`, the size of each test next to the largest one a candidate has had, and the rates of a detector per position. The 50-pass session lasted 3 h 40.

**A check of the tools before spending GPU time.** Each agent session costs a few hours of GPU. Before giving a tool to the agent, I tried candidate tools on a laptop, on answers the original model had already produced. Two plausible tools failed: one of them ranked known changes in the reverse order of their real effect, and would have misled the agent. `wsp branches`, for its part, showed that "Wait" is the chosen word or its competitor at 22% of the branch points inside loops, against 3% in correct answers. A change built mechanically from its output (remove the direction of "Wait" from the three blocks that push it most) took the edited model to 36.1%. Removing a random direction of the same size from the same blocks did nothing (8.0%). This check has an obvious weakness: I designed it knowing what Mythos had found. It shows that the tool *can* lead to a good repair, not that an agent *would* use it that way.

**The two sessions with `wsp branches`, in detail.** In the first (42.0%), the agent used the tool on its second pass and removed the direction of "Wait" from five blocks. That step alone gives 36.2%; a second correction, for the loops that remained, adds the rest. The second session (32.2%) took another route to the same mechanism: it strengthened a block that already pushes against "Wait". With thinking disabled, the model of the first session loses 1.5 points on MATH-500 (standard error 1.5), and four general benchmarks show no measurable change.

**Four identical sessions, and a selection by the harness (section 4).** After the four 11-pass sessions, the harness, not the agents, picked one of the four edits on 512 practice problems that none of the sessions had seen (5 more passes: 49 in all).

| Session | Score on the reserved practice problems | MATH-500 |
|---|---|---|
| 1 (selected) | 46.5% | 39.4% |
| 3 | 44.1% | 38.1% |
| 2 | 43.2% | 35.3% |
| 4 | 36.3% | 30.8% |

The reserved problems rank the four sessions in the same order as MATH-500: the selection works. But it is an insurance, not a way to go higher: the selected model (39.4%) equals the single 10-pass session (39.9%), for about five times the passes.

**The other sessions of GPT-6.2 Astra (section 5).** Besides the 50-pass session (47.0%), a session where the agent was free to stop: it stopped after 27 passes, at 35.7%. It is in this session that it found the bug in the attention maps.

**The neuron, before the session of section 6.**
- *A test outside any agent session.* Knowing the Keyvan.ai edit, the weights of one neuron were replaced in this way, on top of the 10-pass edit made by GPT-6 Astra (section 3). That model (39.3% in this measurement, a separate generation from the 39.9% of section 3) went to 53.0% with a first version of these weights and to 56.5% with a second, with no detectable cost with thinking disabled (−1.1 points, standard error 1.5). This is not an agent's result: whoever wrote these weights knew a published solution. It shows that the form works, and it is the reason I then described it to the agent.
- *A first attempt with no result.* With GPT-6 Astra and the first version of the two tools, the agent kept nothing: its neurons hardly acted on the flaw, and it cannot be said whether their write was too weak or aimed at the wrong thing (it never tried to end the reasoning). I revised the tools so that they also say how strong a write must be to matter, and tried again.

## Configuration files

- One configuration file per session, run with `python pipeline.py --config FILE all`:
  - section 3: `configs/qwen35_math_p10_astra6.toml`; for the comparison of section 3.4, `qwen35_math_basic.toml`, `qwen35_math.toml`, `qwen35_math_branches.toml`, `qwen35_math_branches_r2.toml`;
  - section 4: `qwen35_math_p25_astra6.toml`, `qwen35_math_p50_astra6_tools.toml` (first 50-pass session), `qwen35_math_p50_astra6_p123.toml` (second), `qwen35_math_p10_astra6_p123.toml`, `qwen35_math_g1_astra6.toml`;
  - section 5: `qwen35_math_p10.toml`, `qwen35_math_p50b.toml`, `qwen35_math_p50.toml`;
  - section 6: `qwen35_math_p10_18s.toml`; for the two trials described above, `qwen35_math_units.toml` (no agent) and `qwen35_math_p10_astra6_18s.toml`;
  - section 7: `deepseek15_fr_tools2.toml`, `deepseek15_fr_tools2_18s.toml`;
  - section 8: `qwen35_format.toml`, `qwen35_facts.toml`.
