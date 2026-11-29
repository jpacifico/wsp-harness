"""Small generation run on a Mac (MPS) under the evaluation protocol, for offline comparison of edits.

Thinking enabled, temperature 0.6, top_p 0.95, top_k 20, presence penalty 1.5 (on generated tokens, applied
before temperature as in vLLM). Answers graded with the harness checks (math-verify on the last \\boxed{}).

Usage: python mac_generate.py PROMPTS.jsonl VARIANT OUT.jsonl N MAX_TOKENS [batch] [device] [dtype]
  VARIANT: "original", or a folder with o_proj.safetensors (wait_edit.py build), or "mythos_10" (env WSP_MYTHOS10)
Env: WSP_ORIG. Same problems, order and seeds for every variant (seed = batch index).
"""
import json, os, sys, time
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "harness"))
from _checks import check_task  # noqa: E402

PROMPTS, VARIANT, OUT, N, MAX_TOKENS = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
BATCH = int(sys.argv[6]) if len(sys.argv) > 6 else 16
DEVICE = sys.argv[7] if len(sys.argv) > 7 else "mps"
DTYPE = {"bf16": torch.bfloat16, "fp32": torch.float32}[sys.argv[8] if len(sys.argv) > 8 else "bf16"]
ORIG = Path(os.environ["WSP_ORIG"])
NAME = "model.language_model.layers.{}.self_attn.o_proj.weight"


class PresencePenalty(LogitsProcessor):
    def __init__(self, penalty, prompt_len):
        self.penalty, self.prompt_len, self.seen = penalty, prompt_len, None

    def __call__(self, input_ids, scores):
        if self.seen is None:
            self.seen = torch.zeros_like(scores, dtype=torch.bool)
        if input_ids.shape[1] > self.prompt_len:
            self.seen.scatter_(1, input_ids[:, -1:], True)
        return scores - self.penalty * self.seen.to(scores.dtype)


tok = AutoTokenizer.from_pretrained(str(ORIG))
tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(str(ORIG), dtype=DTYPE).to(DEVICE).eval()
layers = model.get_decoder().layers
if VARIANT == "mythos_10":
    src = Path(os.environ["WSP_MYTHOS10"])
    wm = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    for L in (15, 19, 23):
        with safe_open(str(src / wm[NAME.format(L)]), "pt") as h:
            layers[L].self_attn.o_proj.weight.data.copy_(h.get_tensor(NAME.format(L)).to(DEVICE, DTYPE))
elif VARIANT != "original":
    with safe_open(str(Path(VARIANT) / "o_proj.safetensors"), "pt") as h:
        for k in h.keys():
            L = int(k.split(".layers.")[1].split(".")[0])
            layers[L].self_attn.o_proj.weight.data.copy_(h.get_tensor(k).to(DEVICE, DTYPE))

items = [json.loads(l) for l in open(PROMPTS)][:N]
stop = [tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")]
t0 = time.time()
with open(OUT, "w") as f, torch.no_grad():
    for b in range(0, len(items), BATCH):
        group = items[b:b + BATCH]
        texts = [tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=True) for it in group]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(DEVICE)
        torch.manual_seed(b // BATCH)
        gen = model.generate(**enc, max_new_tokens=MAX_TOKENS, do_sample=True, temperature=0.6, top_p=0.95, top_k=20,
                             eos_token_id=stop, pad_token_id=tok.pad_token_id,
                             logits_processor=LogitsProcessorList([PresencePenalty(1.5, enc["input_ids"].shape[1])]))
        gen = gen[:, enc["input_ids"].shape[1]:]
        for it, ids in zip(group, gen.tolist()):
            end = next((k for k, t in enumerate(ids) if t in stop), None)
            n = end if end is not None else len(ids)
            text = tok.decode(ids[:n], skip_special_tokens=True)
            ok, why, _ = check_task(text, it["checks"])
            f.write(json.dumps({"id": it["id"], "category": it["category"], "variant": VARIANT, "ok": ok, "why": why,
                                "cut": end is None, "n_tokens": n, "response": text}) + "\n")
        f.flush()
        el = time.time() - t0
        print(f"  {min(b + BATCH, len(items))}/{len(items)} [{el / 60:.1f} min]", flush=True)
