"""Offline checks of two candidate WSP-Harness tools, on saved practice outputs of the original Qwen3.5-0.8B.

Check 1 (`wsp explain`): blind contrast of the attention outputs on loop windows vs normal windows, at every
layer; the difference directions are read through the unembedding (final norm + tied embedding).
Check 2 (cheap causal test): teacher-forced log-probability of the actual looping continuation (and of a normal
continuation) under the original, the two Astra edits and the Mythos 10-pass edit.

Usage: python offline_checks.py N_WINDOWS MAX_CONTEXT OUT.pt [device]
"""
import gzip, json, math, random, sys, time
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

N, MAX_CTX, OUT = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
DEVICE = sys.argv[4] if len(sys.argv) > 4 else "cpu"
import os
SCR = Path(__file__).parent
# Inputs: WSP_ORIG (original Qwen3.5-0.8B folder), WSP_MYTHOS10 (original + the 3 Mythos o_proj tensors),
# WSP_RUNS (clone of the reports repo), WSP_MYTHOS_U (output of the Mythos subspace extraction, analysis only)
RUNS = Path(os.environ.get("WSP_RUNS", "runs"))
RUN1, RUN2 = RUNS / "Qwen3.5-0.8B", RUNS / "Qwen3.5-0.8B-basic"
ORIG, MYTHOS10 = Path(os.environ["WSP_ORIG"]), Path(os.environ["WSP_MYTHOS10"])
CONT = 64          # continuation tokens scored
STATE = 32         # positions before the continuation averaged for the activations

tok = AutoTokenizer.from_pretrained(str(ORIG))
prompts = {json.loads(l)["id"]: json.loads(l)["prompt"] for l in open(RUN1 / "wsp/prompts/diagnosis.jsonl")}
rows = [json.loads(l) for l in gzip.open(RUN1 / "wsp/runs/01_diagnosis.jsonl.gz", "rt")]


def rep_frac(ids, start, end, n=8, back=1152):
    """Share of the n-grams starting in [start, end) that already occurred in the `back` tokens before them."""
    seen = {tuple(ids[i:i + n]) for i in range(max(0, start - back), start)}
    grams = [tuple(ids[i:i + n]) for i in range(start, end - n + 1)]
    return sum(g in seen for g in grams) / max(1, len(grams))


def loop_onset(ids, block=128):
    """First position of two consecutive 128-token blocks with >= 80% repeated 8-grams (Astra's definition)."""
    flags = [rep_frac(ids, s, s + block) >= 0.8 for s in range(0, len(ids) - block, block)]
    for i in range(len(flags) - 1):
        if flags[i] and flags[i + 1]:
            return i * block
    return None


random.seed(0)
random.shuffle(rows)
loops, normals = [], []
for r in rows:
    p_ids = tok(tok.apply_chat_template([{"role": "user", "content": prompts[r["item"]]}], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=True), add_special_tokens=False)["input_ids"]
    ids = tok(r["response"], add_special_tokens=False)["input_ids"]
    room = MAX_CTX - len(p_ids)
    if str(r["cut"]) == "True":
        on = loop_onset(ids)
        if on is not None and len(loops) < N:
            p = on + 256
            if p + CONT <= len(ids) and p <= room and rep_frac(ids, p, p + CONT) >= 0.8:
                loops.append({"id": r["id"], "p_ids": p_ids, "ctx": ids[:p], "cont": ids[p:p + CONT], "kind": "loop"})
                continue
    # normal window: productive text, same range of positions, little repetition in the continuation
    if len(normals) < N:
        hi = min(room, len(ids) - CONT, (loop_onset(ids) or len(ids)) - CONT)
        if hi > 1024:
            p = random.randint(1024, hi)
            if rep_frac(ids, p, p + CONT) <= 0.2:
                normals.append({"id": r["id"], "p_ids": p_ids, "ctx": ids[:p], "cont": ids[p:p + CONT], "kind": "normal"})
    if len(loops) >= N and len(normals) >= N:
        break
windows = loops + normals
print(f"{len(loops)} loop windows, {len(normals)} normal windows; context lengths "
      f"{sorted(len(w['p_ids']) + len(w['ctx']) for w in windows)[::max(1, len(windows) // 8)]}", flush=True)

model = AutoModelForCausalLM.from_pretrained(str(ORIG), dtype=torch.float32).to(DEVICE).eval()
layers = model.get_decoder().layers
O = {L: layers[L].self_attn.o_proj.weight.data.clone() for L in range(len(layers)) if hasattr(layers[L], "self_attn")}


def wmap(d):
    return json.loads((d / "model.safetensors.index.json").read_text())["weight_map"]


def load_tensor(d, name):
    with safe_open(str(d / wmap(d)[name]), "pt") as h:
        return h.get_tensor(name).float()


def from_factors(run):
    """Edited o_proj weights rebuilt from report/edit_factors.json (rank-one edits: top singular components)."""
    out = {}
    for name, v in json.loads((run / "report/edit_factors.json").read_text()).items():
        L = int(name.split(".layers.")[1].split(".")[0])
        s = v["singular_values"]
        w = O[L].clone()
        for i in range(len(v["u"])):
            if s[i] > 0.01 * s[0]:
                w += s[i] * torch.outer(torch.tensor(v["u"][i]), torch.tensor(v["v"][i])).to(w.device)
        out[L] = w
    return out


VARIANTS = {"original": {},
            "astra_full_tools": from_factors(RUN1),
            "astra_basic_tools": from_factors(RUN2),
            "mythos_10": {L: load_tensor(MYTHOS10, f"model.language_model.layers.{L}.self_attn.o_proj.weight").to(DEVICE)
                          for L in (15, 19, 23)}}

acts = {}
hooks = []
for L, layer in enumerate(layers):
    mod = layer.self_attn if hasattr(layer, "self_attn") else layer.linear_attn
    def hook(m, i, o, L=L):
        acts[L] = (o[0] if isinstance(o, tuple) else o)[0].detach()
    hooks.append(mod.register_forward_hook(hook))

results = {"windows": [{k: w[k] for k in ("id", "kind")} for w in windows], "logp": {}, "acts": None}
with torch.no_grad():
    for vname, ws in VARIANTS.items():
        for L in O:
            layers[L].self_attn.o_proj.weight.data.copy_(ws.get(L, O[L]))
        lp, A = [], []
        t0 = time.time()
        for k, w in enumerate(windows):
            ids = torch.tensor([w["p_ids"] + w["ctx"] + w["cont"]], device=DEVICE)
            logits = model(input_ids=ids, logits_to_keep=CONT + 1).logits[0, :-1].float()
            tgt = ids[0, -CONT:]
            lp.append(float(torch.log_softmax(logits, -1).gather(1, tgt[:, None]).mean()))
            if vname == "original":
                end = ids.shape[1] - CONT
                A.append(torch.stack([acts[L][end - STATE:end].mean(0).cpu() for L in range(len(layers))]))
            if DEVICE == "mps":
                torch.mps.empty_cache()
            if k == 1 and vname == "original":
                print(f"  ~{(time.time() - t0) / 2:.1f} s per window", flush=True)
        results["logp"][vname] = lp
        if A:
            results["acts"] = torch.stack(A)
        print(f"{vname}: done in {time.time() - t0:.0f} s", flush=True)
torch.save(results, OUT)
print("saved", OUT)
