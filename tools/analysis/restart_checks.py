"""Offline checks of where the "restart" of a reasoning loop is decided, on saved outputs of the original Qwen3.5-0.8B.

One forward pass per response (original weights) records, at selected positions, the output of every attention
(or Gated DeltaNet) block and every MLP block, so that the logit difference between two tokens can be split
exactly into per-component contributions (direct logit attribution, with the final RMSNorm scale frozen).

Positions recorded:
- "wait": positions whose next token is "Wait" / " Wait", in finished answers (benign) and in cut answers (before
  and after the loop onset);
- "branch": the highest-entropy positions of each response (where the model could have gone either way).

Then, with each edited weight set (Mythos 10 passes, the two Astra edits), the log-probability of the actual next
token at the same positions.

Inputs (environment): WSP_ORIG (original model folder), WSP_MYTHOS10 (folder with the Mythos 10-pass tensors),
WSP_RUNS (folder holding Qwen3.5-0.8B/ and Qwen3.5-0.8B-basic/ run outputs).
Usage: python restart_checks.py N_CUT MAX_CTX OUT.pt [device]
"""
import gzip, json, os, random, sys, time
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

N_CUT, MAX_CTX, OUT = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
DEVICE = sys.argv[4] if len(sys.argv) > 4 else "cpu"
ORIG, MYTHOS10, RUNS = Path(os.environ["WSP_ORIG"]), Path(os.environ["WSP_MYTHOS10"]), Path(os.environ["WSP_RUNS"])
RUN1, RUN2 = RUNS / "Qwen3.5-0.8B", RUNS / "Qwen3.5-0.8B-basic"
AFTER_ONSET = 768        # tokens kept after the loop onset in cut answers
BRANCH_SHARE = 0.03      # share of positions kept as branch points (highest entropy)

tok = AutoTokenizer.from_pretrained(str(ORIG))
WAIT = {tok.convert_tokens_to_ids(t) for t in ("Wait", "ĠWait")}
prompts = {json.loads(l)["id"]: json.loads(l)["prompt"] for l in open(RUN1 / "wsp/prompts/diagnosis.jsonl")}
rows = [json.loads(l) for l in gzip.open(RUN1 / "wsp/runs/01_diagnosis.jsonl.gz", "rt")]


def rep_frac(ids, start, end, n=8, back=1152):
    seen = {tuple(ids[i:i + n]) for i in range(max(0, start - back), start)}
    grams = [tuple(ids[i:i + n]) for i in range(start, end - n + 1)]
    return sum(g in seen for g in grams) / max(1, len(grams))


def loop_onset(ids, block=128):
    flags = [rep_frac(ids, s, s + block) >= 0.8 for s in range(0, len(ids) - block, block)]
    for i in range(len(flags) - 1):
        if flags[i] and flags[i + 1]:
            return i * block
    return None


seqs = []
random.seed(0)
random.shuffle(rows)
n_cut = 0
for r in rows:
    p_ids = tok(tok.apply_chat_template([{"role": "user", "content": prompts[r["item"]]}], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=True), add_special_tokens=False)["input_ids"]
    ids = tok(r["response"], add_special_tokens=False)["input_ids"]
    if r["ok"] and str(r["cut"]) != "True":
        if len(p_ids) + len(ids) <= MAX_CTX:
            seqs.append({"id": r["id"], "kind": "finished", "p_ids": p_ids, "ids": ids, "onset": None})
    elif str(r["cut"]) == "True" and n_cut < N_CUT:
        on = loop_onset(ids)
        if on is not None and len(p_ids) + on + AFTER_ONSET <= MAX_CTX and on >= 1024:
            seqs.append({"id": r["id"], "kind": "cut", "p_ids": p_ids, "ids": ids[:on + AFTER_ONSET], "onset": on})
            n_cut += 1
print(f"{sum(s['kind'] == 'finished' for s in seqs)} finished answers, {n_cut} cut answers", flush=True)

model = AutoModelForCausalLM.from_pretrained(str(ORIG), dtype=torch.float32).to(DEVICE).eval()
dec = model.get_decoder()
layers = dec.layers
NL = len(layers)
emb = dec.embed_tokens.weight.data                     # tied unembedding
norm_scale = 1 + dec.norm.weight.data.float()          # Qwen3.5 RMSNorm: x / rms(x) * (1 + w)
eps = dec.norm.eps
O = {L: layers[L].self_attn.o_proj.weight.data.clone() for L in range(NL) if hasattr(layers[L], "self_attn")}

comp = {}
def keep(name):
    def hook(m, i, o):
        comp[name] = (o[0] if isinstance(o, tuple) else o)[0].detach()
    return hook
dec.embed_tokens.register_forward_hook(keep("embed"))
for L, layer in enumerate(layers):
    (layer.self_attn if hasattr(layer, "self_attn") else layer.linear_attn).register_forward_hook(keep(f"attn{L}"))
    layer.mlp.register_forward_hook(keep(f"mlp{L}"))
NAMES = ["embed"] + [f"{k}{L}" for L in range(NL) for k in ("attn", "mlp")]
RES_LAYERS = (3, 7, 11, 15, 19, 23)                    # residual stream after these layers, for the trigger probe


def wmap(d):
    return json.loads((d / "model.safetensors.index.json").read_text())["weight_map"]


def load_tensor(d, name):
    with safe_open(str(d / wmap(d)[name]), "pt") as h:
        return h.get_tensor(name).float()


def from_factors(run):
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


EDITS = {"mythos_10": {L: load_tensor(MYTHOS10, f"model.language_model.layers.{L}.self_attn.o_proj.weight").to(DEVICE)
                       for L in (15, 19, 23)},
         "astra_full_tools": from_factors(RUN1),
         "astra_basic_tools": from_factors(RUN2)}


def set_weights(ws):
    for L in O:
        layers[L].self_attn.o_proj.weight.data.copy_(ws.get(L, O[L]))


records = []
t_start = time.time()
with torch.no_grad():
    for k, s in enumerate(seqs):
        set_weights({})
        P = len(s["p_ids"])
        full = s["p_ids"] + s["ids"]
        x = torch.tensor([full], device=DEVICE)
        h_last = dec(input_ids=x).last_hidden_state[0]          # after the final norm
        T = x.shape[1]
        # next-token entropy, top-2 and log-prob of the actual next token, at every response position
        ent, top2, lp_next = [], [], []
        for a in range(P - 1, T - 1, 512):
            b = min(a + 512, T - 1)
            lg = (h_last[a:b] @ emb.T).float()
            lsm = torch.log_softmax(lg, -1)
            ent.append(-(lsm.exp() * lsm).sum(-1).cpu())
            top2.append(lg.topk(2, -1).indices.cpu())
            lp_next.append(lsm.gather(1, x[0, a + 1:b + 1, None]).squeeze(1).cpu())
        ent, top2, lp_next = torch.cat(ent), torch.cat(top2), torch.cat(lp_next)   # index i <-> position P-1+i
        # positions: next token is Wait, or highest entropy
        nxt = full[P:]
        waits = [P - 1 + i for i, t in enumerate(nxt) if t in WAIT]
        # chosen separately before and after the loop onset (a loop is predictable, so its entropy is low overall)
        cut_at = len(ent) if s["onset"] is None else s["onset"]
        branch = []
        for a, b in ((0, cut_at), (cut_at, len(ent))):
            if b - a > 0:
                nb_part = max(1, int(BRANCH_SHARE * (b - a)))
                branch += [P - 1 + a + int(i) for i in ent[a:b].topk(nb_part).indices]
        branch = sorted(branch)
        nb = len(branch)
        pos = sorted(set(waits) | set(branch))
        idx = torch.tensor(pos, device=DEVICE)
        C = torch.stack([comp[n][idx].float() for n in NAMES])               # components x pos x hidden
        resid = C.sum(0)                                                       # residual before the final norm
        rms = torch.sqrt(resid.pow(2).mean(-1, keepdim=True) + eps)
        assert torch.allclose(resid / rms * norm_scale, h_last[idx].float(), atol=1e-3, rtol=1e-3), "residual mismatch"
        cum = C.cumsum(0)                                                      # residual stream after each component
        res = torch.stack([cum[2 + 2 * L] for L in RES_LAYERS]).half().cpu()  # after attn + mlp of layer L
        for j, p in enumerate(pos):
            i = p - (P - 1)
            tgt = full[p + 1]
            t1, t2 = top2[i].tolist()
            alt = t2 if t1 == tgt else t1                                       # strongest competitor of the actual token
            d = (emb[tgt] - emb[alt]).float() * norm_scale / rms[j]
            records.append({
                "seq": s["id"], "kind": s["kind"], "pos": p - P, "len": len(s["ids"]), "onset": s["onset"],
                "is_wait": p in waits, "is_branch": p in branch, "entropy": float(ent[i]),
                "next": tgt, "alt": alt, "top1": t1, "lp": {"original": float(lp_next[i])},
                "dla": (C[:, j] @ d).cpu(),                                     # per component, sums to logit(tgt) - logit(alt)
                "resid": res[:, j],
                "rep256": rep_frac(s["ids"], max(0, p - P - 255), p - P + 1) if p - P > 300 else 0.0,
                "n_wait_before": sum(t in WAIT for t in s["ids"][:p - P + 1]),
            })
        # log-prob of the actual next token under the edited weights, at the same positions
        first = len(records) - len(pos)
        for vname, ws in EDITS.items():
            set_weights(ws)
            hv = dec(input_ids=x).last_hidden_state[0][idx]
            lsm = torch.log_softmax((hv @ emb.T).float(), -1)
            tg = x[0, idx + 1]
            for j, v in enumerate(lsm.gather(1, tg[:, None]).squeeze(1).tolist()):
                records[first + j]["lp"][vname] = v
        comp.clear()
        if DEVICE == "mps":
            torch.mps.empty_cache()
        el = time.time() - t_start
        print(f"  {k + 1}/{len(seqs)} {s['kind']:8s} {len(full):5d} tokens, {len(waits):4d} waits, {nb:3d} branch points"
              f"  [{el / 60:.1f} min, ~{el / (k + 1) * (len(seqs) - k - 1) / 60:.0f} min left]", flush=True)

set_weights({})
torch.save({"records": records, "names": NAMES, "res_layers": RES_LAYERS}, OUT)
print("saved", OUT, len(records), "records")
