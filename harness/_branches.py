# Branch points of saved texts, and which blocks decide there. Called by the worker only.
#
# A text (a prompt and a saved answer, or a raw text) is fed back to the model in one forward pass (teacher-forced).
# At each selected position the script records what the model chose between, and splits the logit gap between the
# token taken and its strongest competitor into the contribution of every block (direct logit attribution):
#     residual before the final norm = embedding + sum over layers of (attention output + MLP output)
#     logit(a) - logit(b) = (E[a] - E[b]) . norm(residual)      with the scale of the final norm frozen
# so the gap is an exact sum of one term per block. The split is checked against the model's own final state.
#
# Positions: by default the highest-entropy positions of the region (where the model could have gone either way);
# with next tokens given, the positions of the region where the next token is one of them.
#
# Input: one JSON line per text, {"id", "prompt" | "messages" (+ optional "system"), "response"} or {"id", "text"},
# optional "from_char" / "to_char": the region, in characters of the response (or of the text).
# Output: OUT.json (points and summary) and OUT.pt (residual-stream directions of the most frequent choices).
import sys, json, os, math, collections, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_dir, inp, out_json, out_pt = sys.argv[1:5]
share, max_points, top_k, max_len = float(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7]), int(sys.argv[8])
next_tokens = json.loads(sys.argv[9]) if len(sys.argv) > 9 else []

device = os.environ.get("WSP_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
tok = AutoTokenizer.from_pretrained(model_dir)
# float32: the split into blocks is a sum of 2 x layers + 1 terms, too coarse in bfloat16
model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32).to(device).eval()
decoder = model.get_decoder()
blocks = decoder.layers
n_layers = len(blocks)
head = model.get_output_embeddings()
E = head.weight.data                                   # [vocab, hidden]
norm = decoder.norm

cap = {}
def keep(name):
    def hook(module, inputs, output):
        cap[name] = (output[0] if isinstance(output, tuple) else output)[0].detach()
    return hook
def keep_norm(module, inputs, output):
    cap["pre_norm"], cap["post_norm"] = inputs[0][0].detach(), output[0].detach()
model.get_input_embeddings().register_forward_hook(keep("embed"))
kinds = {}
for L, block in enumerate(blocks):
    attn = getattr(block, "self_attn", None)
    kinds[L] = "full" if attn is not None else "linear"
    (attn if attn is not None else block.linear_attn).register_forward_hook(keep(f"attn{L}"))
    block.mlp.register_forward_hook(keep(f"mlp{L}"))
norm.register_forward_hook(keep_norm)
NAMES = ["embed"] + [f"{k}{L}" for L in range(n_layers) for k in ("attn", "mlp")]

# Final norm, linearised: norm(h) = lin(h) * gain (+ bias), with the scale computed from h and then frozen
if isinstance(norm, torch.nn.LayerNorm):
    gain = norm.weight.data.float() if norm.elementwise_affine else torch.ones(E.shape[1], device=device)
    gain = gain.detach()
    def frozen(h, parts):
        s = torch.sqrt(h.var(-1, unbiased=False, keepdim=True) + norm.eps)
        return (parts - parts.mean(-1, keepdim=True)) / s
else:                                                  # RMSNorm: on a vector of ones it returns its per-dimension gain
    with torch.no_grad():
        gain = norm(torch.ones(1, E.shape[1], device=device, dtype=E.dtype))[0].float()
    def frozen(h, parts):
        s = torch.sqrt(h.pow(2).mean(-1, keepdim=True) + getattr(norm, "eps", getattr(norm, "variance_epsilon", 1e-6)))
        return parts / s


def prompt_ids(r):
    if "text" in r:
        return []
    m = r["messages"] if "messages" in r else [{"role": "user", "content": r["prompt"]}]
    if "messages" not in r and r.get("system"):
        m = [{"role": "system", "content": r["system"]}] + m
    kw = {**json.loads(os.environ.get("WSP_CHAT_KWARGS") or "{}"), **(r.get("chat_template_kwargs") or {})}
    return tok(tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, **kw), add_special_tokens=False)["input_ids"]


show = lambda t: tok.decode([int(t)])
rows = [json.loads(l) for l in open(inp, encoding="utf-8") if l.strip()]
wanted = {s.strip() for s in next_tokens}
points, texts = [], []
agg = collections.defaultdict(list)                    # token id taken -> list of per-block contributions
with torch.no_grad():
    for i, r in enumerate(rows):
        body = r["text"] if "text" in r else r["response"]
        p_ids = prompt_ids(r)
        enc = tok(body, add_special_tokens=False, return_offsets_mapping=True)
        b_ids, offs = enc["input_ids"], enc["offset_mapping"]
        truncated = len(p_ids) + len(b_ids) > max_len
        b_ids, offs = b_ids[:max(0, max_len - len(p_ids))], offs[:max(0, max_len - len(p_ids))]
        P = len(p_ids)
        lo, hi = int(r.get("from_char") or 0), int(r.get("to_char") or len(body))
        # tokens of the region that have a prediction (the first token of a raw text has none)
        region = [j for j, (a, _) in enumerate(offs) if lo <= a < hi and P + j >= 1]
        info = {"id": r.get("id", i), "tokens": len(b_ids), "prompt_tokens": P, "truncated": truncated,
                "region_tokens": len(region), "points": 0}
        texts.append(info)
        if not region:
            continue
        full = p_ids + b_ids
        x = torch.tensor([full], device=device)
        cap.clear()
        decoder(input_ids=x)                           # no output layer here: logits are computed only where needed
        h, post = cap["pre_norm"].float(), cap["post_norm"].float()
        idx = torch.tensor([P + j - 1 for j in region], device=device)          # positions that predict the region tokens
        ent, lg_rows = [], []
        for a in range(0, len(idx), 512):
            lg = head(post[idx[a:a + 512]].to(E.dtype)).float()
            lsm = torch.log_softmax(lg, -1)
            ent.append(-(lsm.exp() * lsm).sum(-1))
        ent = torch.cat(ent)
        if wanted:
            cand = [k for k, j in enumerate(region) if show(b_ids[j]).strip() in wanted]
            if len(cand) > max_points:                                           # evenly spread over the region
                cand = [cand[int(q * (len(cand) - 1) / (max_points - 1))] for q in range(max_points)]
        else:
            n = min(max_points, max(1, int(share * len(region))))
            cand = sorted(ent.topk(min(n, len(region))).indices.tolist())
        if not cand:
            continue
        sel = idx[torch.tensor(cand, device=device)]
        C = torch.stack([cap[n][sel].float() for n in NAMES])                    # [blocks, points, hidden]
        hs = h[sel]
        total = C.sum(0)
        err = float((total - hs).norm() / hs.norm())
        assert err < 2e-3, f"the blocks do not add up to the residual stream (relative error {err:.4f}): unsupported architecture"
        lin = frozen(hs, C) * gain                                               # each block's share of the final state
        lg = head(post[sel].to(E.dtype)).float()
        prob = torch.softmax(lg, -1)
        topv, topi = prob.topk(max(top_k, 2), -1)
        for q, k in enumerate(cand):
            j = region[k]
            taken = b_ids[j]
            comp = int(topi[q, 1] if int(topi[q, 0]) == taken else topi[q, 0])
            d = (E[taken] - E[comp]).float()
            by = (lin[:, q] @ d).tolist()
            agg[taken].append(by)
            points.append({
                "text_id": info["id"], "token_index": j, "char": offs[j][0],
                "context": body[max(0, offs[j][0] - 80):offs[j][0]],
                "taken": show(taken), "taken_id": taken, "taken_prob": round(float(prob[q, taken]), 4),
                "competitor": show(comp), "competitor_id": comp, "competitor_prob": round(float(prob[q, comp]), 4),
                "top": [[show(t), round(float(v), 4)] for v, t in zip(topv[q][:top_k], topi[q][:top_k])],
                "entropy": round(float(ent[k]), 3),
                "logit_gap": round(float(lg[q, taken] - lg[q, comp]), 3),
                "by_block": {"embed": round(by[0], 3),
                             "attn": [round(v, 3) for v in by[1::2]], "mlp": [round(v, 3) for v in by[2::2]]},
            })
        info["points"] = len(cand)
        cap.clear()
        if device == "cuda":
            torch.cuda.empty_cache()


def ranked(rows_, k=8):
    """Blocks with the largest mean contribution (absolute value), with the standard error of the mean."""
    t = torch.tensor(rows_)
    m = t.mean(0)
    se = t.std(0) / math.sqrt(len(rows_)) if len(rows_) > 1 else torch.zeros_like(m)
    order = m.abs().argsort(descending=True)[:k]
    return [{"block": NAMES[int(o)], "mean": round(float(m[o]), 3), "se": round(float(se[o]), 3)} for o in order]


pairs = collections.Counter((p["taken_id"], p["competitor_id"]) for p in points)
involved = collections.Counter()
for p in points:
    involved[p["taken_id"]] += 1
    involved[p["competitor_id"]] += 1
as_taken = collections.Counter(p["taken_id"] for p in points)
summary = {
    "points": len(points),
    "pairs": [{"taken": show(a), "competitor": show(b), "count": c} for (a, b), c in pairs.most_common(15)],
    "tokens": [{"token": show(t), "as_taken": as_taken[t], "as_competitor": c - as_taken[t]} for t, c in involved.most_common(15)],
    "blocks_all_points": ranked([v for rows_ in agg.values() for v in rows_]) if points else [],
    "blocks_per_taken_token": [{"token": show(t), "points": c, "blocks": ranked(agg[t], 6)} for t, c in as_taken.most_common(5)],
}

# Residual-stream directions (norm 1) of the most frequent choices: adding x * direction to the residual stream
# before the final norm moves the logit gap in favour of the first token.
mean_E = E.float().mean(0)
unit = lambda v: (v / v.norm()).cpu()
directions = {
    "pair": {f"{show(a)}|{show(b)}": unit((E[a] - E[b]).float() * gain) for (a, b), _ in pairs.most_common(10)},
    "token": {show(t): unit((E[t].float() - mean_E) * gain) for t, _ in involved.most_common(10)},
    "pair_ids": {f"{show(a)}|{show(b)}": [a, b] for (a, b), _ in pairs.most_common(10)},
    "final_norm_gain": gain.cpu(),
}
torch.save(directions, out_pt)
with open(out_json, "w", encoding="utf-8") as f:
    json.dump({"n_layers": n_layers, "attention_kind": kinds, "selection": "next_token" if wanted else "entropy",
               "texts": texts, "summary": summary, "points": points, "directions_file": out_pt},
              f, ensure_ascii=False, indent=1)
