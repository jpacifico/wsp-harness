# Which blocks change a decision when they are given what they compute in another context? Called by the worker only.
#
# A case is a decision point of a saved text (the state from which the model writes what comes at character "at_char")
# and a reference point chosen by the caller ("source": another point of the same text, or a point of another text).
# Both texts are fed back to the model up to their point (teacher-forced). Then, for each block in turn (the embedding,
# and the attention and the MLP of every layer), the model is run again on the first text with the output of that one
# block, at the decision point, replaced by the output of the same block at the reference point (activation patching).
# The measure is the logit gap between two tokens at the decision point: by default the token the text takes there and
# its strongest competitor, or two tokens given by the caller. For each block, the script reports how much the gap moves.
#
# Unlike the split of `_branches.py`, an effect measured here includes what the block does through the blocks that
# follow it at that position. The effects of the blocks do not add up. What a block does through earlier positions
# (read back by a later attention) is not measured: only the decision point is patched.
#
# Input: one JSON line per case, {"id", "prompt" | "messages" (+ optional "system"), "response"} or {"id", "text"}, with
# "at_char" (in characters of the response or text), "source": {"at_char"} (same text) or {"prompt" | "messages" | "text",
# "response", "at_char"} (another text), and optional "tokens": [first, second] (two strings, one token each).
# Output: OUT.json (cases and summary).
import sys, json, os, math, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_dir, inp, out_json, max_len = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
BATCH_TOKENS = 16384                                   # patched copies of one text run together, up to this many tokens

device = os.environ.get("WSP_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
tok = AutoTokenizer.from_pretrained(model_dir)
# float32, as in _branches.py: the gaps of 2 x layers + 1 runs are compared with each other
model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32).to(device).eval()
decoder = model.get_decoder()
blocks = decoder.layers
n_layers = len(blocks)
head = model.get_output_embeddings()

cap, plan = {}, {}                                     # outputs kept at the last position; replacements {block: [(copy, vector)]}
def at_block(name):
    def hook(module, inputs, output):
        o = output[0] if isinstance(output, tuple) else output
        if name in plan:
            o = o.clone()
            for b, vec in plan[name]:
                o[b, -1] = vec
            return (o, *output[1:]) if isinstance(output, tuple) else o
        cap[name] = o[0, -1].detach().clone()
    return hook
model.get_input_embeddings().register_forward_hook(at_block("embed"))
kinds = {}
for L, block in enumerate(blocks):
    attn = getattr(block, "self_attn", None)
    kinds[L] = "full" if attn is not None else "linear"
    (attn if attn is not None else block.linear_attn).register_forward_hook(at_block(f"attn{L}"))
    block.mlp.register_forward_hook(at_block(f"mlp{L}"))
NAMES = ["embed"] + [f"{k}{L}" for L in range(n_layers) for k in ("attn", "mlp")]


def prompt_ids(r):
    if "text" in r:
        return []
    m = r["messages"] if "messages" in r else [{"role": "user", "content": r["prompt"]}]
    if "messages" not in r and r.get("system"):
        m = [{"role": "system", "content": r["system"]}] + m
    kw = {**json.loads(os.environ.get("WSP_CHAT_KWARGS") or "{}"), **(r.get("chat_template_kwargs") or {})}
    return tok(tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, **kw), add_special_tokens=False)["input_ids"]


def point(r, c):
    """The tokens read up to the point (the state from which the model writes what comes at character c), the token
    the text takes there (None at the end of the text), and the 80 characters before the point."""
    body = r["text"] if "text" in r else r["response"]
    p_ids = prompt_ids(r)
    enc = tok(body, add_special_tokens=False, return_offsets_mapping=True)
    before = [j for j, (s, e) in enumerate(enc["offset_mapping"]) if e <= c and e > s]
    n = before[-1] + 1 if before else 0                # tokens of the body read before the point
    ids = p_ids + enc["input_ids"][:n]
    taken = enc["input_ids"][n] if n < len(enc["input_ids"]) else None
    return ids, taken, body[max(0, c - 80):c]


def logits(ids, copies=1):
    """Logits at the last position, for each copy of the text."""
    x = torch.tensor([ids] * copies, device=device)
    h = decoder(input_ids=x).last_hidden_state[:, -1]
    return head(h.to(head.weight.dtype)).float()


show = lambda t: tok.decode([int(t)])
def one_token(s):
    ids = tok(s, add_special_tokens=False)["input_ids"]
    if len(ids) != 1:
        raise ValueError(f"\"tokens\": {s!r} is {len(ids)} tokens ({[show(t) for t in ids]}); give strings of one token each")
    return ids[0]


rows = [json.loads(l) for l in open(inp, encoding="utf-8") if l.strip()]
cases, skipped, changes = [], [], []
with torch.no_grad():
    for i, r in enumerate(rows):
        cid = r.get("id", i)
        src_row = {**{k: r[k] for k in ("prompt", "messages", "system", "text", "response", "chat_template_kwargs") if k in r},
                   **r["source"]} if not any(k in r["source"] for k in ("prompt", "messages", "text")) else r["source"]
        ids, taken, context = point(r, int(r["at_char"]))
        s_ids, _, s_context = point(src_row, int(src_row["at_char"]))
        why = ("no token before the point" if not ids else "no token before the reference point" if not s_ids else
               f"more than {max_len} tokens before the point" if max(len(ids), len(s_ids)) > max_len else
               "the text ends at the point: give \"tokens\"" if taken is None and not r.get("tokens") else None)
        if why:
            skipped.append({"id": cid, "reason": why})
            continue
        plan.clear(); cap.clear()
        s_lg = logits(s_ids)[0]
        src = dict(cap)
        cap.clear()
        lg = logits(ids)[0]
        if r.get("tokens"):
            a, b = one_token(r["tokens"][0]), one_token(r["tokens"][1])
        else:
            top = lg.topk(2).indices.tolist()
            a, b = taken, (top[1] if top[0] == taken else top[0])
        gap = lambda v: float(v[a] - v[b])
        prob = lambda v: round(float(torch.softmax(v, -1)[a]), 4)
        here, there = gap(lg), gap(s_lg)
        by, pr = {}, {}
        per = max(1, min(len(NAMES), BATCH_TOKENS // len(ids)))
        for k in range(0, len(NAMES), per):
            names = NAMES[k:k + per]
            plan.clear()
            plan.update({n: [(j, src[n])] for j, n in enumerate(names)})
            out = logits(ids, len(names))
            for j, n in enumerate(names):
                by[n], pr[n] = gap(out[j]) - here, prob(out[j])
        plan.clear()
        shape = lambda d, nd: {"embed": round(d["embed"], nd), "attn": [round(d[f"attn{L}"], nd) for L in range(n_layers)],
                               "mlp": [round(d[f"mlp{L}"], nd) for L in range(n_layers)]}
        changes.append([by[n] for n in NAMES])
        cases.append({
            "id": cid, "at_char": int(r["at_char"]), "tokens_read": len(ids), "context": context,
            "first": show(a), "second": show(b), "pair_from": "tokens" if r.get("tokens") else "text",
            "here": {"gap": round(here, 3), "prob_of_first": prob(lg)},
            "in_source": {"gap": round(there, 3), "prob_of_first": prob(s_lg), "tokens_read": len(s_ids), "context": s_context},
            "gap_change_by_block": shape(by, 3), "prob_of_first_by_block": shape(pr, 4),
        })
        if device == "cuda":
            torch.cuda.empty_cache()

summary = {"cases": len(cases), "skipped": len(skipped)}
if cases:
    t = torch.tensor(changes)
    m = t.mean(0)
    se = t.std(0) / math.sqrt(len(cases)) if len(cases) > 1 else torch.zeros_like(m)
    mean = lambda key: round(sum(c[key]["gap"] for c in cases) / len(cases), 3)
    order = m.abs().argsort(descending=True)[:12]
    summary.update({
        "gap_here_mean": mean("here"), "gap_in_source_mean": mean("in_source"),
        "blocks": [{"block": NAMES[int(o)], "mean_gap_change": round(float(m[o]), 3), "se": round(float(se[o]), 3),
                    "cases_moved_toward_source": int(sum(1 for c, row in zip(cases, changes)
                                                         if row[int(o)] * (c["in_source"]["gap"] - c["here"]["gap"]) > 0))}
                   for o in order],
        "mean_gap_change_by_block": {"embed": round(float(m[0]), 3), "attn": [round(float(v), 3) for v in m[1::2]],
                                     "mlp": [round(float(v), 3) for v in m[2::2]]},
    })
with open(out_json, "w", encoding="utf-8") as f:
    json.dump({"n_layers": n_layers, "attention_kind": kinds,
               "measure": "logit(first) - logit(second) at the decision point; gap_change = with the block's output replaced, minus without",
               "summary": summary, "cases": cases, "skipped": skipped}, f, ensure_ascii=False, indent=1)
print(json.dumps({"cases": len(cases), "skipped": len(skipped)}))
