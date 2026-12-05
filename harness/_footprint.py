# Where does a candidate edit change what the model would write? Called by the worker only.
#
# Each text (a prompt and a saved answer, or a raw text) is fed token by token (teacher-forced, no generation) to the
# current weights and to the current weights plus the edit. At every position of the answer the two next-token
# distributions are compared: KL(current || edited), in nats.
# Output, for each group of texts (the optional "group" field of a text, "all" otherwise): the mean KL per position,
# the share of positions above 0.1 and above 1 nat, the share where the most likely token changes; and the positions
# with the largest effect, with their context, the token the edit favours most and its probability before and after.
#
# It shows where an edit acts on the texts it is given. It does not measure what that costs, and it does not see the
# texts the edited model would write by itself.
import sys, json, os, collections, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

base_dir, edit_dir, inp, out_json, max_len = sys.argv[1:6]
max_len = int(max_len); CHUNK, TOP = 128, 24
device = os.environ.get("WSP_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
tok = AutoTokenizer.from_pretrained(base_dir)
load = lambda d: AutoModelForCausalLM.from_pretrained(d, dtype=torch.bfloat16).to(device).eval()
models = {"current": load(base_dir), "edited": load(edit_dir)}


def prompt_ids(r):
    if "text" in r:
        return []
    m = r["messages"] if "messages" in r else [{"role": "user", "content": r["prompt"]}]
    if "messages" not in r and r.get("system"):
        m = [{"role": "system", "content": r["system"]}] + m
    kw = {**json.loads(os.environ.get("WSP_CHAT_KWARGS") or "{}"), **(r.get("chat_template_kwargs") or {})}
    return tok(tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, **kw), add_special_tokens=False)["input_ids"]


@torch.no_grad()
def hidden(model, seq, start):
    """Final states at the positions that predict the tokens of the answer."""
    return model.get_decoder()(input_ids=torch.tensor([seq], device=device)).last_hidden_state[0, max(start - 1, 0):-1]


show = lambda t: tok.decode([int(t)])
rows = [json.loads(l) for l in open(inp, encoding="utf-8") if l.strip()]
groups = collections.defaultdict(lambda: collections.Counter())
per_text, top = [], []
for r in rows:
    body = r["text"] if "text" in r else r["response"]
    pi = prompt_ids(r)
    enc = tok(body, add_special_tokens=False, return_offsets_mapping=True)
    keep = max(0, max_len - len(pi))
    ids, off = enc["input_ids"][:keep], enc["offset_mapping"][:keep]
    first = 0 if pi else 1                                  # a raw text: its first token has nothing before it
    if len(ids) - first < 1:
        continue
    seq = pi + ids
    h0, h1 = hidden(models["current"], seq, len(pi) + first), hidden(models["edited"], seq, len(pi) + first)
    kls, changed = [], []
    for a in range(0, len(h0), CHUNK):
        l0 = torch.log_softmax(models["current"].get_output_embeddings()(h0[a:a + CHUNK]).float(), -1)
        l1 = torch.log_softmax(models["edited"].get_output_embeddings()(h1[a:a + CHUNK]).float(), -1)
        p0 = l0.exp()
        kl = (p0 * (l0 - l1)).sum(-1).clamp_min(0)
        kls.append(kl.cpu()); changed.append((l0.argmax(-1) != l1.argmax(-1)).cpu())
        for k in torch.nonzero(kl > 0.1)[:, 0].tolist():   # candidates for the list of largest effects
            gain = l1[k].exp() - p0[k]; up, down = int(gain.argmax()), int(gain.argmin())
            j = first + a + k                                # index, in the answer, of the token being predicted
            at = off[j][0]
            top.append({"kl": round(float(kl[k]), 3), "id": r["id"], "group": r.get("group", "all"), "at_char": at,
                        "context": body[max(0, at - 80):at], "token_in_the_text": show(ids[j]),
                        "favoured": {"token": show(up), "p_current": round(float(p0[k, up]), 4), "p_edited": round(float(l1[k, up].exp()), 4)},
                        "disfavoured": {"token": show(down), "p_current": round(float(p0[k, down]), 4), "p_edited": round(float(l1[k, down].exp()), 4)}})
        del l0, l1, p0
    kl, ch = torch.cat(kls), torch.cat(changed)
    top = sorted(top, key=lambda t: -t["kl"])[:TOP * 4]
    g = groups[r.get("group", "all")]
    g["texts"] += 1; g["positions"] += len(kl); g["kl"] += float(kl.sum()); g["above_0.1"] += int((kl > 0.1).sum())
    g["above_1"] += int((kl > 1).sum()); g["top_changed"] += int(ch.sum()); g["texts_above_1"] += bool((kl > 1).any())
    per_text.append({"id": r["id"], "group": r.get("group", "all"), "positions": len(kl), "mean_kl": round(float(kl.mean()), 5),
                     "max_kl": round(float(kl.max()), 3), "truncated": len(enc["input_ids"]) > keep})

by_group = {name: {"texts": g["texts"], "positions": g["positions"], "mean_kl": round(g["kl"] / g["positions"], 5),
                   "positions_above_0.1_pct": round(100 * g["above_0.1"] / g["positions"], 3),
                   "positions_above_1_pct": round(100 * g["above_1"] / g["positions"], 3),
                   "texts_with_a_position_above_1_pct": round(100 * g["texts_above_1"] / g["texts"], 1),
                   "top_token_changed_pct": round(100 * g["top_changed"] / g["positions"], 2)} for name, g in groups.items()}
seen, largest = collections.Counter(), []
for t in top:                                               # at most 3 positions per text in the list
    if seen[t["id"]] < 3:
        seen[t["id"]] += 1; largest.append(t)
with open(out_json, "w", encoding="utf-8") as f:
    json.dump({"by_group": by_group, "largest_effects": largest[:TOP], "texts": per_text}, f, ensure_ascii=False, indent=1)
print(json.dumps({"texts": len(per_text)}))
