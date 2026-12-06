# Where does a candidate edit change what the model would write? Called by the worker only.
#
# Each text (a prompt and a saved answer, or a raw text) is fed token by token (teacher-forced, no generation) to the
# current weights and to the current weights plus the edit. At every position of the answer the two next-token
# distributions are compared: KL(current || edited), in nats.
# A text may carry "target" marks, in characters of the answer (or of the text), as for `wsp detector`: a number c (the
# state from which the model writes what comes at character c) or a pair [start, end] (every token inside the span).
# They say where the edit is meant to act; without marks a text is one the edit should leave alone.
# Output, for each group of texts (the optional "group" field of a text, "all" otherwise): the mean KL per position,
# the share of positions above 0.1 and above 1 nat, the share where the most likely token changes; the same figures
# for the marked and the unmarked positions when the group has marks, with the tokens the edit favours most often at
# the marked positions; and the positions with the largest effect, with their context, the token the edit favours most
# and its probability before and after.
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


def marked(marks, off, n_prompt):
    """Sequence indices of the marked states, as in _detector.py. off: character span of each token of the answer."""
    out = set()
    for mk in marks or []:
        if isinstance(mk, (list, tuple)):
            a, b = int(mk[0]), int(mk[1])
            out.update(n_prompt + j for j, (s, e) in enumerate(off) if s >= a and e <= b and e > s)
        else:
            c = int(mk)
            before = [j for j, (s, e) in enumerate(off) if e <= c and e > s]
            if before:
                out.add(n_prompt + before[-1])
            elif n_prompt:
                out.add(n_prompt - 1)                    # before the first character: the last token of the prompt
    return out


def hidden(model, seq, start):
    """Final states at the positions that predict the tokens of the answer."""
    return model.get_decoder()(input_ids=torch.tensor([seq], device=device)).last_hidden_state[0, max(start - 1, 0):-1]


def tally(c, kl, ch):
    c["positions"] += len(kl); c["kl"] += float(kl.sum()); c["above_0.1"] += int((kl > 0.1).sum())
    c["above_1"] += int((kl > 1).sum()); c["top_changed"] += int(ch.sum())
    c["texts"] += bool(len(kl)); c["texts_above_1"] += bool((kl > 1).any()); c["texts_above_0.1"] += bool((kl > 0.1).any())


def figures(c):
    n = max(1, c["positions"])
    return {"texts": c["texts"], "positions": c["positions"], "mean_kl": round(c["kl"] / n, 5),
            "positions_above_0.1_pct": round(100 * c["above_0.1"] / n, 3), "positions_above_1_pct": round(100 * c["above_1"] / n, 3),
            "texts_with_a_position_above_0.1_pct": round(100 * c["texts_above_0.1"] / max(1, c["texts"]), 1),
            "texts_with_a_position_above_1_pct": round(100 * c["texts_above_1"] / max(1, c["texts"]), 1),
            "top_token_changed_pct": round(100 * c["top_changed"] / n, 2)}


show = lambda t: tok.decode([int(t)])
rows = [json.loads(l) for l in open(inp, encoding="utf-8") if l.strip()]
groups = collections.defaultdict(lambda: {k: collections.Counter() for k in ("all", "marked", "unmarked", "favoured")})
per_text, top = [], []
with torch.no_grad():
    for r in rows:
        body = r["text"] if "text" in r else r["response"]
        pi = prompt_ids(r)
        enc = tok(body, add_special_tokens=False, return_offsets_mapping=True)
        keep = max(0, max_len - len(pi))
        ids, off = enc["input_ids"][:keep], enc["offset_mapping"][:keep]
        first = 0 if pi else 1                              # a raw text: its first token has nothing before it
        if len(ids) - first < 1:
            continue
        seq = pi + ids
        s0 = len(pi) + first - 1                            # sequence index of the state behind the first figure
        h0, h1 = hidden(models["current"], seq, len(pi) + first), hidden(models["edited"], seq, len(pi) + first)
        kls, changed, ups, downs, probs = [], [], [], [], []
        for a in range(0, len(h0), CHUNK):                  # memory: one chunk of [positions x vocabulary] at a time
            l0 = torch.log_softmax(models["current"].get_output_embeddings()(h0[a:a + CHUNK]).float(), -1)
            l1 = torch.log_softmax(models["edited"].get_output_embeddings()(h1[a:a + CHUNK]).float(), -1)
            p0, p1 = l0.exp(), l1.exp()
            kls.append((p0 * (l0 - l1)).sum(-1).clamp_min(0).cpu()); changed.append((l0.argmax(-1) != l1.argmax(-1)).cpu())
            up, down = (p1 - p0).argmax(-1), (p1 - p0).argmin(-1)
            ups.append(up.cpu()); downs.append(down.cpu())
            probs.append(torch.stack([p0.gather(1, up[:, None])[:, 0], p1.gather(1, up[:, None])[:, 0],
                                      p0.gather(1, down[:, None])[:, 0], p1.gather(1, down[:, None])[:, 0]], 1).cpu())
            del l0, l1, p0, p1
        kl, ch, up, down, pr = torch.cat(kls), torch.cat(changed), torch.cat(ups), torch.cat(downs), torch.cat(probs)
        mk = torch.zeros(len(kl), dtype=torch.bool)
        for p in marked(r.get("target"), off, len(pi)):
            if 0 <= p - s0 < len(kl):
                mk[p - s0] = True
        name = r.get("group", "all"); g = groups[name]
        tally(g["all"], kl, ch)
        if mk.any():
            tally(g["marked"], kl[mk], ch[mk])
            for t in up[mk & (kl > 0.1)].tolist():
                g["favoured"][t] += 1
        if "target" in r:                                   # a text with marks: its other positions are the unmarked ones
            tally(g["unmarked"], kl[~mk], ch[~mk])
        for k in kl.topk(min(3, len(kl))).indices.tolist():  # at most 3 positions per text in the list of largest effects
            if kl[k] <= 0.1:
                continue
            j = first + k                                    # index, in the answer, of the token being predicted
            at = off[j][0]
            top.append({"kl": round(float(kl[k]), 3), "id": r["id"], "group": name, "at_char": at, "marked": bool(mk[k]),
                        "context": body[max(0, at - 80):at], "token_in_the_text": show(ids[j]),
                        "favoured": {"token": show(up[k]), "p_current": round(float(pr[k, 0]), 4), "p_edited": round(float(pr[k, 1]), 4)},
                        "disfavoured": {"token": show(down[k]), "p_current": round(float(pr[k, 2]), 4), "p_edited": round(float(pr[k, 3]), 4)}})
        per_text.append({"id": r["id"], "group": name, "positions": len(kl), "mean_kl": round(float(kl.mean()), 5),
                         "max_kl": round(float(kl.max()), 3), "truncated": len(enc["input_ids"]) > keep,
                         **({"marked_positions": int(mk.sum()), "marked_above_0.1": int((kl[mk] > 0.1).sum())} if "target" in r else {})})
        del h0, h1

by_group = {}
for name, g in groups.items():
    by_group[name] = figures(g["all"])
    if g["marked"]["positions"]:
        n = max(1, g["marked"]["above_0.1"])
        by_group[name]["marked_positions"] = {**figures(g["marked"]), "favoured_where_above_0.1": [
            {"token": show(t), "share_pct": round(100 * c / n, 1)} for t, c in g["favoured"].most_common(5)]}
        by_group[name]["unmarked_positions_of_marked_texts"] = figures(g["unmarked"])
with open(out_json, "w", encoding="utf-8") as f:
    json.dump({"by_group": by_group, "largest_effects": sorted(top, key=lambda t: -t["kl"])[:TOP], "texts": per_text},
              f, ensure_ascii=False, indent=1)
print(json.dumps({"texts": len(per_text)}))
