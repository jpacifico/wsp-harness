# Can the network's own state tell marked positions from the others? Called by the worker only.
#
# Each text (a prompt and a saved answer, or a raw text) is fed back to the model in one forward pass (teacher-forced).
# Positions are marked in characters of the answer (or of the text):
#   "target": positions of interest;   "other": positions to tell them from;   "ignore": positions left out.
#   A mark is a number c (the state from which the model writes what comes at character c) or a pair [start, end]
#   (every token inside the span). If no text has "other" marks, every position that is neither target nor ignored is
#   "other".
# The texts are split in two halves by a hash of their id. On the first half, at the input of each requested MLP:
#   - two directions separating target from other: the difference of their means, and the same difference whitened by
#     the covariance of the activations (within the two sets, with a small ridge);
#   - an offset direction (the mean of the other positions), whose projection is nearly constant: it lets a unit of an
#     MLP without bias compare a projection with a threshold;
#   - thresholds: quantiles of the projection of the other positions;
#   - the quietest units of the MLP on these texts;
#   - a scale: the typical norm of the residual stream after the block and of what the MLP adds to it.
# On the second half, for each direction and threshold: the share of target positions above, the share of texts with a
# target whose targets are caught at least once, the share of other positions above, and the share of texts with at
# least one other position above. A detector is consulted at every position of every text: the last figure is the one
# that says whether it can be left on. For a gated MLP, also the activation of the ready-made unit (through the MLP's
# own activation function) at the target and at the other positions: what its column of down_proj is multiplied by.
# Nothing is fitted to desired outputs: the inputs are activations and the marks.
#
# Output: OUT.json (tables per layer, highest other positions with their context) and OUT.pt (directions, offset,
# thresholds, scale, and for a gated MLP the ready-made rows of gate_proj and up_proj for one unit).
import sys, json, os, hashlib, statistics, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_dir, inp, out_json, out_pt, layers_s, every, max_len = sys.argv[1:8]
layers, every, max_len = [int(x) for x in layers_s.split(",")], max(1, int(every)), int(max_len)
SHARP, RIDGE, MAX_OTHER = 4.0, 0.1, 60000                 # slope of the gate, ridge of the covariance, other positions kept per layer
QUANTILES = (("p99", 0.99), ("p99.9", 0.999), ("p99.99", 0.9999), ("max", 1.0))
# Optional ([harness] guardrails = ["rates"]): how often each threshold is exceeded at the other positions, per 1,000
# positions and per text. The share of texts touched grows with their length whatever the detector.
RATES = os.environ.get("WSP_DETECTOR_RATES") == "1"

device = os.environ.get("WSP_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
tok = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16).to(device).eval()
blocks = model.get_decoder().layers
for L in layers:
    assert 0 <= L < len(blocks), f"Layer {L} out of range (0..{len(blocks) - 1})"
gated = all(hasattr(blocks[L].mlp, n) for L in layers for n in ("gate_proj", "up_proj", "down_proj"))

cap = {}
def keep_in(key):
    def hook(module, args):
        cap[key] = args[0][0].detach().float()
    return hook
def keep_norm(key):
    def hook(module, args, output):
        cap[key] = (output[0] if isinstance(output, (tuple, list)) else output)[0].detach().float().norm(dim=-1)
    return hook
for L in layers:
    blocks[L].mlp.register_forward_pre_hook(keep_in(f"x{L}"))
    blocks[L].mlp.register_forward_hook(keep_norm(f"m{L}"))
    blocks[L].register_forward_hook(keep_norm(f"r{L}"))
    if gated:
        blocks[L].mlp.down_proj.register_forward_pre_hook(keep_in(f"a{L}"))


def prompt_ids(r):
    if "text" in r:
        return []
    m = r["messages"] if "messages" in r else [{"role": "user", "content": r["prompt"]}]
    if "messages" not in r and r.get("system"):
        m = [{"role": "system", "content": r["system"]}] + m
    kw = {**json.loads(os.environ.get("WSP_CHAT_KWARGS") or "{}"), **(r.get("chat_template_kwargs") or {})}
    return tok(tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, **kw), add_special_tokens=False)["input_ids"]


def marked(marks, off, n_prompt):
    """Sequence indices of the marked positions. off: character span of each token of the answer."""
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


rows = [json.loads(l) for l in open(inp, encoding="utf-8") if l.strip()]
explicit_other = any("other" in r for r in rows)
half = lambda r: int(hashlib.sha1(str(r["id"]).encode()).hexdigest(), 16) % 2
texts = []
for r in rows:
    body = r["text"] if "text" in r else r["response"]
    pi = prompt_ids(r)
    enc = tok(body, add_special_tokens=False, return_offsets_mapping=True)
    keep_n = max(0, max_len - len(pi))
    ids, off = enc["input_ids"][:keep_n], enc["offset_mapping"][:keep_n]
    seq = pi + ids
    if len(seq) < 2:
        continue
    T = marked(r.get("target"), off, len(pi))
    I = marked(r.get("ignore"), off, len(pi))
    O = marked(r.get("other"), off, len(pi)) if explicit_other else set(range(len(pi), len(seq))) - T - I
    T, O = sorted(t for t in T if t < len(seq)), sorted(o for o in O - set(T) if o < len(seq))
    texts.append({"id": r["id"], "half": half(r), "seq": seq, "n_prompt": len(pi), "off": off, "body": body, "T": T, "O": O,
                  "truncated": len(enc["input_ids"]) > keep_n})
for h, name in ((0, "first"), (1, "second")):
    for key, what in (("T", "target"), ("O", "other")):
        if not any(t[key] for t in texts if t["half"] == h):
            sys.exit(f"No {what} position in the {name} half of the texts (the halves are drawn from the ids): add texts.")


@torch.no_grad()
def forward(t):
    model.get_decoder()(input_ids=torch.tensor([t["seq"]], device=device))


# ---- first half: activations at the target positions and at a sample of the other positions
train = [t for t in texts if t["half"] == 0]
test = [t for t in texts if t["half"] == 1]
per_text = max(8, MAX_OTHER // max(1, len(train)))
XA, XB = {L: [] for L in layers}, {L: [] for L in layers}
unit_sum = {L: 0 for L in layers}; unit_n = 0
norm_sum = {L: {"m": 0.0, "r": 0.0} for L in layers}
for t in train:
    forward(t)
    o = t["O"][::every]
    if len(o) > per_text:
        o = o[::-(-len(o) // per_text)]
    for L in layers:
        x = cap[f"x{L}"]
        if t["T"]:
            XA[L].append(x[t["T"]].cpu())
        if o:
            XB[L].append(x[o].cpu())
        for k in ("m", "r"):
            norm_sum[L][k] += float(cap[f"{k}{L}"][t["n_prompt"]:].sum())
        if gated:
            unit_sum[L] = unit_sum[L] + cap[f"a{L}"][t["n_prompt"]:].abs().sum(0).cpu()
    unit_n += len(t["seq"]) - t["n_prompt"]

D, summary = {}, {}
for L in layers:
    xa, xb = torch.cat(XA[L]), torch.cat(XB[L])
    diff = xa.mean(0) - xb.mean(0)
    C = torch.cov(torch.cat([xa - xa.mean(0), xb - xb.mean(0)]).T)
    C = C + RIDGE * C.diag().mean() * torch.eye(C.shape[0])
    dirs = {"mean_difference": diff / diff.norm()}
    w = torch.linalg.solve(C, diff)
    dirs["whitened"] = w / w.norm()
    c = xb.mean(0); c = c / c.norm()
    mu = float((xb @ c).mean()); cv = float((xb @ c).std()) / abs(mu)
    d = {"offset": c, "offset_mean": mu, "directions": dirs, "thresholds": {}, "target_mean": {}, "other_mean": {}, "gate_row": {},
         "up_row_constant": c / mu}
    for kind, v in dirs.items():
        pb = xb @ v
        d["thresholds"][kind] = {q: float(torch.quantile(pb, p)) if p < 1 else float(pb.max()) for q, p in QUANTILES}
        d["target_mean"][kind], d["other_mean"][kind] = float((xa @ v).mean()), float(pb.mean())
        d["gate_row"][kind] = {q: SHARP * (v - th * c / mu) for q, th in d["thresholds"][kind].items()}
    if gated:
        share = (unit_sum[L] / max(1, unit_n)) * blocks[L].mlp.down_proj.weight.detach().float().norm(dim=0).cpu()
        order = share.argsort()[:8]
        d["quiet_units"] = [{"unit": int(u), "share_of_output": float(share[u] / share.sum())} for u in order]
    d["scale"] = {"residual_stream_norm": norm_sum[L]["r"] / max(1, unit_n), "mlp_output_norm": norm_sum[L]["m"] / max(1, unit_n)}
    D[L] = d
    summary[L] = {"train_positions": {"target": len(xa), "other": len(xb)},
                  "offset": {"mean_projection": round(mu, 3), "coefficient_of_variation": round(cv, 4)},
                  "scale": {k: round(v, 3) for k, v in d["scale"].items()}}
del XA, XB


# ---- second half: every target and other position, through each direction and threshold
def auc(a, b):
    if len(b) > 200000:
        b = b[torch.randperm(len(b), generator=torch.Generator().manual_seed(0))[:200000]]
    v = torch.cat([a, b]); rk = v.argsort().argsort().double() + 1
    return float((rk[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))


stat = {L: {k: {q: {"ta": 0, "tt": 0, "oa": 0, "ot": 0, "at": 0.0, "ao": 0.0, "ao_min": 0.0} for q, _ in QUANTILES}
            for k in D[L]["directions"]} for L in layers}
act = {L: getattr(blocks[L].mlp, "act_fn", None) or torch.nn.functional.silu for L in layers}
proj = {L: {k: {"a": [], "b": []} for k in D[L]["directions"]} for L in layers}
alarms = {L: [] for L in layers}
n_t = n_o = texts_t = texts_o = 0
other_len = []                                            # number of other positions of each held-out text that has some
for t in test:
    forward(t)
    n_t += len(t["T"]); n_o += len(t["O"]); texts_t += bool(t["T"]); texts_o += bool(t["O"])
    if t["O"]:
        other_len.append(len(t["O"]))
    for L in layers:
        x = cap[f"x{L}"]; d = D[L]
        xt, xo = x[t["T"]].cpu(), x[t["O"]].cpu()
        ct, co = (xt @ d["offset"]) / d["offset_mean"], (xo @ d["offset"]) / d["offset_mean"]
        for kind, v in d["directions"].items():
            pt, po = xt @ v, xo @ v
            proj[L][kind]["a"].append(pt); proj[L][kind]["b"].append(po)
            for q, th in d["thresholds"][kind].items():          # as the unit computes it: against the offset projection
                a, b = pt - th * ct > 0, po - th * co > 0
                s = stat[L][kind][q]
                s["ta"] += int(a.sum()); s["tt"] += bool(a.any()); s["oa"] += int(b.sum()); s["ot"] += bool(b.any())
                if len(po):
                    s.setdefault("oc", []).append(int(b.sum()))      # other positions above, in this text
                if gated:                                        # the unit itself: act(gate_row . x) * (up_row . x)
                    ut, uo = act[L](SHARP * (pt - th * ct)) * ct, act[L](SHARP * (po - th * co)) * co
                    s["at"] += float(ut.sum()); s["ao"] += float(uo.sum())
                    s["ao_min"] = min(s["ao_min"], float(uo.min())) if len(uo) else s["ao_min"]
            if kind == "whitened" and len(po):
                k = int(po.argmax()); j = t["O"][k] - t["n_prompt"]
                end = t["off"][j][1] if 0 <= j < len(t["off"]) else 0
                alarms[L].append({"id": t["id"], "at_char": end, "projection": round(float(po[k]), 3),
                                  "context": t["body"][max(0, end - 80):end]})
pct = lambda a, b: round(100 * a / b, 2) if b else None
for L in layers:
    s = summary[L]
    s["heldout_positions"] = {"target": n_t, "other": n_o, "texts_with_target": texts_t, "texts_with_other": texts_o,
                              **({"other_per_text_median": statistics.median(other_len)} if RATES and other_len else {})}
    s["auc"] = {k: round(auc(torch.cat(p["a"]), torch.cat(p["b"])), 4) for k, p in proj[L].items()}
    s["thresholds"] = [{"direction": kind, "quantile_of_other": q, "threshold": round(D[L]["thresholds"][kind][q], 3),
                        "target_positions_above_pct": pct(v["ta"], n_t), "texts_with_target_caught_pct": pct(v["tt"], texts_t),
                        "other_positions_above_pct": pct(v["oa"], n_o), "texts_with_other_touched_pct": pct(v["ot"], texts_o),
                        **({"other_positions_above_per_1000": round(1000 * v["oa"] / n_o, 2) if n_o else None,
                            "other_positions_above_per_text_median": statistics.median(v["oc"]) if v.get("oc") else None}
                           if RATES else {}),
                        **({"unit_activation": {"target_mean": round(v["at"] / max(1, n_t), 3), "other_mean": round(v["ao"] / max(1, n_o), 4),
                                                "other_min": round(v["ao_min"], 3)}} if gated else {})}
                       for kind in stat[L] for q, v in stat[L][kind].items()]
    s["projection_means"] = {k: {"target": round(D[L]["target_mean"][k], 3), "other": round(D[L]["other_mean"][k], 3)} for k in D[L]["directions"]}
    if gated:
        s["quiet_units"] = [{"unit": u["unit"], "share_of_output_pct": round(100 * u["share_of_output"], 5)} for u in D[L]["quiet_units"]]
    s["highest_other_positions"] = sorted(alarms[L], key=lambda a: -a["projection"])[:10]

res = {"layers": layers, "read_at": "input of the MLP of each layer", "other_positions": "marked" if explicit_other else "every unmarked position",
       "texts": {"first_half": len(train), "second_half": len(test), "truncated": sum(t["truncated"] for t in texts)},
       "gated_mlp": gated, "by_layer": {str(L): summary[L] for L in layers}}
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
torch.save({"layers": layers, "sharpness": SHARP, "by_layer": D}, out_pt)
print(json.dumps({"texts": len(texts), "layers": layers}))
