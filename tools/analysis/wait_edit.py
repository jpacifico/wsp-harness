"""The edit suggested by the branch-point attribution, and its offline comparison with the Mythos edit.

Edit: remove the unembedding direction of the restart token(s) from the attention output of the named layers,
    u = normalised (1 + w_norm) * (E[token] - mean_t E[t]),   W_o <- (I - u u^T) W_o.
With several tokens, u is replaced by an orthonormal basis of their directions.

Usage:
  python wait_edit.py build OUT_DIR [layers] [tokens]      write the edited o_proj tensors (safetensors) + a summary
  python wait_edit.py logp RESULTS.pt EDIT_DIR OUT.pt [device]
      log p of the actual next token, under the edit, at the positions recorded by restart_checks.py
Env: WSP_ORIG; WSP_MYTHOS10 (optional for build: comparison with the Mythos edit); WSP_RUNS (logp).
"""
import gzip, json, os, sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ORIG = Path(os.environ["WSP_ORIG"])
NAME = "model.language_model.layers.{}.self_attn.o_proj.weight"


def wmap(d):
    return json.loads((d / "model.safetensors.index.json").read_text())["weight_map"]


def load(d, name):
    with safe_open(str(d / wmap(d)[name]), "pt") as h:
        return h.get_tensor(name).float()


def build(out, layers=(15, 19, 23), tokens=("ĠWait",)):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ORIG))
    emb = load(ORIG, "model.language_model.embed_tokens.weight")
    scale = 1 + load(ORIG, "model.language_model.norm.weight")
    if len(tokens) == 1 and tokens[0].startswith("random:"):  # control: a random direction, same layers and rank
        g = torch.Generator().manual_seed(int(tokens[0].split(":")[1]))
        V = torch.randn(emb.shape[1], 1, generator=g)
    else:
        V = torch.stack([(emb[tok.convert_tokens_to_ids(t)] - emb.mean(0)) * scale for t in tokens], 1)
    Q, _ = torch.linalg.qr(V)                                  # orthonormal basis, hidden x k
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    tensors, summary = {}, {"tokens": list(tokens), "layers": list(layers), "per_layer": {}}
    mythos_dir = Path(os.environ["WSP_MYTHOS10"]) if os.environ.get("WSP_MYTHOS10") else None   # optional comparison
    for L in layers:
        W = load(ORIG, NAME.format(L))
        Wn = W - Q @ (Q.T @ W)
        tensors[NAME.format(L)] = Wn.to(torch.bfloat16).contiguous()
        dW = Wn - W
        summary["per_layer"][L] = {"relative_change": float(dW.norm() / W.norm())}
        if mythos_dir:
            dM = load(mythos_dir, NAME.format(L)) - W
            summary["per_layer"][L].update(mythos_relative_change=float(dM.norm() / W.norm()),
                                           cosine_with_mythos_change=float((dW * dM).sum() / (dW.norm() * dM.norm())))
    save_file(tensors, str(out / "o_proj.safetensors"))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def edited_tensors(edit_dir):
    with safe_open(str(Path(edit_dir) / "o_proj.safetensors"), "pt") as h:
        return {int(k.split(".layers.")[1].split(".")[0]): h.get_tensor(k).float() for k in h.keys()}


def logp(results, edit_dir, out, device="cpu"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    R = torch.load(results)
    by_seq = {}
    for i, r in enumerate(R["records"]):
        by_seq.setdefault(r["seq"], []).append(i)
    runs = Path(os.environ["WSP_RUNS"]) / "Qwen3.5-0.8B"
    tok = AutoTokenizer.from_pretrained(str(ORIG))
    prompts = {json.loads(l)["id"]: json.loads(l)["prompt"] for l in open(runs / "wsp/prompts/diagnosis.jsonl")}
    rows = {json.loads(l)["id"]: json.loads(l) for l in gzip.open(runs / "wsp/runs/01_diagnosis.jsonl.gz", "rt")}
    model = AutoModelForCausalLM.from_pretrained(str(ORIG), dtype=torch.float32).to(device).eval()
    dec = model.get_decoder()
    for L, W in edited_tensors(edit_dir).items():
        dec.layers[L].self_attn.o_proj.weight.data.copy_(W.to(device))
    emb = dec.embed_tokens.weight.data
    lp = {}
    with torch.no_grad():
        for k, (sid, idxs) in enumerate(by_seq.items()):
            r = rows[sid]
            p_ids = tok(tok.apply_chat_template([{"role": "user", "content": prompts[r["item"]]}], tokenize=False,
                                                add_generation_prompt=True, enable_thinking=True), add_special_tokens=False)["input_ids"]
            ids = tok(r["response"], add_special_tokens=False)["input_ids"]
            rec = [R["records"][i] for i in idxs]
            full = p_ids + ids[:max(x["pos"] for x in rec) + 2]
            x = torch.tensor([full], device=device)
            h = dec(input_ids=x).last_hidden_state[0]
            pos = torch.tensor([len(p_ids) + x_["pos"] for x_ in rec], device=device)
            lsm = torch.log_softmax((h[pos] @ emb.T).float(), -1)
            vals = lsm.gather(1, x[0, pos + 1][:, None]).squeeze(1).tolist()
            for i, v, x_ in zip(idxs, vals, rec):
                assert full[len(p_ids) + x_["pos"] + 1] == x_["next"]
                lp[i] = v
            if device == "mps":
                torch.mps.empty_cache()
            print(f"  {k + 1}/{len(by_seq)}", flush=True)
    torch.save(lp, out)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        layers = tuple(int(v) for v in sys.argv[3].split(",")) if len(sys.argv) > 3 else (15, 19, 23)
        tokens = tuple(sys.argv[4].split(",")) if len(sys.argv) > 4 else ("ĠWait",)
        build(sys.argv[2], layers, tokens)
    else:
        logp(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5] if len(sys.argv) > 5 else "cpu")
