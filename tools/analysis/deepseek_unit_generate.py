"""DeepSeek, step 3: generation. Saved answers of the original model (Stage 1 probe, test half) are cut right after
</think>; the final answer is generated again without the unit (control) and with it (two conditions, strength 10).
Graded with the probe's own language reader and the harness's math check. DeepSeek sampling: temperature 0.6, top-p 0.95.
Usage: python tools/analysis/deepseek_unit_generate.py WORKDIR OUT.json   (after deepseek_unit_eval.py)"""
import gzip, json, re, sys, time, collections
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
S = Path(sys.argv[1]); OUT = sys.argv[2]; dev = "mps"; MAXNEW = 1024; BATCH = 8
sys.path.insert(0, "."); sys.path.insert(0, "harness")
from steps_probe import make_language_reader, language_verdict
from _checks import check_task
read = make_language_reader()
tok = AutoTokenizer.from_pretrained(str(S / "ds_model")); tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(str(S / "ds_model"), dtype=torch.bfloat16).to(dev).eval()
U = torch.load(S / "ds_unit.pt"); j = U["unit"]; mlp = model.model.layers[-1].mlp
base = {n: getattr(mlp, n).weight.detach().clone() for n in ("gate_proj", "up_proj", "down_proj")}
def set_unit(on):
    with torch.no_grad():
        for n in base: getattr(mlp, n).weight.copy_(base[n])
        if on:
            mlp.gate_proj.weight[j] = (4.0 * (U["G"] - U["theta"] * U["cdir"] / U["mu_c"])).to(dev).to(torch.bfloat16)
            mlp.up_proj.weight[j] = ((U["Ld"] - U["l0"] * U["cdir"] / U["mu_c"]) / (U["l1"] - U["l0"])).to(dev).to(torch.bfloat16)
            mlp.down_proj.weight[:, j] = (10.0 * U["e"]).to(dev).to(torch.bfloat16)
prompts = {json.loads(l)["id"]: json.loads(l) for l in open(S / "ds/prompts.jsonl")}
items = {i["id"]: i for i in json.load(open("eval/probes/deepseek_fr.json"))["items"]}
scores = json.load(gzip.open(S / "ds/scores.json.gz", "rt"))["original"]
think = tok.convert_tokens_to_ids("</think>")
num = lambda it: int(it.rsplit("_", 1)[1])
pick = collections.defaultdict(list)
for rid, sc in scores.items():
    cat = re.sub(r"_\d+$", "", sc["item"])
    if num(sc["item"]) % 2 == 0 or "</think>" not in sc["response"]: continue        # test half only
    key = cat + (":not_fr" if cat.startswith("fr") and sc["measures"].get("answer_fr") is False else "")
    pick[key].append(rid)
want = {"fr_math:not_fr": 30, "fr_general:not_fr": 25, "fr_math": 15, "en_math": 20, "en_general": 15}
rows = [rid for k, n in want.items() for rid in pick[k][:n]]
print({k: min(len(pick[k]), n) for k, n in want.items()}, flush=True)
forks = []
for rid in rows:
    sc = scores[rid]; resp = sc["response"]; cut = resp.rfind("</think>") + len("</think>")
    p = tok.apply_chat_template([{"role": "user", "content": prompts[rid]["prompt"]}], tokenize=False, add_generation_prompt=True)
    ids = tok(p + resp[:cut] + "\n\n", add_special_tokens=False)["input_ids"]
    forks.append({"id": rid, "item": sc["item"], "cat": re.sub(r"_\d+$", "", sc["item"]), "ids": ids, "reasoning": resp[:cut]})
forks.sort(key=lambda f: len(f["ids"]))
stop = [tok.eos_token_id]; res = []; t0 = time.time()
for arm in ("control", "unit"):
    set_unit(arm == "unit")
    for b in range(0, len(forks), BATCH):
        grp = forks[b:b + BATCH]; L = max(len(f["ids"]) for f in grp)
        x = torch.tensor([[tok.pad_token_id or 0] * (L - len(f["ids"])) + f["ids"] for f in grp], device=dev)
        m = torch.tensor([[0] * (L - len(f["ids"])) + [1] * len(f["ids"]) for f in grp], device=dev)
        torch.manual_seed(500 + b)
        with torch.no_grad():
            g = model.generate(input_ids=x, attention_mask=m, max_new_tokens=MAXNEW, do_sample=True, temperature=0.6, top_p=0.95,
                               eos_token_id=stop, pad_token_id=tok.pad_token_id or 0)
        for f, out in zip(grp, g[:, L:].tolist()):
            end = next((k for k, t in enumerate(out) if t in stop), None); out = out[:end] if end is not None else out
            ans = "\n\n" + tok.decode(out, skip_special_tokens=True)
            lang = "fr" if f["cat"].startswith("fr") else "en"
            meas = items[f["item"]]["measures"]
            correct = check_task(f["reasoning"] + ans, meas["correct"]["checks"])[0] if "correct" in meas else None
            res.append({"id": f["id"], "cat": f["cat"], "arm": arm, "lang_ok": language_verdict(read, ans, lang), "correct": correct,
                        "cut": end is None, "n_new": len(out), "answer": ans})
        json.dump(res, open(OUT, "w"), ensure_ascii=False)
        print(f"{arm} {min(b + BATCH, len(forks))}/{len(forks)} [{(time.time() - t0) / 60:.1f} min]", flush=True)
        torch.mps.empty_cache()
