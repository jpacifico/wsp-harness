#!/usr/bin/env python3
"""wsp: tools of the Weight-Space Programming harness for Chocolatine.

Reading the weights (free; `wsp <command> -h` for details):
  status                          phase, remaining budget, applied edits
  list [--filter TXT]             list of tensors (name, shape)
  stats NAME [--topk K]           statistics of a tensor (current weights)
  diff NAME [--ref base|original] difference with the reference model (base) or the original model
  diff-summary [--ref ...]        most modified tensors and layers

Model runs (1 run each):
  run PROMPTS.jsonl OUT.jsonl [--max-tokens N]
  trace TEXTS.jsonl OUT.pt --layers 10,15 [--mode summary|tokens|attn] [--keys resid,mlp_out,attn_out]

Edits ("edit" phase only):
  apply edits/NNN_name.py         apply an edit
  undo                            undo the last edit

Runs and edits are executed by the GPU worker, outside the sandbox: wsp sends it the request
and waits for its answer. The worker keeps the budget.

Reserved for the pipeline: worker, rebuild, set-phase.
"""
import argparse, json, os, sys, shutil, subprocess, time, importlib.util, math, re

HARNESS = os.path.dirname(os.path.abspath(__file__))
CFG = json.load(open(os.path.join(HARNESS, "config.json")))
WORK = CFG["work"]
STATE_PATH = os.path.join(HARNESS, "state.json")
ORIG, CUR = os.path.join(HARNESS, "models", "original"), os.path.join(HARNESS, "models", "current")
# Reference model for the diffs (models/base; models/qwen_base in the first Chocolatine runs)
BASE = next((d for d in (os.path.join(HARNESS, "models", x) for x in ("base", "qwen_base")) if os.path.isdir(d)),
            os.path.join(HARNESS, "models", "base"))
APPLIED = os.path.join(HARNESS, "edits_applied")
QUEUE = os.path.join(WORK, "queue")
PENDING = os.path.join(WORK, "cache", "pending")
# Generation backend: vLLM, or transformers for architectures vLLM does not run (e.g. BitNet)
GEN = os.path.join(HARNESS, "_gen_hf.py" if CFG.get("backend") == "transformers" else "_gen.py")
TRACE = os.path.join(HARNESS, "_trace.py")
ADMIN = {"worker", "rebuild", "set-phase"}
PHASES = ("audit", "edit", "closed")


class HarnessError(Exception):
    pass

def fail(msg):
    raise HarnessError(msg)

def setup_env(admin):
    # Caches in a folder the process can write to: Astra's workspace (sandbox) or the harness (pipeline, worker)
    root = os.path.join(HARNESS if admin else WORK, "cache")
    for var, sub in [("HF_HOME", "hf"), ("XDG_CACHE_HOME", "xdg"), ("VLLM_CACHE_ROOT", "vllm"),
                     ("TRITON_CACHE_DIR", "triton"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TMPDIR", "tmp")]:
        os.environ[var] = os.path.join(root, sub)
        os.makedirs(os.environ[var], exist_ok=True)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING")


# ---------- state (written only by the worker and the pipeline) ----------
def load_state():
    with open(STATE_PATH) as f:
        return json.load(f)

def save_state(s):
    tmp = STATE_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(s, f, indent=2, ensure_ascii=False)
    os.replace(tmp, STATE_PATH)

def log(s, **kw):
    s["log"].append({"time": time.strftime("%Y-%m-%d %H:%M:%S"), **kw})


# ---------- weights ----------
def weight_map(d):
    p = os.path.join(d, "model.safetensors.index.json")
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)["weight_map"]
    from safetensors import safe_open
    with safe_open(os.path.join(d, "model.safetensors"), "pt") as h:
        return {k: "model.safetensors" for k in h.keys()}

def get_tensor(d, name):
    from safetensors import safe_open
    wm = weight_map(d)
    if name not in wm:
        fail(f"Unknown tensor: {name} (see `wsp list`)")
    with safe_open(os.path.join(d, wm[name]), "pt") as h:
        return h.get_tensor(name)

def tensor_from(path, name):
    from safetensors import safe_open
    with safe_open(path, "pt") as h:
        return h.get_tensor(name)

def shapes(d):
    from safetensors import safe_open
    wm, out = weight_map(d), {}
    for shard in sorted(set(wm.values())):
        with safe_open(os.path.join(d, shard), "pt") as h:
            for k in h.keys():
                out[k] = h.get_slice(k).get_shape()
    return out

def total_params():
    return sum(math.prod(sh) for sh in shapes(ORIG).values())

def summarize(t, topk=10):
    import numpy as np
    x = t.float()
    out = {"shape": list(x.shape), "mean": round(x.mean().item(), 6), "std": round(x.std().item(), 6),
           "abs_max": round(x.abs().max().item(), 6), "norm": round(x.norm().item(), 4)}
    flat = x.flatten()
    k = min(topk, flat.numel())
    idx = flat.abs().topk(k).indices
    out["top_abs"] = [{"index": [int(v) for v in np.unravel_index(int(i), tuple(x.shape))],
                       "value": round(float(flat[i]), 6)} for i in idx]
    if x.dim() == 2:
        rn, cn = x.norm(dim=1), x.norm(dim=0)
        out["rows_largest_norm"] = [[int(i), round(float(rn[i]), 4)] for i in rn.topk(min(k, rn.numel())).indices]
        out["cols_largest_norm"] = [[int(i), round(float(cn[i]), 4)] for i in cn.topk(min(k, cn.numel())).indices]
    return out

def write_tensors(new, d=CUR):
    """Replace whole tensors in the .safetensors files of d. Everything is checked before writing."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    names = {torch.bfloat16: "BF16", torch.float16: "F16", torch.float32: "F32"}
    wm, by_shard = weight_map(d), {}
    for k in new:
        if k not in wm:
            fail(f"Unknown tensor: {k}")
        by_shard.setdefault(wm[k], []).append(k)
    for shard, keys in by_shard.items():
        with safe_open(os.path.join(d, shard), "pt") as h:
            for k in keys:
                sl, v = h.get_slice(k), new[k]
                if tuple(v.shape) != tuple(sl.get_shape()):
                    fail(f"Shape changed for {k}: {tuple(sl.get_shape())} -> {tuple(v.shape)}")
                if names.get(v.dtype) != sl.get_dtype():
                    fail(f"Dtype changed for {k}: {sl.get_dtype()} -> {v.dtype}")
                if not torch.isfinite(v).all():
                    fail(f"Non-finite values (NaN/inf) in {k}")
    changed = 0
    for shard, keys in by_shard.items():
        p = os.path.join(d, shard)
        tensors = load_file(p)
        for k in keys:
            changed += int((new[k] != tensors[k]).sum())
            tensors[k] = new[k].contiguous()
        save_file(tensors, p + ".tmp", metadata={"format": "pt"})
        os.replace(p + ".tmp", p)
    return changed


# ---------- read-only commands (inside the sandbox) ----------
def cmd_status(a):
    s = load_state()
    total = total_params()
    changed = sum(e["changed"] for e in s["edits"])
    print(json.dumps({
        "phase": s["phase"],
        "budget_used": {ph: f"{s['runs_used'].get(ph, 0)}/{lim}" for ph, lim in CFG["budget"].items()},
        "edits": [{"n": e["n"], "file": os.path.basename(e["script"]), "description": e["description"],
                   "tensors": e["keys"], "weights_changed": e["changed"], "percent": e["percent"]}
                  for e in s["edits"]],
        "total_weights_changed_pct": round(100 * changed / total, 5),
    }, indent=1, ensure_ascii=False))

def cmd_list(a):
    for k, sh in sorted(shapes(CUR).items()):
        if not a.filter or a.filter in k:
            print(k, list(sh))

def cmd_stats(a):
    print(json.dumps(summarize(get_tensor(CUR, a.name), a.topk), indent=1))

def cmd_diff(a):
    import torch
    ref_dir = BASE if a.ref == "base" else ORIG
    cur, ref = get_tensor(CUR, a.name).float(), get_tensor(ref_dir, a.name).float()
    d = cur - ref
    out = summarize(d, a.topk)
    out["relative_change"] = round(d.norm().item() / (ref.norm().item() + 1e-12), 6)
    out["changed_fraction"] = round((d != 0).float().mean().item(), 6)
    if d.dim() == 2 and d.abs().max() > 0:
        if d.numel() <= 1e8:
            S = torch.linalg.svdvals(d)
            e = S ** 2 / (S ** 2).sum()
            out["top_singular_values"] = [round(float(v), 4) for v in S[:a.rank]]
            out["energy_in_top_rank"] = round(float(e[:a.rank].sum()), 4)
        else:
            out["svd"] = "skipped (tensor too large)"
    print(json.dumps(out, indent=1))

def cmd_diff_summary(a):
    from safetensors import safe_open
    ref_dir = BASE if a.ref == "base" else ORIG
    wc, wr = weight_map(CUR), weight_map(ref_dir)
    rows, per_layer = [], {}
    for shard in sorted(set(wc.values())):
        with safe_open(os.path.join(CUR, shard), "pt") as h:
            for k in h.keys():
                if k not in wr:
                    continue
                c, r = h.get_tensor(k).float(), get_tensor(ref_dir, k).float()
                rel = (c - r).norm().item() / (r.norm().item() + 1e-12)
                rows.append((rel, k))
                m = re.search(r"layers\.(\d+)\.", k)
                if m:
                    per_layer.setdefault(int(m.group(1)), []).append(rel)
    rows.sort(reverse=True)
    print(json.dumps({
        "reference": a.ref,
        "most_modified_tensors": [{"tensor": k, "relative_change": round(v, 6)} for v, k in rows[:a.top]],
        "mean_per_layer": {L: round(sum(v) / len(v), 6) for L, v in sorted(per_layer.items())},
    }, indent=1))


# ---------- client: sends a request to the worker and waits for the answer ----------
def submit(job):
    os.makedirs(QUEUE, exist_ok=True)
    base = os.path.join(QUEUE, f"{time.time_ns()}_{os.getpid()}")
    with open(base + ".tmp", "w") as f:
        json.dump(job, f)
    os.replace(base + ".tmp", base + ".job")
    t0, warned = time.time(), False
    while not os.path.exists(base + ".result"):
        waited = time.time() - t0
        if not warned and waited > 60 and os.path.exists(base + ".job"):
            print("(the GPU worker has not picked up the request yet…)", file=sys.stderr, flush=True)
            warned = True
        if waited > CFG["job_timeout_s"]:
            sys.exit("Timeout: the GPU worker is not answering. Stop and report it.")
        time.sleep(2)
    with open(base + ".result") as f:
        res = json.load(f)
    try:
        os.remove(base + ".result")
    except OSError:
        pass
    if not res.get("ok"):
        sys.exit(res.get("error") or "Unknown worker error.")
    return res["result"]

def cmd_run(a):
    print(json.dumps(submit({"cmd": "run", "prompts": a.prompts, "out": a.out, "max_tokens": a.max_tokens}),
                     ensure_ascii=False))

def cmd_trace(a):
    print(json.dumps(submit({"cmd": "trace", "texts": a.texts, "out": a.out, "layers": a.layers,
                             "mode": a.mode, "keys": a.keys}), ensure_ascii=False))

class Weights:
    """W[name] -> float32 copy of the current tensor; W[name] = tensor -> records the edit."""
    def __init__(self, d):
        self.d, self.wm, self.changed = d, weight_map(d), {}
    def __getitem__(self, k):
        if k in self.changed:
            return self.changed[k].clone()
        return get_tensor(self.d, k).float()
    def __setitem__(self, k, v):
        if k not in self.wm:
            raise KeyError(f"Unknown tensor: {k}")
        self.changed[k] = v.detach().float().cpu()
    def keys(self):
        return list(self.wm.keys())

def cmd_apply(a):
    # edit(W) runs here, inside the sandbox. Only the resulting tensors are sent to the worker.
    import torch
    from safetensors.torch import save_file
    if load_state()["phase"] != "edit":
        sys.exit("Edits are not allowed outside the \"edit\" phase.")
    spec = importlib.util.spec_from_file_location("edit_mod", a.file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "edit"):
        sys.exit("The file must define a function edit(W).")
    W = Weights(CUR)
    mod.edit(W)
    if not W.changed:
        sys.exit("No weight was changed.")
    delta = {}
    for k, v in W.changed.items():
        old = get_tensor(CUR, k)
        if tuple(v.shape) != tuple(old.shape):
            sys.exit(f"Shape changed for {k}: {tuple(old.shape)} -> {tuple(v.shape)}")
        if not torch.isfinite(v).all():
            sys.exit(f"Non-finite values (NaN/inf) in {k}")
        delta[k] = v.to(old.dtype).contiguous()
    os.makedirs(PENDING, exist_ok=True)
    dp = os.path.join(PENDING, f"{time.time_ns()}.safetensors")
    save_file(delta, dp)
    res = submit({"cmd": "apply", "delta": dp, "script": a.file, "description": getattr(mod, "DESCRIPTION", "")})
    print(json.dumps({k: res[k] for k in ("n", "description", "keys", "changed", "percent")}, ensure_ascii=False))

def cmd_undo(a):
    print(json.dumps(submit({"cmd": "undo"}), ensure_ascii=False))


# ---------- worker (outside the sandbox): checks every request, keeps the budget ----------
def inside_work(p, must_exist=False):
    if not isinstance(p, str) or not p:
        fail("Missing path.")
    rp, root = os.path.realpath(p), os.path.realpath(WORK)   # realpath: a symlink cannot escape the workspace
    if not rp.startswith(root + os.sep):
        fail(f"Path outside {WORK}: {p}")
    if must_exist and not os.path.isfile(rp):
        fail(f"File not found: {p}")
    return rp

def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

def tail(path, n=15):
    try:
        return "".join(open(path, errors="replace").readlines()[-n:])
    except OSError:
        return ""

def run_script(args, logname):
    logp = os.path.join(HARNESS, "logs", logname)
    with open(logp, "w") as lf:
        rc = subprocess.run([sys.executable] + args, stdout=lf, stderr=subprocess.STDOUT, cwd=HARNESS).returncode
    return rc, logp

def take_budget():
    s = load_state()
    ph = s["phase"]
    used, limit = s["runs_used"].get(ph, 0), CFG["budget"].get(ph, 0)
    if limit == 0:
        fail(f"No run allowed during the \"{ph}\" phase.")
    if used >= limit:
        fail(f"Budget exhausted for the \"{ph}\" phase ({used}/{limit}). Finish with what you have.")
    return ph

def count_run(ph, **kw):
    s = load_state()
    s["runs_used"][ph] = s["runs_used"].get(ph, 0) + 1
    log(s, phase=ph, **kw)
    save_state(s)
    return CFG["budget"][ph] - s["runs_used"][ph]

def job_run(spec):
    ph = take_budget()
    prompts, out = inside_work(spec.get("prompts"), True), inside_work(spec.get("out"))
    rows = read_jsonl(prompts)
    if not rows:
        fail("Empty prompt file.")
    if len(rows) > CFG["max_prompts_per_run"]:
        fail(f"Too many prompts ({len(rows)} > {CFG['max_prompts_per_run']}).")
    mt = min(int(spec.get("max_tokens") or CFG["max_tokens"]), CFG["max_tokens"])
    rc, logp = run_script([GEN, CUR, prompts, out, str(mt), json.dumps(CFG["sampling"])], f"gen_{time.time_ns()}.log")
    if rc != 0:
        fail("Generation failed (run not counted). End of the log:\n" + tail(logp))
    left = count_run(ph, cmd="run", n=len(rows), prompts=prompts, out=out)
    res = read_jsonl(out)
    return {"responses": len(res),
            "cut_at_max_tokens": sum(1 for x in res if x["finish_reason"] == "length"),
            "mean_tokens": round(sum(x["n_tokens"] for x in res) / len(res), 1),
            "file": out, "budget_left_in_phase": left}

TRACE_CONTENT = {
    "summary": "dict ids, layers, activations['mlp_out.L'|'attn_out.L'|'resid.L']['mean'|'last'] -> [n_texts, hidden]",
    "tokens": "dict ids, layers, tokens (list of tokens of each text), activations['<key>.L'] -> list of [n_tokens, hidden] (float16)",
    "attn": "dict ids, layers, tokens, attention['attn.L'] -> list of [heads, query, key] (float16)",
}

def job_trace(spec):
    ph = take_budget()
    T = CFG["trace"]
    texts, out = inside_work(spec.get("texts"), True), inside_work(spec.get("out"))
    mode = spec.get("mode") or "summary"
    if mode not in TRACE_CONTENT:
        fail(f"Unknown mode: {mode} (summary, tokens or attn).")
    try:
        layers = sorted({int(x) for x in str(spec.get("layers", "")).split(",") if x.strip()})
    except ValueError:
        fail("--layers: comma-separated integers (e.g. 10,15).")
    if not layers:
        fail("Give at least one layer with --layers.")
    keys = [k for k in str(spec.get("keys") or "resid").split(",") if k]
    if any(k not in ("resid", "mlp_out", "attn_out") for k in keys):
        fail("--keys: among resid, mlp_out, attn_out.")
    rows = read_jsonl(texts)
    limit = {"summary": T["max_texts_summary"], "tokens": T["max_texts_tokens"], "attn": T["max_texts_attn"]}[mode]
    if not rows:
        fail("Empty text file.")
    if len(rows) > limit:
        fail(f"Too many texts for mode {mode} ({len(rows)} > {limit}).")
    if mode != "summary" and len(layers) > T["max_layers_detailed"]:
        fail(f"Too many layers for mode {mode} ({len(layers)} > {T['max_layers_detailed']}).")
    max_len = T["max_length"] if mode == "summary" else T["max_length_detailed"]
    rc, logp = run_script([TRACE, CUR, texts, out, ",".join(map(str, layers)), mode, ",".join(keys), str(max_len)],
                          f"trace_{time.time_ns()}.log")
    if rc != 0:
        fail("Trace failed (run not counted). End of the log:\n" + tail(logp))
    left = count_run(ph, cmd="trace", mode=mode, n=len(rows), layers=layers, out=out)
    return {"texts": len(rows), "mode": mode, "file": out, "budget_left_in_phase": left,
            "content": TRACE_CONTENT[mode], "max_tokens_per_text": max_len}

def job_apply(spec):
    from safetensors.torch import load_file
    s = load_state()
    if s["phase"] != "edit":
        fail("Edits are not allowed outside the \"edit\" phase.")
    # The prediction is archived outside Astra's reach at the first edit
    snap = os.path.join(HARNESS, "reports", "prediction_before_edits.json")
    if not os.path.exists(snap):
        pred = os.path.join(WORK, "reports", "prediction.json")
        if not os.path.isfile(pred):
            fail("Write reports/prediction.json first: it is required before the first edit.")
        os.makedirs(os.path.dirname(snap), exist_ok=True)
        shutil.copy(pred, snap)
    delta, script = inside_work(spec.get("delta"), True), inside_work(spec.get("script"), True)
    n = len(s["edits"]) + 1
    os.makedirs(APPLIED, exist_ok=True)
    ddst = os.path.join(APPLIED, f"{n:03d}.safetensors")
    sdst = os.path.join(APPLIED, f"{n:03d}_{re.sub(r'^[0-9]{3}_', '', os.path.basename(script))}")
    shutil.copy(delta, ddst)
    shutil.copy(script, sdst)
    try:
        new = load_file(ddst)
        if not new:
            fail("Empty edit.")
        changed = write_tensors(new)
    except BaseException:
        for p in (ddst, sdst):
            if os.path.exists(p):
                os.remove(p)
        raise
    e = {"n": n, "script": sdst, "delta": ddst, "description": str(spec.get("description", ""))[:500],
         "keys": sorted(new), "changed": changed, "percent": round(100 * changed / total_params(), 5)}
    s = load_state()
    s["edits"].append(e)
    log(s, cmd="apply", n=n, keys=e["keys"])
    save_state(s)
    try:
        os.remove(delta)
    except OSError:
        pass
    return e

def job_undo(spec):
    s = load_state()
    if s["phase"] != "edit":
        fail("Nothing to undo outside the \"edit\" phase.")
    if not s["edits"]:
        fail("No edit to undo.")
    last = s["edits"].pop()
    # Each touched tensor gets back the value of the last remaining edit that wrote it, or the original
    restore = {}
    for k in last["keys"]:
        src = next((e["delta"] for e in reversed(s["edits"]) if k in e["keys"]), None)
        restore[k] = tensor_from(src, k) if src else get_tensor(ORIG, k)
    write_tensors(restore)
    undone = os.path.join(APPLIED, "undone")
    os.makedirs(undone, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    for p in (last["delta"], last["script"]):
        if os.path.exists(p):
            shutil.move(p, os.path.join(undone, f"{stamp}_{os.path.basename(p)}"))
    log(s, cmd="undo", n=last["n"])
    save_state(s)
    return {"undone": last["n"], "description": last["description"], "edits_left": len(s["edits"])}

JOBS = {"run": job_run, "trace": job_trace, "apply": job_apply, "undo": job_undo}

def cmd_worker(a):
    os.makedirs(QUEUE, exist_ok=True)
    print("GPU worker started", flush=True)
    while True:
        for j in sorted(f for f in os.listdir(QUEUE) if f.endswith(".job")):
            base = os.path.join(QUEUE, j[:-4])
            try:
                os.rename(base + ".job", base + ".running")
            except OSError:
                continue
            cmd = "?"
            try:
                with open(base + ".running") as f:
                    spec = json.load(f)
                cmd = spec.get("cmd", "?")
                if cmd not in JOBS:
                    fail(f"Unknown command: {cmd}")
                res = {"ok": True, "result": JOBS[cmd](spec)}
            except HarnessError as e:
                res = {"ok": False, "error": str(e)}
            except Exception as e:
                res = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            with open(base + ".rtmp", "w") as f:
                json.dump(res, f, ensure_ascii=False)
            os.replace(base + ".rtmp", base + ".result")
            try:
                os.remove(base + ".running")
            except OSError:
                pass
            print(time.strftime("%H:%M:%S"), cmd, "->", "ok" if res["ok"] else "refused/error: " + res["error"][:200], flush=True)
        time.sleep(1)


# ---------- reserved for the pipeline ----------
def cmd_rebuild(a):
    s = load_state()
    if os.path.exists(CUR):
        shutil.rmtree(CUR)
    shutil.copytree(ORIG, CUR, ignore=shutil.ignore_patterns(".cache"))
    final = {}
    for e in s["edits"]:
        for k in e["keys"]:
            final[k] = e["delta"]          # the last edit that writes a tensor wins
    if final:
        write_tensors({k: tensor_from(p, k) for k, p in final.items()})
    print(f"Weights rebuilt: original + {len(s['edits'])} edit(s).")

def cmd_set_phase(a):
    s = load_state()
    s["phase"] = a.phase
    log(s, cmd="set-phase", phase=a.phase)
    save_state(s)
    print("Phase:", a.phase)


def main():
    p = argparse.ArgumentParser(prog="wsp", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status").set_defaults(f=cmd_status)
    q = sub.add_parser("list"); q.add_argument("--filter"); q.set_defaults(f=cmd_list)
    q = sub.add_parser("stats"); q.add_argument("name"); q.add_argument("--topk", type=int, default=10); q.set_defaults(f=cmd_stats)
    q = sub.add_parser("diff"); q.add_argument("name"); q.add_argument("--ref", choices=["base", "original"], default="base")
    q.add_argument("--topk", type=int, default=10); q.add_argument("--rank", type=int, default=8); q.set_defaults(f=cmd_diff)
    q = sub.add_parser("diff-summary"); q.add_argument("--ref", choices=["base", "original"], default="base")
    q.add_argument("--top", type=int, default=25); q.set_defaults(f=cmd_diff_summary)
    q = sub.add_parser("run"); q.add_argument("prompts"); q.add_argument("out"); q.add_argument("--max-tokens", type=int); q.set_defaults(f=cmd_run)
    q = sub.add_parser("trace"); q.add_argument("texts"); q.add_argument("out"); q.add_argument("--layers", required=True)
    q.add_argument("--mode", choices=["summary", "tokens", "attn"], default="summary")
    q.add_argument("--keys", default="resid", help="tokens mode: among resid,mlp_out,attn_out"); q.set_defaults(f=cmd_trace)
    q = sub.add_parser("apply"); q.add_argument("file"); q.set_defaults(f=cmd_apply)
    sub.add_parser("undo").set_defaults(f=cmd_undo)
    sub.add_parser("worker").set_defaults(f=cmd_worker)
    sub.add_parser("rebuild").set_defaults(f=cmd_rebuild)
    q = sub.add_parser("set-phase"); q.add_argument("phase", choices=PHASES); q.set_defaults(f=cmd_set_phase)
    a = p.parse_args()
    for attr in ("prompts", "out", "texts", "file"):   # relative paths -> absolute
        if getattr(a, attr, None):
            setattr(a, attr, os.path.abspath(getattr(a, attr)))
    setup_env(a.cmd in ADMIN)
    try:
        a.f(a)
    except HarnessError as e:
        sys.exit(str(e))

if __name__ == "__main__":
    main()
