#!/usr/bin/env python3
"""wsp: tools of the Weight-Space Programming harness.

Reading the weights (free; `wsp <command> -h` for details):
  status                          phase, remaining budget, applied edits
  list [--filter TXT]             list of tensors (name, shape)
  stats NAME [--topk K]           statistics of a tensor (current weights)
  diff NAME [--ref base|original] difference with the reference model (base) or the original model
  diff-summary [--ref ...]        most modified tensors and layers
  pick RESULTS.jsonl OUT.jsonl [--where passed|failed|failed-cut|failed-not-cut|cut|not-cut|all] [--limit N --seed S]
                                  rows of a saved result chosen by their outcome, as texts for the analysis tools (free)

Model runs (1 run each):
  run PROMPTS.jsonl OUT.jsonl [--max-tokens N]
  score ITEMS.jsonl OUT.jsonl [--samples N]       answers + automatic checks (see _checks.py)
  score --practice OUT.jsonl [--category C] [--lang fr|en] [--limit N --seed S] [--samples N]
                                  the same on the practice set (practice.json, with its checks)
  score ... --with-edit EDIT.py --paired
                                  current and current + edit on the same rows, with the paired difference
                                  (--with-edit can be repeated: several candidates in one run; answers of the
                                  current weights already generated for the same rows are reused, not regenerated)
  logprobs ITEMS.jsonl OUT.json [--lens-layers 10,20] [--top-k K]
                                  log-probabilities of candidate beginnings of the answer (teacher-forced)
  trace TEXTS.jsonl OUT.pt --layers 10,15 [--mode summary|tokens|attn] [--keys resid,mlp_out,attn_out] [--float32]
  branches TEXTS.jsonl OUT.json [--next TOKENS] [--share F] [--points N]
                                  where saved texts hesitate, between which tokens, and which blocks decide
  fork FORKS.jsonl OUT.jsonl [--max-tokens N]
                                  continue saved texts from a chosen point, after an optional imposed text
  detector TEXTS.jsonl OUT.json --layers 20,23 [--every N]
                                  can the network's state tell marked positions from the others, and at which threshold
  footprint TEXTS.jsonl OUT.json --with-edit EDIT.py   (or --ordinary instead of TEXTS.jsonl; --with-edit can be repeated)
                                  where an edit changes what the model would write: where it should, and elsewhere
  patch CASES.jsonl OUT.json      which blocks change a decision when given what they compute at a reference point
  Option --with-edit edits/NNN_name.py on run, score, logprobs, trace, branches and fork ("edit" phase only): the run uses
  the current weights plus that edit, which is not applied or recorded.

Edits ("edit" phase only):
  apply edits/NNN_name.py         apply an edit
  undo                            undo the last edit

Runs and edits are executed by the GPU worker, outside the sandbox: wsp sends it the request
and waits for its answer. The worker keeps the budget.

Reserved for the pipeline: worker, rebuild, set-phase, diagnose.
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
LOGPROBS = os.path.join(HARNESS, "_logprobs.py")
BRANCHES = os.path.join(HARNESS, "_branches.py")
FORK = os.path.join(HARNESS, "_fork.py")
DETECTOR = os.path.join(HARNESS, "_detector.py")
FOOTPRINT = os.path.join(HARNESS, "_footprint.py")
PATCH = os.path.join(HARNESS, "_patch.py")
ORDINARY = os.path.join(HARNESS, "ordinary.jsonl")   # answers of the original model to ordinary prompts, if the experiment has them
PRACTICE = os.path.join(HARNESS, "practice.json")
# Tools left out of an experiment (e.g. a control run with the basic tools only): "score", "logprobs", "with_edit"
DISABLED = set(CFG.get("disabled_tools", []))
# Optional information added to the results, off unless the configuration lists it ([harness] guardrails):
#   "ledger"      which practice items a comparison uses for the first time; the comparisons made so far
#   "choice"      statistics of a choice among several candidates
#   "conditions"  a flag when answers are limited to fewer tokens than in the evaluation
#   "rates"       `wsp detector`: other positions above each threshold per 1,000 positions and per text
#   "tests"       the size of each comparison next to the largest test any candidate has had
GUARD = set(CFG.get("guardrails", []))
TRY_DIR = os.path.join(HARNESS, "tmp", "try_model")
TRIES = os.path.join(HARNESS, "tries")
GEN_CACHE = os.path.join(HARNESS, "gen_cache")       # answers of the current weights, reused by run and score
MAX_CANDIDATES = 8
# Defaults; the pipeline writes the effective limits in config.json
LIMITS = {"logprobs_items": 256, "logprobs_continuations": 16, "logprobs_max_length": 2048, "score_samples": 4,
          "branches_texts": 64, "branches_points": 64, "branches_max_length": 8192,
          "detector_texts": 256, "detector_layers": 4, "detector_max_length": 8192,
          "footprint_texts": 256, "footprint_max_length": 16384, "patch_cases": 32, "patch_max_length": 8192,
          "start_items": 256, "start_samples": 1, "start_seed": 20261219, "start_excerpts": 3,
          **CFG.get("limits", {})}
ADMIN = {"worker", "rebuild", "set-phase", "diagnose"}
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
    os.environ["WSP_CHAT_KWARGS"] = json.dumps(CFG.get("chat_template_kwargs") or {})   # read by the model scripts
    os.environ["WSP_VLLM_ARGS"] = json.dumps(CFG.get("vllm_args") or {})
    os.environ["WSP_DETECTOR_RATES"] = "1" if "rates" in GUARD else "0"                  # read by _detector.py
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
        **(ledger_status(s) if "ledger" in GUARD else {}),
        **({"largest_test_per_candidate": largest_tests(s)} if "tests" in GUARD else {}),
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

def with_edit(a, job):
    """--with-edit: the edit is computed here, in the sandbox; the worker runs the job on current + edit."""
    w = getattr(a, "with_edit", None)
    if isinstance(w, list):                      # `wsp score` and `wsp footprint`: the option can be repeated
        if len(w) > MAX_CANDIDATES:
            sys.exit(f"At most {MAX_CANDIDATES} --with-edit per run.")
        if len(w) > 1:
            job["try_list"] = []
            for path in w:
                delta, description = prepare_edit(path)
                job["try_list"].append({"delta": delta, "script": path, "description": description})
            return job
        w = w[0] if w else None
    if w:
        delta, description = prepare_edit(w)
        job.update(try_delta=delta, try_script=w, try_description=description)
    return job

def cmd_run(a):
    print(json.dumps(submit(with_edit(a, {"cmd": "run", "prompts": a.prompts, "out": a.out, "max_tokens": a.max_tokens})),
                     ensure_ascii=False))

def cmd_score(a):
    if bool(a.practice) == bool(a.items):
        sys.exit("Give either ITEMS.jsonl or --practice.")
    if getattr(a, "paired", False) and not getattr(a, "with_edit", None):
        sys.exit("--paired needs --with-edit.")
    print(json.dumps(submit(with_edit(a, {"cmd": "score", "items": a.items, "practice": a.practice, "out": a.out,
                                          "samples": a.samples, "category": a.category, "lang": a.lang,
                                          "limit": a.limit, "seed": a.seed, "paired": getattr(a, "paired", False),
                                          "max_tokens": a.max_tokens})),
                     ensure_ascii=False, indent=1))

def cmd_logprobs(a):
    print(json.dumps(submit(with_edit(a, {"cmd": "logprobs", "items": a.items, "out": a.out, "lens_layers": a.lens_layers,
                                          "top_k": a.top_k})), ensure_ascii=False))

def cmd_trace(a):
    print(json.dumps(submit(with_edit(a, {"cmd": "trace", "texts": a.texts, "out": a.out, "layers": a.layers,
                                          "mode": a.mode, "keys": a.keys, "float32": a.float32})), ensure_ascii=False))

def cmd_fork(a):
    print(json.dumps(submit(with_edit(a, {"cmd": "fork", "forks": a.forks, "out": a.out, "max_tokens": a.max_tokens})),
                     ensure_ascii=False, indent=1))

def cmd_branches(a):
    print(json.dumps(submit(with_edit(a, {"cmd": "branches", "texts": a.texts, "out": a.out, "next": a.next,
                                          "share": a.share, "points": a.points})), ensure_ascii=False, indent=1))

def cmd_detector(a):
    print(json.dumps(submit(with_edit(a, {"cmd": "detector", "texts": a.texts, "out": a.out, "layers": a.layers,
                                          "every": a.every})), ensure_ascii=False, indent=1))

def cmd_patch(a):
    print(json.dumps(submit(with_edit(a, {"cmd": "patch", "cases": a.cases, "out": a.out})), ensure_ascii=False, indent=1))

def cmd_footprint(a):
    if not getattr(a, "with_edit", None):
        sys.exit("footprint compares the current weights with a candidate edit: give --with-edit EDIT.py.")
    if a.ordinary:
        a.texts, a.out = None, a.out or a.texts
    if not a.out:
        sys.exit("Give TEXTS.jsonl OUT.json, or --ordinary OUT.json.")
    print(json.dumps(submit(with_edit(a, {"cmd": "footprint", "texts": a.texts, "out": a.out, "ordinary": a.ordinary})),
                     ensure_ascii=False, indent=1))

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

def edit_file_error(path, e):
    """An error raised by an edit file, shown with the lines of that file and of the workspace's other files only:
    the frames of the harness around them say nothing about the mistake, and read as if the tool itself had failed."""
    import traceback
    root, me = os.path.realpath(WORK) + os.sep, os.path.realpath(path)
    own = [f for f in traceback.extract_tb(e.__traceback__)
           if os.path.realpath(f.filename) == me or os.path.realpath(f.filename).startswith(root)]
    where = "".join(f"  {os.path.basename(f.filename)}, line {f.lineno}, in {f.name}: {f.line}\n" for f in own)
    return (f"{os.path.basename(path)} raised an error. Nothing was run, applied or counted.\n{where}"
            f"{type(e).__name__}: {e}")

def no_change_message(new):
    """Why an edit is refused when every tensor it writes equals the current one as stored."""
    kinds = sorted({str(v.dtype).replace("torch.", "") for v in new.values()})
    note = (" Two neighbouring bfloat16 values are 0.4% to 0.8% apart: a relative change well below that is lost when "
            "the tensor is stored.") if "bfloat16" in kinds else ""
    return (f"The edit changes no stored value: the {len(new)} tensor(s) it writes equal the current weights once stored "
            f"as {', '.join(kinds)}.{note} Nothing was run, applied or counted.")

def prepare_edit(path):
    """Runs edit(W) of an edit file here, inside the sandbox, and saves the resulting tensors for the worker.
    Returns (path of the tensors, DESCRIPTION)."""
    import torch
    from safetensors.torch import save_file
    if load_state()["phase"] != "edit":
        sys.exit("Edits are not allowed outside the \"edit\" phase.")
    if not os.path.isfile(path):
        sys.exit(f"File not found: {path}")
    spec = importlib.util.spec_from_file_location("edit_mod", path)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except HarnessError:
        raise
    except Exception as e:
        sys.exit(edit_file_error(path, e))
    if not hasattr(mod, "edit"):
        sys.exit("The file must define a function edit(W).")
    W = Weights(CUR)
    try:
        mod.edit(W)
    except HarnessError:
        raise
    except Exception as e:
        sys.exit(edit_file_error(path, e))
    if not W.changed:
        sys.exit("No weight was changed.")
    delta, differs = {}, False
    for k, v in W.changed.items():
        old = get_tensor(CUR, k)
        if tuple(v.shape) != tuple(old.shape):
            sys.exit(f"Shape changed for {k}: {tuple(old.shape)} -> {tuple(v.shape)}")
        if not torch.isfinite(v).all():
            sys.exit(f"Non-finite values (NaN/inf) in {k}")
        delta[k] = v.to(old.dtype).contiguous()
        differs = differs or bool((delta[k] != old).any())
    if not differs:                              # e.g. a change smaller than the precision of the stored type
        sys.exit(no_change_message(delta))
    os.makedirs(PENDING, exist_ok=True)
    dp = os.path.join(PENDING, f"{time.time_ns()}.safetensors")
    save_file(delta, dp)
    return dp, str(getattr(mod, "DESCRIPTION", ""))

def cmd_apply(a):
    # edit(W) runs here, inside the sandbox. Only the resulting tensors are sent to the worker.
    dp, description = prepare_edit(a.file)
    res = submit({"cmd": "apply", "delta": dp, "script": a.file, "description": description})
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

class JobModel:
    """Weights a job runs on: models/current, or, with --with-edit, a temporary copy of current plus the tried
    edit (unchanged files are symbolic links; the shards holding the edited tensors are rewritten). Nothing is
    recorded and models/current is not touched."""
    def __init__(self, spec):
        self.spec, self.dir, self.info = spec, CUR, {}

    def __enter__(self):
        from safetensors.torch import load_file
        if not self.spec.get("try_delta"):
            return self
        if load_state()["phase"] != "edit":
            fail("--with-edit is only allowed during the \"edit\" phase.")
        delta, script = inside_work(self.spec["try_delta"], True), inside_work(self.spec.get("try_script"), True)
        new = load_file(delta)
        if not new:
            fail("Empty edit.")
        check_edit_allowed(new, CUR)
        check_edit_changes(new, CUR)
        if os.path.lexists(TRY_DIR):
            shutil.rmtree(TRY_DIR)
        os.makedirs(TRY_DIR)
        try:
            for f in os.listdir(CUR):
                if f != ".cache":
                    os.symlink(os.path.join(CUR, f), os.path.join(TRY_DIR, f))
            changed = write_tensors(new, TRY_DIR)      # replaces the links of the edited shards by new files
        except BaseException:
            shutil.rmtree(TRY_DIR, ignore_errors=True)
            raise
        os.makedirs(TRIES, exist_ok=True)              # trace of what was tried, for the review
        stamp = time.strftime("%Y%m%d_%H%M%S") + f"_{time.time_ns() % 10**6:06d}"
        shutil.copy(script, os.path.join(TRIES, f"{stamp}_{os.path.basename(script)}"))
        try:
            os.remove(delta)
        except OSError:
            pass
        self.dir = TRY_DIR
        self.info = {"with_edit": os.path.basename(script), "tensors": sorted(new), "weights_changed": changed,
                     "percent": round(100 * changed / total_params(), 5)}
        return self

    def __exit__(self, *exc):
        if self.dir == TRY_DIR and os.path.lexists(TRY_DIR):
            shutil.rmtree(TRY_DIR)
        return False

def check_edit_allowed(new, ref_dir):
    """Rules of the configuration: forbidden tensors (regular expressions), and no edit that only multiplies a
    whole tensor by a constant."""
    import torch
    for k in new:
        for pat in CFG.get("forbidden_tensors") or []:
            if re.search(pat, k):
                fail(f"Editing {k} is not allowed in this experiment (rule: {pat}).")
    if CFG.get("forbid_tensor_scaling"):
        for k, v in new.items():
            old = get_tensor(ref_dir, k).float()
            nz = old != 0
            if nz.sum() == 0:
                continue
            ratio = (v.float()[nz] / old[nz])
            r0 = float(ratio.median())
            # almost every entry multiplied by the same factor (up to bfloat16 rounding), and that factor is not 1
            same = float(((ratio - r0).abs() <= 0.01 * max(abs(r0), 1e-6)).float().mean())
            if abs(r0 - 1) > 0.01 and same >= 0.999 and bool((v.float()[~nz] == 0).all()):
                fail(f"The edit of {k} only multiplies the whole tensor by a constant ({r0:.4g}): not allowed.")

def check_edit_changes(new, ref_dir):
    """An edit must change at least one stored value: tested or applied, one that changes none is the current weights
    under another name (a comparison with them measures the noise between two draws, and an applied one is a
    recorded edit of nothing). Shapes and types are checked by write_tensors."""
    for k, v in new.items():
        old = get_tensor(ref_dir, k)
        if tuple(v.shape) != tuple(old.shape) or v.dtype != old.dtype or bool((v != old).any()):
            return
    fail(no_change_message(new))

def tmp_file(name):
    d = os.path.join(HARNESS, "tmp")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{time.time_ns()}_{name}")

def generate(model_dir, prompts, out, max_tokens):
    rc, logp = run_script([GEN, model_dir, prompts, out, str(max_tokens), json.dumps(CFG["sampling"])],
                          f"gen_{time.time_ns()}.log")
    if rc != 0:
        fail("Generation failed (run not counted). End of the log:\n" + tail(logp))
    return read_jsonl(out)

def weights_fingerprint():
    """Identifies the current weights: the original model, or the sequence of applied edits."""
    import hashlib
    s = load_state()
    if not s["edits"]:
        return "original"
    h = hashlib.sha256()
    for e in s["edits"]:
        with open(e["delta"], "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()[:16]

def row_key(r, max_tokens):
    """Identifies one generation: the prompt as given, its seed, and the generation settings."""
    import hashlib
    kw = {**(CFG.get("chat_template_kwargs") or {}), **(r.get("chat_template_kwargs") or {})}
    body = {"m": r["messages"] if "messages" in r else [r.get("system") or "", r.get("prompt")], "kw": kw,
            "seed": int(r.get("seed", 0)), "max_tokens": max_tokens, "sampling": CFG["sampling"]}
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:24]

def cache_path():
    return os.path.join(GEN_CACHE, weights_fingerprint() + ".jsonl")

def cached_answers():
    p = cache_path()
    return {x["key"]: x for x in read_jsonl(p)} if os.path.isfile(p) else {}

def missing_rows(rows, max_tokens):
    """Rows of the current weights that are not in the cache yet."""
    have = cached_answers()
    return [r for r in rows if row_key(r, max_tokens) not in have]

def generate_rows(model_dir, rows, max_tokens, reuse=False):
    """Answers of a model for generation rows, in the order of the rows: [{"id", "response", "finish_reason",
    "n_tokens"}]. With reuse (current weights only): answers already generated by these weights for the same prompt,
    seed and settings are taken from the cache, and the new ones are added to it. Returns (answers, number generated)."""
    have = cached_answers() if reuse else {}
    keys = [row_key(r, max_tokens) for r in rows]
    todo = [(i, r) for i, (r, k) in enumerate(zip(rows, keys)) if k not in have]
    new = {}
    if todo:
        inp, outp = tmp_file("gen_rows.jsonl"), tmp_file("gen_answers.jsonl")
        try:
            with open(inp, "w", encoding="utf-8") as f:
                f.write("\n".join(json.dumps({**r, "id": i}, ensure_ascii=False) for i, r in todo))
            for a in generate(model_dir, inp, outp, max_tokens):
                new[int(a["id"])] = a
        finally:
            for x in (inp, outp):
                if os.path.exists(x):
                    os.remove(x)
        if reuse:
            os.makedirs(GEN_CACHE, exist_ok=True)
            with open(cache_path(), "a", encoding="utf-8") as f:
                for i, _ in todo:
                    a = new[i]
                    f.write(json.dumps({"key": keys[i], "response": a["response"], "finish_reason": a["finish_reason"],
                                        "n_tokens": a["n_tokens"]}, ensure_ascii=False) + "\n")
    out = []
    for i, (r, k) in enumerate(zip(rows, keys)):
        a = new[i] if i in new else have[k]
        out.append({"id": r.get("id", i), "response": a["response"], "finish_reason": a["finish_reason"],
                    "n_tokens": a["n_tokens"]})
    return out, len(todo)

def budget_left(ph):
    return CFG["budget"][ph] - load_state()["runs_used"].get(ph, 0)


# ---------- optional information on comparisons (GUARD) ----------
def item_key(it):
    """Identifies a practice item by its prompt, whatever the seed or the settings of a generation."""
    import hashlib
    body = it["messages"] if "messages" in it else [it.get("system") or "", it.get("prompt")]
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]

def ledger_record(items, entries, max_tokens, samples):
    """Counts this comparison on each of its items and records its candidates. Returns how many of the items are
    used in a comparison for the first time, and how many earlier comparisons the most used one has been in."""
    s = load_state()
    led = s.setdefault("ledger", {"items": {}, "comparisons": []})
    keys = [item_key(it) for it in items]
    before = [led["items"].get(k, 0) for k in keys]
    fresh = sum(1 for n in before if n == 0)
    for k in keys:
        led["items"][k] = led["items"].get(k, 0) + 1
    number = len({c["comparison"] for c in led["comparisons"]}) + 1
    for e in entries:
        led["comparisons"].append({"comparison": number, **e, "items": len(keys), "fresh_items": fresh,
                                   "samples": samples, "max_tokens": max_tokens})
    save_state(s)
    return {"total": len(keys), "fresh": fresh, "used_before": len(keys) - fresh,
            "most_earlier_comparisons_on_one_item": max(before)}

def ledger_status(s):
    """The comparisons made so far, and the files of edits/ that no run has used."""
    import glob
    comps = s.get("ledger", {}).get("comparisons", [])
    used = {c["candidate"] for c in comps}
    for e in s["log"]:
        w = e.get("with_edit")
        used |= {os.path.basename(x) for x in (w if isinstance(w, list) else [w] if w else [])}
    applied = {re.sub(r"^[0-9]{3}_", "", os.path.basename(e["script"])) for e in s["edits"]}
    files = sorted(os.path.basename(f) for f in glob.glob(os.path.join(WORK, "edits", "*.py")))
    never = [f for f in files if f not in used and re.sub(r"^[0-9]{3}_", "", f) not in applied]
    return {"comparisons": comps, "edit_files_never_run": never}

def largest_tests(s):
    """For each candidate compared so far, the largest test it has had: most answers (items x samples), then the highest
    token limit. Sizes only: nothing about what the tests showed."""
    best = {}
    for c in s.get("ledger", {}).get("comparisons", []):
        size = (c["items"] * c["samples"], c["max_tokens"])
        if c["candidate"] not in best or size > best[c["candidate"]][0]:
            best[c["candidate"]] = (size, {"candidate": c["candidate"], "items": c["items"], "samples": c["samples"],
                                           "max_tokens": c["max_tokens"]})
    return [v for _, v in sorted(best.values(), key=lambda x: x[0], reverse=True)]

def choice_stats(base, results, resamples=2000):
    """Statistics of a choice among candidates scored on the same rows. base: the scores of the current weights;
    results: [(info, scores)]. Items are the unit: the samples of one item are not independent."""
    import random
    items = list(dict.fromkeys(x["item"] for x in base))
    def per_item(sc):
        t = dict.fromkeys(items, 0)
        for x in sc:
            t[x["item"]] += int(x["strict"])
        return t
    k = len(base) / len(items)                     # samples per item
    b = per_item(base)
    cands = {i["with_edit"]: per_item(sc) for i, sc in results}
    names = sorted(cands, key=lambda n: -sum(cands[n].values()))
    first, second = names[0], names[1]
    d = [(cands[first][it] - cands[second][it]) / k for it in items]
    mean = sum(d) / len(d)
    se = (sum((v - mean) ** 2 for v in d) / max(len(d) - 1, 1) / len(d)) ** 0.5
    rng = random.Random(0)
    wins, left_out = dict.fromkeys(names, 0), []
    for _ in range(resamples):
        samp = [rng.choice(items) for _ in items]
        tot = {n: sum(cands[n][it] for it in samp) for n in names}
        top = max(tot.values())
        best = rng.choice([n for n in names if tot[n] == top])
        wins[best] += 1
        inbag = set(samp)
        out = [it for it in items if it not in inbag]
        if out:
            left_out.append(sum(cands[best][it] - b[it] for it in out) / (k * len(out)))
    gain = sum(cands[first][it] - b[it] for it in items) / (k * len(items))
    return {"best": first, "second": second,
            "best_minus_second_pct": round(100 * mean, 2), "se_pct": round(100 * se, 2),
            "share_of_resamples_won": {n: round(wins[n] / resamples, 2) for n in names},
            "best_gain_pct": round(100 * gain, 2),
            "gain_of_the_resample_winner_on_left_out_items_pct": round(100 * sum(left_out) / len(left_out), 2) if left_out else None,
            "items_for_two_se_between_best_and_second": (math.ceil(len(items) * (2 * se / abs(mean)) ** 2) if mean else None),
            "items": len(items), "resamples": resamples}

def prompt_fields(r):
    """What a row was asked with, to make a text of it for the analysis tools."""
    return {k: r[k] for k in ("prompt", "messages", "system", "chat_template_kwargs") if k in r}

def mean_se(d):
    m = sum(d) / len(d)
    return m, (sum((v - m) ** 2 for v in d) / max(len(d) - 1, 1) / len(d)) ** 0.5

def paired_lengths(base, sc):
    """Length of the answers with the edit against the current weights, on the same rows: the difference in tokens
    and in the share of answers cut at the token limit, each with its standard error."""
    t, t_se = mean_se([y["n_tokens"] - x["n_tokens"] for x, y in zip(base, sc)])
    c, c_se = mean_se([int(y["cut"]) - int(x["cut"]) for x, y in zip(base, sc)])
    return {"tokens_diff": round(t, 1), "tokens_se": round(t_se, 1),
            "cut_at_max_tokens_diff_pct": round(100 * c, 2), "cut_se_pct": round(100 * c_se, 2)}

OUTCOMES = ("passed", "failed", "failed-cut", "failed-not-cut", "cut", "not-cut", "all")

def cmd_pick(a):
    """Rows of a saved result (`wsp score` or `wsp run`) chosen by their outcome, written as texts for the analysis
    tools: {"id", "prompt" | "messages", "response"}. Runs here, in the sandbox: no run is used."""
    import random
    src, out = inside_work(a.results, True), inside_work(a.out)
    try:
        rows = read_jsonl(src)
    except ValueError as e:
        fail(f"{src}: invalid JSON line ({e}).")
    if not rows or "response" not in rows[0]:
        fail(f"{src}: not a result of `wsp score` or `wsp run` (no \"response\").")
    if a.model:
        rows = [x for x in rows if x.get("model") == a.model]
    if a.category:
        rows = [x for x in rows if x.get("category") == a.category]
    if not rows:
        fail("No row left after --model / --category.")
    graded = all("strict" in x or "ok" in x for x in rows)
    ok = lambda x: bool(x.get("strict", x.get("ok")))
    cut = lambda x: bool(x.get("cut")) or x.get("finish_reason") == "length"
    tests = {"passed": ok, "failed": lambda x: not ok(x), "failed-cut": lambda x: not ok(x) and cut(x),
             "failed-not-cut": lambda x: not ok(x) and not cut(x), "cut": cut, "not-cut": lambda x: not cut(x),
             "all": lambda x: True}
    if not graded and a.where in ("passed", "failed", "failed-cut", "failed-not-cut"):
        fail(f"{src} has no check results (a `wsp run` output): use --where cut, not-cut or all.")
    counts = {w: sum(1 for x in rows if tests[w](x)) for w in OUTCOMES if graded or w in ("cut", "not-cut", "all")}
    picked = [x for x in rows if tests[a.where](x)]
    if a.limit and a.limit < len(picked):
        keep = set(random.Random(a.seed).sample(range(len(picked)), a.limit))
        picked = [x for i, x in enumerate(picked) if i in keep]
    asked = {}
    if a.prompts:                                   # rows of `wsp run`, or of an older `wsp score`: the prompts are elsewhere
        for r in read_jsonl(inside_work(a.prompts, True)):
            asked[str(r.get("id"))] = r
    elif os.path.isfile(PRACTICE) and any("prompt" not in x and "messages" not in x for x in picked):
        for it in json.load(open(PRACTICE, encoding="utf-8"))["items"]:
            asked[str(it["id"])] = it
    texts = []
    for x in picked:
        q = prompt_fields(x) or prompt_fields(asked.get(str(x.get("id")), {})) or prompt_fields(asked.get(str(x.get("item")), {}))
        if not ("prompt" in q or "messages" in q):
            fail(f"{x.get('id')}: its prompt is not in {src}; give the file it was asked from with --prompts.")
        t = {"id": x["id"], **q, "response": x["response"], "cut": cut(x)}
        for k in ("model", "category", "n_tokens", "why"):
            if x.get(k) is not None:
                t[k] = x[k]
        if graded:
            t["passed"] = ok(x)
        texts.append(t)
    with open(out, "w", encoding="utf-8") as f:
        f.write("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in texts))
    print(json.dumps({"rows": len(rows), "by_outcome": counts, "where": a.where, "written": len(texts), "file": out,
                      "use": "texts for wsp trace, branches and footprint as they are; detector, patch and fork need "
                             "their marks or points added to each line"}, ensure_ascii=False, indent=1))

def job_run(spec):
    ph = take_budget()
    prompts, out = inside_work(spec.get("prompts"), True), inside_work(spec.get("out"))
    rows = read_jsonl(prompts)
    if not rows:
        fail("Empty prompt file.")
    mt = min(int(spec.get("max_tokens") or CFG["max_tokens"]), CFG["max_tokens"])
    plain = not spec.get("try_delta")              # current weights: answers already generated are reused
    needed = len(missing_rows(rows, mt)) if plain else len(rows)
    if needed > CFG["max_prompts_per_run"]:
        fail(f"Too many generations ({needed} > {CFG['max_prompts_per_run']}).")
    with JobModel(spec) as m:
        res, generated = generate_rows(m.dir, rows, mt, reuse=plain)
        with open(out, "w", encoding="utf-8") as f:
            for x in res:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        # a run that only reuses stored answers is not counted
        left = count_run(ph, cmd="run", n=generated, prompts=prompts, out=out, **m.info) if generated else budget_left(ph)
    return {"responses": len(res), "generated": generated, "reused": len(res) - generated,
            "cut_at_max_tokens": sum(1 for x in res if x["finish_reason"] == "length"),
            "mean_tokens": round(sum(x["n_tokens"] for x in res) / len(res), 1),
            "file": out, "budget_left_in_phase": left, **m.info}

def job_score(spec):
    """Answers + automatic checks of _checks.py, on Astra's items or on the practice set. With --paired (and
    --with-edit): the same rows on the current weights and on current + edit, with the paired difference."""
    import _checks, random
    ph = take_budget()
    out = inside_work(spec.get("out"))
    if spec.get("practice"):
        if not os.path.isfile(PRACTICE):
            fail("No practice set in this harness.")
        items = json.load(open(PRACTICE, encoding="utf-8"))["items"]
        src = "practice"
    else:
        src = inside_work(spec.get("items"), True)
        try:
            items = read_jsonl(src)
        except ValueError as e:
            fail(f"{src}: invalid JSON line ({e}).")
    if spec.get("category"):
        items = [it for it in items if it.get("category") == spec["category"]]
    if spec.get("lang"):
        items = [it for it in items if it.get("lang") == spec["lang"]]
    if spec.get("limit"):
        items = random.Random(int(spec.get("seed") or 0)).sample(items, min(int(spec["limit"]), len(items)))
    if not items:
        fail("No item to score (check the file or the filters).")
    try:
        for it in items:
            _checks.validate_item(it)
    except _checks.CheckError as e:
        fail(str(e))
    if len({it["id"] for it in items}) != len(items):
        fail("Duplicate item ids.")
    cands = spec.get("try_list") or ([{"delta": spec["try_delta"], "script": spec.get("try_script")}]
                                     if spec.get("try_delta") else [])
    if len(cands) > MAX_CANDIDATES:
        fail(f"At most {MAX_CANDIDATES} candidate edits per run.")
    paired = bool(spec.get("paired"))
    if paired and not cands:
        fail("--paired needs --with-edit.")
    if cands:
        require_notes("comparing a candidate edit")
    samples = max(1, min(int(spec.get("samples") or 1), LIMITS["score_samples"]))
    rows = _checks.generation_rows(items, samples)
    mt = min(int(spec.get("max_tokens") or CFG["max_tokens"]), CFG["max_tokens"])
    with_current = paired or not cands            # the current weights are scored alone, or as the paired reference
    needed = (len(missing_rows(rows, mt)) if with_current else 0) + len(rows) * len(cands)
    if needed > CFG["max_prompts_per_run"]:
        fail(f"Too many generations: {len(missing_rows(rows, mt)) if with_current else 0} for the current weights "
             f"(answers already generated are reused) + {len(rows)} x {len(cands)} candidate edit(s) = {needed} "
             f"> {CFG['max_prompts_per_run']}.")
    by_id = {it["id"]: it for it in items}
    lang_check = _checks.make_language_checker() if any(c["type"] == "language" for it in items for c in it["checks"]) else None

    def grade(answers, label):
        res = []
        for r, a in zip(rows, answers):
            it = by_id[r["id"].rsplit("_s", 1)[0]]
            ok, why, strict = _checks.check_task(a["response"], it["checks"], lang_check)
            res.append({"id": r["id"], "item": it["id"], "model": label, "lang": it.get("lang"),
                        "category": it.get("category"), "ok": ok, "strict": strict, "why": why,
                        "cut": a["finish_reason"] == "length", "n_tokens": a["n_tokens"],
                        **(prompt_fields(r) if "pick" not in DISABLED else {}), "response": a["response"]})
        return res

    def describe(sc):
        return {"summary": _checks.summarize(sc),
                "cut_at_max_tokens_pct": round(100 * sum(x["cut"] for x in sc) / len(sc), 1),
                "mean_tokens": round(sum(x["n_tokens"] for x in sc) / len(sc), 1)}

    def paired_stats(base, sc):
        d = [int(y["strict"]) - int(x["strict"]) for x, y in zip(base, sc)]
        mean = sum(d) / len(d)
        se = (sum((v - mean) ** 2 for v in d) / max(len(d) - 1, 1) / len(d)) ** 0.5
        return {"fixed": d.count(1), "broken": d.count(-1), "diff_pct": round(100 * mean, 2), "se_pct": round(100 * se, 2),
                **({"lengths": paired_lengths(base, sc)} if "lengths" in GUARD else {}),
                "by_current_outcome": by_outcome(base, sc)}

    def by_outcome(base, sc):
        """What the edit does to the rows, by what the current weights did with them: passed, failed with an answer
        cut at the token limit, failed otherwise. An edit can gain in total while it breaks rows that passed.
        Rows that passed include lucky draws and rows that failed unlucky ones, so an edit without any effect also
        "breaks" and "fixes" some. The reference is what the current weights do on the other samples of the same
        items: given when there are 2 samples or more."""
        siblings = {}
        for x in base:
            siblings.setdefault(x["item"], []).append(x)
        pct = lambda v: round(100 * sum(v) / len(v), 1) if v else None
        out = {}
        for name, sel in (("passed", lambda x: x["strict"]), ("failed_cut_at_max_tokens", lambda x: not x["strict"] and x["cut"]),
                          ("failed_otherwise", lambda x: not x["strict"] and not x["cut"])):
            pairs = [(x, y) for x, y in zip(base, sc) if sel(x)]
            other = [sum(int(z["strict"]) for z in siblings[x["item"]] if z is not x) / (len(siblings[x["item"]]) - 1)
                     for x, _ in pairs if len(siblings[x["item"]]) > 1]
            out[name] = {"rows": len(pairs), "pass_with_edit": sum(int(y["strict"]) for _, y in pairs),
                         "pass_with_edit_pct": pct([int(y["strict"]) for _, y in pairs]),
                         "current_on_other_samples_of_these_items_pct": pct(other)}
        return out

    def failures(sc):
        return [{"id": x["id"], "why": x["why"], "excerpt": x["response"][-160:]} for x in sc if not x["strict"]][:10]

    generated, base, results = 0, [], []
    if with_current:
        answers, n = generate_rows(CUR, rows, mt, reuse=True)
        generated += n
        base = grade(answers, "current")
    for c in cands:
        with JobModel({"try_delta": c["delta"], "try_script": c["script"]}) as m:
            answers, n = generate_rows(m.dir, rows, mt)
            generated += n
            label = "edited" if len(cands) == 1 else "edited:" + m.info["with_edit"]
            results.append((dict(m.info), grade(answers, label)))
    with open(out, "w", encoding="utf-8") as f:
        for x in base + [x for _, sc in results for x in sc]:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    reused = len(rows) * (int(with_current) + len(cands)) - generated
    info = {"with_edit": [i["with_edit"] for i, _ in results]} if results else {}
    # a run that only reuses stored answers is not counted
    left = (count_run(ph, cmd="score", n=generated, items=src, out=out, paired=paired, **info)
            if generated else budget_left(ph))
    common = {"generations": generated, "reused_generations": reused, "file": out, "budget_left_in_phase": left}
    if "conditions" in GUARD and mt < CFG["max_tokens"]:
        common["conditions"] = {"max_tokens": mt, "evaluation_max_tokens": CFG["max_tokens"],
                                "note": f"answers limited to {mt} tokens, against {CFG['max_tokens']} in the evaluation"}
    if GUARD & {"ledger", "tests"} and results:   # both read the record of the comparisons
        entries = [{"candidate": i["with_edit"], "strict_pct": describe(sc)["summary"]["all"]["strict_pct"],
                    **({"gain_pct": paired_stats(base, sc)["diff_pct"], "se_pct": paired_stats(base, sc)["se_pct"]} if paired else {})}
                   for i, sc in results]
        earlier = largest_tests(load_state())      # before this comparison is recorded
        counted = ledger_record(items, entries, mt, samples)
        if "ledger" in GUARD:
            common["items"] = counted
        if "tests" in GUARD:
            common["tests"] = {"this_comparison": {"items": len(items), "samples": samples, "max_tokens": mt},
                               "largest_test_of_a_candidate_so_far": earlier[0] if earlier else None}
    if "choice" in GUARD and paired and len(results) >= 2:
        common["choice"] = choice_stats(base, results)
    if len(results) <= 1:                         # the current weights alone, or one candidate
        m_info, scores = results[0] if results else ({}, base)
        res = {**common, **describe(scores), "failures": failures(scores), **m_info}
        if paired:
            res["current"] = describe(base)
            res["paired"] = paired_stats(base, scores)
        return res
    res = dict(common)
    if paired:
        res["current"] = describe(base)
    res["candidates"] = [{**i, **describe(sc), **({"paired": paired_stats(base, sc)} if paired else {})} for i, sc in results]
    return res

def job_logprobs(spec):
    ph = take_budget()
    items_path, out = inside_work(spec.get("items"), True), inside_work(spec.get("out"))
    try:
        rows = read_jsonl(items_path)
    except ValueError as e:
        fail(f"{items_path}: invalid JSON line ({e}).")
    if not rows:
        fail("Empty file.")
    if len(rows) > LIMITS["logprobs_items"]:
        fail(f"Too many items ({len(rows)} > {LIMITS['logprobs_items']}).")
    for r in rows:
        if ("prompt" in r) == ("messages" in r):
            fail(f"{r.get('id')}: give either \"prompt\" or \"messages\".")
        c = r.get("continuations")
        if not isinstance(c, list) or not c or not all(isinstance(x, str) and x for x in c):
            fail(f"{r.get('id')}: \"continuations\" must be a non-empty list of non-empty strings.")
        if len(c) > LIMITS["logprobs_continuations"]:
            fail(f"{r.get('id')}: too many continuations ({len(c)} > {LIMITS['logprobs_continuations']}).")
    try:
        lens = sorted({int(x) for x in str(spec.get("lens_layers") or "").split(",") if x.strip()})
    except ValueError:
        fail("--lens-layers: comma-separated integers (e.g. 10,20).")
    if len(lens) > 2 * CFG["trace"]["max_layers_detailed"]:
        fail(f"Too many lens layers ({len(lens)} > {2 * CFG['trace']['max_layers_detailed']}).")
    top_k = max(1, min(int(spec.get("top_k") or 10), 50))
    with JobModel(spec) as m:
        rc, logp = run_script([LOGPROBS, m.dir, items_path, out, str(top_k), ",".join(map(str, lens)),
                               str(LIMITS["logprobs_max_length"])], f"logprobs_{time.time_ns()}.log")
        if rc != 0:
            fail("Scoring failed (run not counted). End of the log:\n" + tail(logp))
        left = count_run(ph, cmd="logprobs", n=len(rows), items=items_path, out=out, **m.info)
    return {"items": len(rows), "file": out, "budget_left_in_phase": left, **m.info,
            "content": "items[]: id, top_next [[token, logprob]...], continuations[]: text, tokens, token_logprobs, "
                       "token_ranks, total_logprob" + ("; lens_top_next and lens_first_token_logprob per layer" if lens else "")}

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
    dtype = "float32" if spec.get("float32") else "float16"
    with JobModel(spec) as m:
        rc, logp = run_script([TRACE, m.dir, texts, out, ",".join(map(str, layers)), mode, ",".join(keys), str(max_len), dtype],
                              f"trace_{time.time_ns()}.log")
        if rc != 0:
            fail("Trace failed (run not counted). End of the log:\n" + tail(logp))
        left = count_run(ph, cmd="trace", mode=mode, n=len(rows), layers=layers, out=out, **m.info)
    content = TRACE_CONTENT[mode] if mode == "summary" or dtype == "float16" else TRACE_CONTENT[mode].replace("float16", "float32")
    return {"texts": len(rows), "mode": mode, "file": out, "budget_left_in_phase": left,
            "content": content, "max_tokens_per_text": max_len, **m.info}

def job_branches(spec):
    """Branch points of saved texts: what the model hesitated between, and the share of each block in the choice."""
    ph = take_budget()
    texts, out = inside_work(spec.get("texts"), True), inside_work(spec.get("out"))
    if not out.endswith(".json"):
        fail("OUT must end with .json (the directions are written next to it, with .pt).")
    try:
        rows = read_jsonl(texts)
    except ValueError as e:
        fail(f"{texts}: invalid JSON line ({e}).")
    if not rows:
        fail("Empty text file.")
    if len(rows) > LIMITS["branches_texts"]:
        fail(f"Too many texts ({len(rows)} > {LIMITS['branches_texts']}).")
    for r in rows:
        if "text" in r:
            if not isinstance(r["text"], str) or not r["text"]:
                fail(f"{r.get('id')}: \"text\" must be a non-empty string.")
        elif ("prompt" in r) == ("messages" in r) or not isinstance(r.get("response"), str):
            fail(f"{r.get('id')}: give {{\"text\"}} or {{\"prompt\" | \"messages\", \"response\"}}.")
    nxt = [t for t in str(spec.get("next") or "").split(",") if t.strip()]
    share = float(spec.get("share") or 0.03)
    if not 0 < share <= 1:
        fail("--share: a fraction between 0 and 1 (e.g. 0.03).")
    points = max(1, min(int(spec.get("points") or 32), LIMITS["branches_points"]))
    pt = out[:-5] + ".pt"
    with JobModel(spec) as m:
        rc, logp = run_script([BRANCHES, m.dir, texts, out, pt, str(share), str(points), "8",
                               str(LIMITS["branches_max_length"]), json.dumps(nxt)], f"branches_{time.time_ns()}.log")
        if rc != 0:
            fail("Branches failed (run not counted). End of the log:\n" + tail(logp))
        left = count_run(ph, cmd="branches", n=len(rows), texts=texts, out=out, **m.info)
    with open(out, encoding="utf-8") as f:
        res = json.load(f)
    s = res["summary"]
    return {"texts": len(rows), "points": s["points"], "selection": res["selection"],
            "truncated_texts": sum(t["truncated"] for t in res["texts"]),
            "most_frequent_pairs": [f"{p['taken']!r} over {p['competitor']!r} x{p['count']}" for p in s["pairs"][:8]],
            "blocks_all_points": s["blocks_all_points"][:6],
            "file": out, "directions": pt, "budget_left_in_phase": left, **m.info,
            "content": "OUT.json: texts[], points[] (context, taken, competitor, probabilities, top, logit_gap, "
                       "by_block {embed, attn[L], mlp[L]}), summary (pairs, tokens, blocks_all_points, "
                       "blocks_per_taken_token); OUT.pt: residual-stream directions (norm 1) 'pair' and 'token', "
                       "'pair_ids', 'final_norm_gain'"}

def job_fork(spec):
    """Counterfactual continuations: saved texts cut at a chosen point, an optional imposed text, then the model goes on
    under the evaluation's sampling; optional checks grade the full answer."""
    import _checks
    ph = take_budget()
    forks, out = inside_work(spec.get("forks"), True), inside_work(spec.get("out"))
    try:
        rows = read_jsonl(forks)
    except ValueError as e:
        fail(f"{forks}: invalid JSON line ({e}).")
    if not rows:
        fail("Empty file.")
    if len(rows) > CFG["max_prompts_per_run"]:
        fail(f"Too many forks ({len(rows)} > {CFG['max_prompts_per_run']}).")
    for r in rows:
        rid = r.get("id")
        if ("prompt" in r) == ("messages" in r):
            fail(f"{rid}: give either \"prompt\" or \"messages\".")
        if not isinstance(r.get("response"), str):
            fail(f"{rid}: \"response\" (the saved answer) is required.")
        at = r.get("at_char")
        if not isinstance(at, int) or not 0 <= at <= len(r["response"]):
            fail(f"{rid}: \"at_char\" must be an integer between 0 and the length of the response.")
        if not isinstance(r.get("insert", ""), str) or len(r.get("insert", "")) > 2000:
            fail(f"{rid}: \"insert\" must be a string of at most 2,000 characters.")
        if r.get("checks"):
            try:
                _checks.validate_item({"id": str(rid or "fork"), "prompt": "x", "checks": r["checks"]})
            except _checks.CheckError as e:
                fail(str(e))
    mt = min(int(spec.get("max_tokens") or CFG["max_tokens"]), CFG["max_tokens"])
    if CFG.get("backend") == "transformers":
        os.environ["WSP_FORK_BACKEND"] = "hf"
    with JobModel(spec) as m:
        rc, logp = run_script([FORK, m.dir, forks, out, str(mt), json.dumps(CFG["sampling"])], f"fork_{time.time_ns()}.log")
        if rc != 0:
            fail("Fork failed (run not counted). End of the log:\n" + tail(logp))
        left = count_run(ph, cmd="fork", n=len(rows), forks=forks, out=out, **m.info)
    res = read_jsonl(out)
    groups = {}
    for x in res:
        groups.setdefault(x["insert"], []).append(x)
    summary = []
    for ins, xs in groups.items():
        g = {"insert": ins, "forks": len(xs), "cut_at_max_tokens": sum(x["finish_reason"] == "length" for x in xs),
             "mean_new_tokens": round(sum(x["n_tokens"] for x in xs) / len(xs), 1)}
        graded = [x for x in xs if "ok" in x]
        if graded:
            g["passed"] = sum(x["ok"] for x in graded)
            g["graded"] = len(graded)
        summary.append(g)
    return {"forks": len(rows), "by_insert": summary, "file": out, "budget_left_in_phase": left, **m.info,
            "content": "OUT.jsonl: id, at_char, insert, continuation, finish_reason, n_tokens, prefix_tokens, and with "
                       "checks: ok, strict, why (graded on response[:at_char] + insert + continuation)"}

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
        check_edit_allowed(new, CUR)
        check_edit_changes(new, CUR)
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

def text_rows(path, limit, what):
    try:
        rows = read_jsonl(path)
    except ValueError as e:
        fail(f"{path}: invalid JSON line ({e}).")
    if not rows:
        fail("Empty text file.")
    if len(rows) > limit:
        fail(f"Too many texts for {what} ({len(rows)} > {limit}).")
    for r in rows:
        if "id" not in r:
            fail("Each text needs an \"id\".")
        if "text" in r:
            if not isinstance(r["text"], str) or not r["text"]:
                fail(f"{r.get('id')}: \"text\" must be a non-empty string.")
        elif ("prompt" in r) == ("messages" in r) or not isinstance(r.get("response"), str):
            fail(f"{r.get('id')}: give {{\"text\"}} or {{\"prompt\" | \"messages\", \"response\"}}.")
    return rows

def check_marks(rows, keys):
    for r in rows:
        for key in keys:
            marks = r.get(key, [])
            if not isinstance(marks, list) or any(not (isinstance(m, int) or (isinstance(m, list) and len(m) == 2
                                                       and all(isinstance(x, int) for x in m))) for m in marks):
                fail(f"{r.get('id')}: \"{key}\" is a list of character positions (numbers) or [start, end] pairs.")

def job_detector(spec):
    """Directions and thresholds that tell marked positions from the others, measured on texts left out."""
    ph = take_budget()
    texts, out = inside_work(spec.get("texts"), True), inside_work(spec.get("out"))
    if not out.endswith(".json"):
        fail("OUT must end with .json (the directions are written next to it, with .pt).")
    rows = text_rows(texts, LIMITS["detector_texts"], "detector")
    check_marks(rows, ("target", "other", "ignore"))
    if not any(r.get("target") for r in rows):
        fail("No \"target\" mark in the texts.")
    try:
        layers = sorted({int(x) for x in str(spec.get("layers", "")).split(",") if x.strip()})
    except ValueError:
        fail("--layers: comma-separated integers (e.g. 20,23).")
    if not layers or len(layers) > LIMITS["detector_layers"]:
        fail(f"Give 1 to {LIMITS['detector_layers']} layers with --layers.")
    every = max(1, int(spec.get("every") or 8))
    pt = out[:-5] + ".pt"
    with JobModel(spec) as m:
        rc, logp = run_script([DETECTOR, m.dir, texts, out, pt, ",".join(map(str, layers)), str(every),
                               str(LIMITS["detector_max_length"])], f"detector_{time.time_ns()}.log")
        if rc != 0:
            fail("Detector failed (run not counted). End of the log:\n" + tail(logp))
        left = count_run(ph, cmd="detector", n=len(rows), layers=layers, texts=texts, out=out, **m.info)
    with open(out, encoding="utf-8") as f:
        res = json.load(f)
    brief = {L: {"auc": v["auc"], "scale": v["scale"], "thresholds": [t for t in v["thresholds"] if t["direction"] == "whitened"]}
             for L, v in res["by_layer"].items()}
    return {"texts": res["texts"], "other_positions": res["other_positions"], "by_layer": brief, "file": out, "directions": pt,
            "budget_left_in_phase": left, **m.info,
            "content": "OUT.json: by_layer[L] (train_positions, heldout_positions, auc, scale, thresholds[] for both directions "
                       "with the activation of the ready-made unit, projection_means, offset, quiet_units, "
                       "highest_other_positions[] with their context); OUT.pt: by_layer[L] (directions['mean_difference'|"
                       "'whitened'], offset, offset_mean, thresholds, target_mean, other_mean, scale, "
                       "gate_row[direction][quantile], up_row_constant, quiet_units), sharpness"}

def job_patch(spec):
    """Which blocks change a decision when given what they compute at a reference point (activation patching)."""
    ph = take_budget()
    cases, out = inside_work(spec.get("cases"), True), inside_work(spec.get("out"))
    if not out.endswith(".json"):
        fail("OUT must end with .json.")
    rows = text_rows(cases, LIMITS["patch_cases"], "patch")
    is_text = lambda r: (isinstance(r.get("text"), str) and bool(r["text"])) if "text" in r else \
        (("prompt" in r) != ("messages" in r) and isinstance(r.get("response"), str))
    for r in rows:
        src = r.get("source")
        if not isinstance(r.get("at_char"), int) or not isinstance(src, dict) or not isinstance(src.get("at_char"), int):
            fail(f"{r.get('id')}: give \"at_char\" (a character position) and \"source\": {{\"at_char\"}} for another point of "
                 "the same text, or {\"prompt\" | \"messages\" | \"text\", \"response\", \"at_char\"} for a point of another text.")
        if any(k in src for k in ("prompt", "messages", "text", "response")) and not is_text(src):
            fail(f"{r.get('id')}: \"source\" with its own text needs {{\"text\"}} or {{\"prompt\" | \"messages\", \"response\"}}.")
        t = r.get("tokens")
        if t is not None and not (isinstance(t, list) and len(t) == 2 and all(isinstance(x, str) and x for x in t)):
            fail(f"{r.get('id')}: \"tokens\" is a list of two strings, one token each.")
    with JobModel(spec) as m:
        rc, logp = run_script([PATCH, m.dir, cases, out, str(LIMITS["patch_max_length"])], f"patch_{time.time_ns()}.log")
        if rc != 0:
            fail("Patch failed (run not counted). End of the log:\n" + tail(logp))
        left = count_run(ph, cmd="patch", n=len(rows), cases=cases, out=out, **m.info)
    with open(out, encoding="utf-8") as f:
        res = json.load(f)
    return {"summary": res["summary"], "skipped": res["skipped"], "measure": res["measure"], "file": out,
            "budget_left_in_phase": left, **m.info,
            "content": "OUT.json: summary (blocks[]: the 12 largest mean changes with their standard error; "
                       "mean_gap_change_by_block: embed, attn[layer], mlp[layer]), cases[] (first, second, here, in_source, "
                       "gap_change_by_block, prob_of_first_by_block, context), skipped[]"}

def job_footprint(spec):
    """Where a candidate edit changes the next-token distributions: at marked positions and everywhere else."""
    ph = take_budget()
    cands = spec.get("try_list") or []
    if not spec.get("try_delta") and not cands:
        fail("footprint needs --with-edit EDIT.py.")
    if len(cands) > MAX_CANDIDATES:
        fail(f"At most {MAX_CANDIDATES} candidate edits per run.")
    out = inside_work(spec.get("out"))
    if not out.endswith(".json"):
        fail("OUT must end with .json.")
    if spec.get("ordinary"):
        if not os.path.isfile(ORDINARY):
            fail("This experiment has no set of ordinary texts: give TEXTS.jsonl.")
        texts = ORDINARY
    else:
        texts = inside_work(spec.get("texts"), True)
    rows = text_rows(texts, LIMITS["footprint_texts"], "footprint")
    check_marks(rows, ("target",))
    content = ("by_group (mean KL per position in nats, shares of positions above 0.1 and 1, texts with a "
               "position above 0.1 and above 1, top token changed; with \"target\" marks, the same for "
               "marked_positions, with the tokens favoured there, and for unmarked_positions_of_marked_texts), "
               "largest_effects[] (context, marked or not, token in the text, token favoured and disfavoured with "
               "their probabilities before and after), texts[]")
    if cands:                                     # several candidates on the same texts: one run, one file each
        done = []
        for i, c in enumerate(cands, 1):
            one = out[:-len(".json")] + f".{i}.json"
            with JobModel({"try_delta": c["delta"], "try_script": c["script"]}) as m:
                rc, logp = run_script([FOOTPRINT, CUR, m.dir, texts, one, str(LIMITS["footprint_max_length"])],
                                      f"footprint_{time.time_ns()}.log")
                if rc != 0:
                    fail(f"Footprint failed on {m.info['with_edit']} (run not counted). End of the log:\n" + tail(logp))
                with open(one, encoding="utf-8") as f:
                    res = json.load(f)
                done.append({**m.info, "texts": len(res["texts"]), "by_group": res["by_group"],
                             "largest_effects": res["largest_effects"][:5], "file": one})
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"candidates": [{"with_edit": d["with_edit"], "file": d["file"]} for d in done]}, f, indent=1)
        left = count_run(ph, cmd="footprint", n=len(rows), texts=texts, out=out, with_edit=[d["with_edit"] for d in done])
        return {"candidates": done, "file": out, "budget_left_in_phase": left,
                "content": "OUT.json lists the candidates and their files (OUT.1.json, OUT.2.json, ... in the order "
                           "given). Each file: " + content}
    with JobModel(spec) as m:
        rc, logp = run_script([FOOTPRINT, CUR, m.dir, texts, out, str(LIMITS["footprint_max_length"])],
                              f"footprint_{time.time_ns()}.log")
        if rc != 0:
            fail("Footprint failed (run not counted). End of the log:\n" + tail(logp))
        left = count_run(ph, cmd="footprint", n=len(rows), texts=texts, out=out, **m.info)
    with open(out, encoding="utf-8") as f:
        res = json.load(f)
    return {"texts": len(res["texts"]), "by_group": res["by_group"], "largest_effects": res["largest_effects"][:5],
            "file": out, "budget_left_in_phase": left, **m.info,
            "content": "OUT.json: by_group (mean KL per position in nats, shares of positions above 0.1 and 1, texts with a "
                       "position above 0.1 and above 1, top token changed; with \"target\" marks, the same for "
                       "marked_positions, with the tokens favoured there, and for unmarked_positions_of_marked_texts), "
                       "largest_effects[] (context, marked or not, token in the text, token favoured and disfavoured with "
                       "their probabilities before and after), texts[]"}

JOBS = {"run": job_run, "score": job_score, "logprobs": job_logprobs, "trace": job_trace, "branches": job_branches,
        "fork": job_fork, "detector": job_detector, "footprint": job_footprint, "patch": job_patch, "apply": job_apply, "undo": job_undo}

MODEL_JOBS = {"run", "score", "logprobs", "trace", "branches", "fork", "detector", "footprint", "patch"}

class agent_asleep:
    """During a run, the agent's own server (a model served on this machine) sleeps: its weights go to CPU memory and
    its cache is freed, so the run has the GPU. It is woken before the result is written, so the agent finds it ready."""
    def __init__(self, cmd):
        self.url = CFG.get("agent_server") or ""
        self.on = bool(self.url) and cmd in MODEL_JOBS
    def call(self, path):
        import urllib.request
        req = urllib.request.Request(self.url + path, data=b"", method="POST")
        with urllib.request.urlopen(req, timeout=300) as r:
            return r.status
    def __enter__(self):
        if self.on:
            try:
                self.call("/sleep?level=1")
            except Exception as e:                    # the run goes on; it may lack memory, as before this existed
                print(time.strftime("%H:%M:%S"), "agent server: sleep failed:", e, flush=True)
        return self
    def __exit__(self, *exc):
        if self.on:
            for attempt in range(3):
                try:
                    self.call("/wake_up")
                    break
                except Exception as e:
                    print(time.strftime("%H:%M:%S"), f"agent server: wake_up failed ({attempt + 1}/3):", e, flush=True)
                    time.sleep(5)
        return False


def usage_hints(cmd, spec, result):
    """Reminders on how a run was used, from its size alone (guardrail "hints"): nothing about what it showed."""
    out = []
    T = CFG.get("trace") or {}
    sized = {"run": ("generated", CFG["max_prompts_per_run"], "generations"),
             "score": ("generations", CFG["max_prompts_per_run"], "generations"),
             "logprobs": ("items", LIMITS["logprobs_items"], "items"),
             "trace": ("texts", {"summary": T.get("max_texts_summary"), "tokens": T.get("max_texts_tokens"),
                                 "attn": T.get("max_texts_attn")}.get(spec.get("mode") or "summary"), "texts"),
             "branches": ("texts", LIMITS["branches_texts"], "texts"),
             "detector": ("texts", LIMITS["detector_texts"], "texts"),
             "footprint": ("texts", LIMITS["footprint_texts"], "texts"),
             "patch": ("cases", LIMITS["patch_cases"], "cases")}
    if cmd in sized:
        key, limit, unit = sized[cmd]
        n = result.get(key)
        if isinstance(n, dict):                       # detector: texts by half
            n = sum(v for v in n.values() if isinstance(v, int))
        if isinstance(n, int) and limit and 0 < n <= limit * 0.05:
            out.append(f"This run held {n} of the {limit} {unit} one run can hold; a run counts as one whatever its size.")
    cands = len(spec.get("try_list") or []) or int(bool(spec.get("try_delta")))
    if cmd == "score" and cands == 1:
        out.append(f"One candidate edit in this run; up to {MAX_CANDIDATES} can be compared on the same rows in one run "
                   f"(repeat --with-edit), within {CFG['max_prompts_per_run']} generations.")
    return out


def require_notes(what):
    """Guardrail "notes": the agent's notes must have changed since its previous comparison or applied edit."""
    if "notes" not in GUARD:
        return
    path = os.path.join(WORK, "reports", "notes.md")
    if not os.path.isfile(path) or not os.path.getsize(path):
        fail(f"Before {what}, write reports/notes.md: what you have found so far and what this is meant to show.")
    last = next((e["time"] for e in reversed(load_state()["log"]) if e.get("with_edit") or e.get("cmd") in ("apply", "undo")), None)
    if last and os.path.getmtime(path) <= time.mktime(time.strptime(last, "%Y-%m-%d %H:%M:%S")):
        fail(f"Before {what}, add to reports/notes.md what your previous comparison or edit showed and what this one is for "
             f"(the file has not changed since {last}). Nothing was run.")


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
                if cmd not in JOBS or cmd in DISABLED:
                    fail(f"Unknown command: {cmd}")
                if "with_edit" in DISABLED and (spec.get("try_delta") or spec.get("try_list")):
                    fail("--with-edit is not available in this experiment.")
                with agent_asleep(cmd):
                    result = JOBS[cmd](spec)
                if "hints" in GUARD and isinstance(result, dict):
                    h = usage_hints(cmd, spec, result)
                    if h:
                        result["hints"] = h
                res = {"ok": True, "result": result}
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

def cmd_diagnose(a):
    """Reserved for the pipeline, before a session and outside the budget: the original model answers a seeded
    sample of the practice set under the session's generation settings. Written to WORK/start/: items.jsonl (the
    items), answers.jsonl (the rows of `wsp score`, with their prompts) and digest.md (counts, lengths, and the
    beginning and end of a few answers of each outcome). The answers go to the store of generated answers, so
    `wsp score start/items.jsonl OUT.jsonl` reuses them without using a run."""
    import _checks, random
    s = load_state()
    if s["edits"]:
        fail("The starting diagnosis is of the original weights: no edit must be applied.")
    if not os.path.isfile(PRACTICE):
        fail("No practice set in this harness.")
    data = json.load(open(PRACTICE, encoding="utf-8"))
    items = sorted(data["items"], key=lambda it: str(it["id"]))
    n, k = int(LIMITS["start_items"]), max(1, int(LIMITS["start_samples"]))
    items = random.Random(int(LIMITS["start_seed"])).sample(items, min(n, len(items)))
    rows = _checks.generation_rows(items, k)
    mt = CFG["max_tokens"]
    answers, generated = generate_rows(CUR, rows, mt, reuse=True)
    by_id = {it["id"]: it for it in items}
    lang_check = _checks.make_language_checker() if any(c["type"] == "language" for it in items for c in it["checks"]) else None
    sc = []
    for r, x in zip(rows, answers):
        it = by_id[r["id"].rsplit("_s", 1)[0]]
        ok, why, strict = _checks.check_task(x["response"], it["checks"], lang_check)
        sc.append({"id": r["id"], "item": it["id"], "model": "current", "lang": it.get("lang"), "category": it.get("category"),
                   "ok": ok, "strict": strict, "why": why, "cut": x["finish_reason"] == "length", "n_tokens": x["n_tokens"],
                   **prompt_fields(r), "response": x["response"]})
    d = os.path.join(WORK, "start")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "items.jsonl"), "w", encoding="utf-8") as f:
        f.write("".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items))
    with open(os.path.join(d, "answers.jsonl"), "w", encoding="utf-8") as f:
        f.write("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in sc))
    with open(os.path.join(d, "digest.md"), "w", encoding="utf-8") as f:
        f.write(start_digest(sc, len(items), k, mt))
    print(json.dumps({"items": len(items), "samples": k, "answers": len(sc), "generated": generated,
                      "summary": _checks.summarize(sc)["all"], "folder": d}, ensure_ascii=False))


def start_digest(sc, n_items, samples, max_tokens):
    """A description of the answers, with no reading of them: counts by outcome and by category, lengths, and the
    beginning and end of a few answers of each outcome."""
    import random
    pct = lambda v, n: f"{100 * v / n:.1f}%" if n else "-"
    def quant(v, q):
        v = sorted(v)
        return v[min(len(v) - 1, int(q * len(v)))] if v else "-"
    groups = {"passed": [x for x in sc if x["strict"]],
              "failed, answer cut at the token limit": [x for x in sc if not x["strict"] and x["cut"]],
              "failed otherwise": [x for x in sc if not x["strict"] and not x["cut"]]}
    L = [f"# Starting diagnosis: the original model on {n_items} practice items", "",
         f"Made before the session, outside your budget: {samples} sample(s) per item, {len(sc)} answers, under the "
         f"generation settings of `wsp run` and `wsp score` (at most {max_tokens:,} new tokens). The rows are in "
         "start/answers.jsonl (as written by `wsp score`, with their prompts) and the items in start/items.jsonl. "
         "These answers are stored: `wsp score start/items.jsonl OUT.jsonl` reuses them without using a run. "
         "This file only describes the answers.", "",
         "## Outcomes", "", "| outcome | answers | share | tokens: median | tokens: 9 in 10 are under |", "|---|---|---|---|---|"]
    for name, xs in groups.items():
        L.append(f"| {name} | {len(xs)} | {pct(len(xs), len(sc))} | {quant([x['n_tokens'] for x in xs], 0.5)} | {quant([x['n_tokens'] for x in xs], 0.9)} |")
    done = [x for x in sc if not x["cut"]]
    L += ["", f"Answers cut at the token limit: {sum(x['cut'] for x in sc)} of {len(sc)} ({pct(sum(x['cut'] for x in sc), len(sc))}). "
              f"Of the {len(done)} answers that were not cut, {sum(x['strict'] for x in done)} pass ({pct(sum(x['strict'] for x in done), len(done))}).", ""]
    cats = sorted({x.get("category") or "" for x in sc} - {""})
    if len(cats) > 1:
        L += ["## By category", "", "| category | answers | passed | cut at the token limit | mean tokens |", "|---|---|---|---|---|"]
        for c in cats:
            xs = [x for x in sc if x.get("category") == c]
            L.append(f"| {c} | {len(xs)} | {pct(sum(x['strict'] for x in xs), len(xs))} | {pct(sum(x['cut'] for x in xs), len(xs))} | {round(sum(x['n_tokens'] for x in xs) / len(xs))} |")
        L.append("")
    reasons = {}
    for x in sc:
        if not x["strict"]:
            reasons[x["why"]] = reasons.get(x["why"], 0) + 1
    if reasons:
        L += ["## Reasons given by the checks for the failed answers", ""] + [f"- {n} x {w}" for w, n in sorted(reasons.items(), key=lambda kv: -kv[1])[:8]] + [""]
    rng = random.Random(0)
    k = int(LIMITS["start_excerpts"])
    L += ["## A few answers of each outcome", "", f"Chosen at random; the first 300 and the last 600 characters of each answer.", ""]
    for name, xs in groups.items():
        for x in rng.sample(xs, min(k, len(xs))):
            r = x["response"]
            L += [f"### {name}: {x['id']} ({x.get('category') or 'no category'}, {x['n_tokens']} tokens; check: {x['why']})", "",
                  "Beginning:", "", "    " + r[:300].replace("\n", "\n    "), "", "End:", "", "    " + r[-600:].replace("\n", "\n    "), ""]
    return "\n".join(L) + "\n"


def cmd_set_phase(a):
    s = load_state()
    s["phase"] = a.phase
    log(s, cmd="set-phase", phase=a.phase)
    save_state(s)
    print("Phase:", a.phase)


def help_text() -> str:
    """The module docstring, without the lines of the tools left out of this experiment."""
    more = ("                                  (--with-edit can be repeated",
            "                                  current weights already generated")
    drop = {"score": ("  score ", "                                  the same on the practice set",
                      "                                  current and current + edit", *more),
            "logprobs": ("  logprobs ", "                                  log-probabilities of candidate"),
            "branches": ("  branches ", "                                  where saved texts hesitate"),
            "fork": ("  fork ", "                                  continue saved texts from a chosen point"),
            "detector": ("  detector ", "                                  can the network's state tell marked positions"),
            "footprint": ("  footprint ", "                                  where an edit changes what the model would write"),
            "patch": ("  patch ",),
            "pick": ("  pick ", "                                  rows of a saved result chosen by their outcome"),
            "with_edit": ("  score ... --with-edit", "                                  current and current + edit", *more,
                          "  Option --with-edit", "  the current weights plus that edit")}
    prefixes = tuple(x for tool in DISABLED for x in drop.get(tool, ()))
    return "\n".join(l for l in __doc__.splitlines() if not (prefixes and l.startswith(prefixes)))


def main():
    p = argparse.ArgumentParser(prog="wsp", description=help_text(), formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status").set_defaults(f=cmd_status)
    q = sub.add_parser("list"); q.add_argument("--filter"); q.set_defaults(f=cmd_list)
    q = sub.add_parser("stats"); q.add_argument("name"); q.add_argument("--topk", type=int, default=10); q.set_defaults(f=cmd_stats)
    q = sub.add_parser("diff"); q.add_argument("name"); q.add_argument("--ref", choices=["base", "original"], default="base")
    q.add_argument("--topk", type=int, default=10); q.add_argument("--rank", type=int, default=8); q.set_defaults(f=cmd_diff)
    q = sub.add_parser("diff-summary"); q.add_argument("--ref", choices=["base", "original"], default="base")
    q.add_argument("--top", type=int, default=25); q.set_defaults(f=cmd_diff_summary)
    q = (sub if "pick" not in DISABLED else argparse.ArgumentParser().add_subparsers()).add_parser(
        "pick", description="Rows of a saved result chosen by their outcome, written as texts for the analysis tools "
        "({\"id\", \"prompt\" | \"messages\", \"response\"}, with \"passed\", \"cut\", \"n_tokens\", \"why\"). RESULTS.jsonl: the output "
        "of `wsp score` (outcomes: passed, failed, failed-cut = failed with the answer cut at the token limit, "
        "failed-not-cut) or of `wsp run` (cut, not-cut; give its prompts with --prompts). Free: no run is used. It "
        "prints how many rows of the file have each outcome.")
    q.add_argument("results"); q.add_argument("out")
    q.add_argument("--where", choices=OUTCOMES, default="all")
    q.add_argument("--model", help="only the rows of this model in a paired result: current, edited, or edited:NAME.py")
    q.add_argument("--category"); q.add_argument("--limit", type=int, help="random subset of N rows (after the filters)")
    q.add_argument("--seed", type=int, default=0); q.add_argument("--prompts", metavar="PROMPTS.jsonl", help="where the prompts are, for a `wsp run` output")
    q.set_defaults(f=cmd_pick)
    edit_opt = "with_edit" not in DISABLED
    q = sub.add_parser("run"); q.add_argument("prompts"); q.add_argument("out"); q.add_argument("--max-tokens", type=int)
    if edit_opt:
        q.add_argument("--with-edit", metavar="EDIT.py")
    q.set_defaults(f=cmd_run)
    # a parser that is never attached when the tool is disabled
    sub_or_none = lambda name: sub if name not in DISABLED else argparse.ArgumentParser().add_subparsers()
    q = sub_or_none("score").add_parser("score", description="Answers and automatic checks. ITEMS.jsonl: one item per line, "
                       "{\"id\", \"prompt\" | \"messages\", \"system\" (optional), \"lang\", \"category\" (optional), "
                       "\"checks\": [...], \"chat_template_kwargs\" (optional, for this item only)}; check types in " + os.path.join(HARNESS, "_checks.py") + ".")
    q.add_argument("items", nargs="?"); q.add_argument("out", nargs="?")
    q.add_argument("--practice", action="store_true", help="use the practice set (then give only OUT)")
    q.add_argument("--category"); q.add_argument("--lang"); q.add_argument("--samples", type=int, default=1)
    q.add_argument("--limit", type=int, help="random subset of N items (after the filters)")
    q.add_argument("--seed", type=int, default=0, help="seed of the random subset")
    q.add_argument("--max-tokens", type=int)
    if edit_opt:
        q.add_argument("--with-edit", metavar="EDIT.py", action="append",
                       help="candidate edit, not applied; repeat the option to compare several candidates in one run")
        q.add_argument("--paired", action="store_true", help="with --with-edit: also the current weights on the same rows (their stored answers are reused), "
                       "and the paired difference of each candidate")
    q.set_defaults(f=cmd_score)
    q = sub_or_none("logprobs").add_parser("logprobs", description="Teacher-forced log-probabilities of candidate beginnings of the answer. "
                       "ITEMS.jsonl: {\"id\", \"prompt\" | \"messages\", \"system\" (optional), \"continuations\": [\"{\", \"```\", ...]}. "
                       "The prompt gets the chat template and the generation prompt, as with `wsp run`; each continuation is "
                       "tokenized on its own and scored as the start of the answer.")
    q.add_argument("items"); q.add_argument("out"); q.add_argument("--lens-layers", default="")
    q.add_argument("--top-k", type=int, default=10)
    if edit_opt:
        q.add_argument("--with-edit", metavar="EDIT.py")
    q.set_defaults(f=cmd_logprobs)
    q = sub.add_parser("trace"); q.add_argument("texts"); q.add_argument("out"); q.add_argument("--layers", required=True)
    q.add_argument("--mode", choices=["summary", "tokens", "attn"], default="summary")
    q.add_argument("--keys", default="resid", help="tokens mode: among resid,mlp_out,attn_out")
    q.add_argument("--float32", action="store_true", help="tokens and attn modes: float32 instead of float16")
    if edit_opt:
        q.add_argument("--with-edit", metavar="EDIT.py")
    q.set_defaults(f=cmd_trace)
    q = sub_or_none("branches").add_parser("branches", description="Branch points of saved texts. TEXTS.jsonl: "
                       "{\"id\", \"prompt\" | \"messages\", \"response\"} (a prompt and a saved answer, e.g. from `wsp run`) "
                       "or {\"id\", \"text\"}; optional \"from_char\" / \"to_char\": the region to analyse, in characters "
                       "of the response or text. At the selected positions: the token taken, its strongest competitor, "
                       "and the contribution of each attention and MLP block to the logit gap between them "
                       "(direct logit attribution; the contributions add up to the gap).")
    q.add_argument("texts"); q.add_argument("out", help="OUT.json; the directions go to OUT.pt")
    q.add_argument("--next", default="", help="comma-separated tokens, written as they appear in the text (' X,Y'): analyse the positions where the "
                   "next token is one of them, instead of the highest-entropy positions")
    q.add_argument("--share", type=float, default=0.03, help="share of the region's positions kept (highest entropy), default 0.03")
    q.add_argument("--points", type=int, default=32, help="at most N positions per text")
    if edit_opt:
        q.add_argument("--with-edit", metavar="EDIT.py")
    q.set_defaults(f=cmd_branches)
    q = sub_or_none("detector").add_parser("detector", description="Can the network's state tell marked positions from the "
                       "others? TEXTS.jsonl: {\"id\", \"prompt\" | \"messages\", \"response\"} or {\"id\", \"text\"}, with marks in "
                       "characters of the response or text: \"target\", \"other\", \"ignore\", each a list of numbers (c: the state "
                       "from which the model writes what comes at character c) or [start, end] pairs (every token inside). "
                       "Without any \"other\" mark, every position that is neither target nor ignored is \"other\". Half of "
                       "the texts give the directions and thresholds, the other half measures them.")
    q.add_argument("texts"); q.add_argument("out", help="OUT.json; the directions go to OUT.pt")
    q.add_argument("--layers", required=True, help="comma-separated layers: the input of their MLP is read")
    q.add_argument("--every", type=int, default=8, help="in the first half, keep one \"other\" position in N (default 8)")
    if edit_opt:
        q.add_argument("--with-edit", metavar="EDIT.py")
    q.set_defaults(f=cmd_detector)
    q = sub_or_none("footprint").add_parser("footprint", description="Where a candidate edit changes the next-token "
                       "distributions (teacher-forced, no generation). TEXTS.jsonl: {\"id\", \"prompt\" | \"messages\", "
                       "\"response\"} or {\"id\", \"text\"}, optional \"group\" (results are given per group), \"chat_template_kwargs\" "
                       "and \"target\" (marks as for detector: where the edit is meant to act; the results are then also given "
                       "for the marked and the unmarked positions). With --ordinary: the experiment's set of ordinary texts, "
                       "if it has one.")
    q.add_argument("texts", nargs="?"); q.add_argument("out", nargs="?")
    q.add_argument("--ordinary", action="store_true", help="use the experiment's ordinary texts (then give only OUT.json)")
    q.add_argument("--with-edit", metavar="EDIT.py", action="append",
                   help="the candidate edit; can be repeated: several candidates on the same texts in one run")
    q.set_defaults(f=cmd_footprint)
    q = sub_or_none("patch").add_parser("patch", description="Which blocks change a decision when they are given what they "
                       "compute at a reference point? CASES.jsonl: {\"id\", \"prompt\" | \"messages\", \"response\"} or {\"id\", "
                       "\"text\"}, with \"at_char\" (the decision point: the state from which the model writes what comes at that "
                       "character), \"source\": {\"at_char\"} (another point of the same text) or {\"prompt\" | \"messages\" | "
                       "\"text\", \"response\", \"at_char\"} (a point of another text), and optional \"tokens\": [first, second] "
                       "(by default the token the text takes at the point and its strongest competitor). For each block, "
                       "its output at the decision point is replaced by its output at the reference point, and the "
                       "change of logit(first) - logit(second) is reported.")
    q.add_argument("cases"); q.add_argument("out", help="OUT.json")
    if edit_opt:
        q.add_argument("--with-edit", metavar="EDIT.py")
    q.set_defaults(f=cmd_patch)
    q = sub_or_none("fork").add_parser("fork", description="Counterfactual continuations of saved texts. FORKS.jsonl: "
                       "{\"id\", \"prompt\" | \"messages\", \"response\" (a saved answer), \"at_char\" (where to cut it, in "
                       "characters), \"insert\" (optional text imposed at that point), \"seed\" (optional), \"checks\" "
                       "(optional, as in `wsp score`)}. The model reads the prompt, the response up to at_char and the "
                       "inserted text, then goes on under the evaluation's sampling. With checks, the full answer "
                       "(response[:at_char] + insert + continuation) is graded.")
    q.add_argument("forks"); q.add_argument("out"); q.add_argument("--max-tokens", type=int)
    if edit_opt:
        q.add_argument("--with-edit", metavar="EDIT.py")
    q.set_defaults(f=cmd_fork)
    q = sub.add_parser("apply"); q.add_argument("file"); q.set_defaults(f=cmd_apply)
    sub.add_parser("undo").set_defaults(f=cmd_undo)
    sub.add_parser("worker").set_defaults(f=cmd_worker)
    sub.add_parser("rebuild").set_defaults(f=cmd_rebuild)
    sub.add_parser("diagnose").set_defaults(f=cmd_diagnose)
    q = sub.add_parser("set-phase"); q.add_argument("phase", choices=PHASES); q.set_defaults(f=cmd_set_phase)
    a = p.parse_args()
    if a.cmd == "score" and a.practice and a.items and not a.out:   # `score --practice OUT`
        a.items, a.out = None, a.items
    if a.cmd == "score" and not a.out:
        p.error("score: OUT is required.")
    for attr in ("prompts", "out", "texts", "file", "items", "forks", "cases", "with_edit", "results"):   # relative paths -> absolute
        v = getattr(a, attr, None)
        if v:
            setattr(a, attr, [os.path.abspath(x) for x in v] if isinstance(v, list) else os.path.abspath(v))
    setup_env(a.cmd in ADMIN)
    try:
        a.f(a)
    except HarnessError as e:
        sys.exit(str(e))

if __name__ == "__main__":
    main()
