"""Build a model from the original weights and one of Astra's edit files (edits/NNN_name.py, a function edit(W)),
for evaluation as a reference model (e.g. one step of a combined edit, as a control).

Usage: python apply_edit_file.py build OUT_DIR EDIT_FILE.py      (env: WSP_ORIG, the original model folder)
Writes OUT_DIR/edit.safetensors with the changed tensors (original dtype) and OUT_DIR/summary.json.
W[name] returns a float32 copy of the original tensor; W[name] = tensor records the change, as in the harness.
"""
import importlib.util, json, os, sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ORIG = Path(os.environ["WSP_ORIG"])


def weight_map():
    idx = ORIG / "model.safetensors.index.json"
    if idx.exists():
        return json.loads(idx.read_text())["weight_map"]
    with safe_open(str(ORIG / "model.safetensors"), "pt") as h:
        return {k: "model.safetensors" for k in h.keys()}


WM = weight_map()


def get(name):
    with safe_open(str(ORIG / WM[name]), "pt") as h:
        return h.get_tensor(name)


class Weights:
    def __init__(self):
        self.changed = {}

    def __getitem__(self, k):
        return self.changed[k].clone() if k in self.changed else get(k).float()

    def __setitem__(self, k, v):
        if k not in WM:
            raise KeyError(f"Unknown tensor: {k}")
        self.changed[k] = v.detach().float().cpu()

    def keys(self):
        return list(WM)


def build(out, edit_file):
    spec = importlib.util.spec_from_file_location("edit_mod", edit_file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    W = Weights()
    mod.edit(W)
    if not W.changed:
        sys.exit("The edit changed no tensor.")
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    tensors, summary = {}, {"edit_file": str(edit_file), "description": str(getattr(mod, "DESCRIPTION", "")), "tensors": {}}
    for k, v in W.changed.items():
        old = get(k)
        if tuple(v.shape) != tuple(old.shape) or not torch.isfinite(v).all():
            sys.exit(f"Invalid result for {k}")
        tensors[k] = v.to(old.dtype).contiguous()
        summary["tensors"][k] = {"relative_change": float((v - old.float()).norm() / old.float().norm())}
    save_file(tensors, str(out / "edit.safetensors"))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "build":
        sys.exit(__doc__)
    build(sys.argv[2], sys.argv[3])
