#!/usr/bin/env python3
"""A reference edit built with no agent: a constant added to the time-step bias of every linear-attention layer.

Fan et al. ("Language Models Can Rewrite Their Own Weights", arXiv 2611.21885, table 13, session 8) report that
Qwen3.5-27B, editing its own weights, raised the time-step bias (linear_attn.dt_bias) of its 48 linear-attention layers
by 0.5, and that the edited model solved 63.8% of their held-out problems against 57.2%, with fewer answers cut at the
token limit. This script applies the same change, at a chosen strength, to another model of the family, to check
whether an edit that helps that model exists before any agent session is spent on it.

  python tools/analysis/dt_bias_reference.py build OUT DELTA      (step eval-refs; env WSP_ORIG)
        writes OUT/edit.safetensors: every tensor model.language_model.layers.<L>.linear_attn.dt_bias of the original,
        plus DELTA (computed in float32, stored in the tensor's own format).
"""
import json, os, re, sys
from pathlib import Path

NAME = re.compile(r"^model\.language_model\.layers\.(\d+)\.linear_attn\.dt_bias$")


def build(out, delta):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    orig = Path(os.environ["WSP_ORIG"])
    idx = orig / "model.safetensors.index.json"
    if idx.exists():
        wm = json.loads(idx.read_text())["weight_map"]
    else:
        with safe_open(str(orig / "model.safetensors"), "pt") as h:
            wm = {k: "model.safetensors" for k in h.keys()}
    names = sorted((k for k in wm if NAME.match(k)), key=lambda k: int(NAME.match(k).group(1)))
    if not names:
        sys.exit("No linear_attn.dt_bias tensor in this model.")
    new, same = {}, 0
    for k in names:
        with safe_open(str(orig / wm[k]), "pt") as h:
            t = h.get_tensor(k)
        e = (t.float() + delta).to(t.dtype)
        if not torch.isfinite(e).all():
            sys.exit(f"{k}: non-finite value after the change")
        same += int((e == t).sum())
        new[k] = e
    n = sum(v.numel() for v in new.values())
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    save_file(new, str(out / "edit.safetensors"), metadata={"format": "pt"})
    layers = [int(NAME.match(k).group(1)) for k in names]
    print(f"dt_bias {delta:+g}: {len(names)} tensors (layers {layers[0]} to {layers[-1]}), {n} values, "
          f"{same} left unchanged by rounding")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "build":
        build(sys.argv[2], float(sys.argv[3]))
    else:
        sys.exit(__doc__)
