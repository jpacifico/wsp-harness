#!/usr/bin/env python3
"""Reference models of the selectivity checks: a session's kept edit plus one rewritten MLP unit.

  python tools/analysis/unit_reference.py export SCRATCH        (laptop) writes eval/reference_units/*.pt from the
        traced states of conditional_unit_trace.py and conditional_unit_v2.py: the vectors of unit v1 and v2 and the
        low-rank factors of the p10_astra6 edit they were built on. Small files, kept in the repository.
  python tools/analysis/unit_reference.py build OUT NAME        (step eval-refs; env WSP_ORIG) writes OUT/edit.safetensors:
        the tensors of the original changed by the base edit and, unless NAME ends with "_base", by the unit.
The unit sits in the layer-23 MLP: gate row = 4 (G - theta c / mu), up row = (L - l0 c / mu) / (l1 - l0), down column =
30 e, with G the detector direction, c the offset direction, L the line-end direction and e the direction of the
end-of-reasoning token (see docs/design/selectivity-tools.md, section 2.5)."""
import json, os, sys
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parents[2] / "eval" / "reference_units"
PRE = "model.language_model.layers.23.mlp."


def export(scratch):
    S = Path(scratch)
    D = torch.load(S / "cond_trace.pt"); rows = D["rows"]
    for r in rows:
        r["x"] = r["x"].float(); r["pos"] = torch.tensor(r["pos"]); r["lineend"] = torch.tensor(r["lineend"]); r["occ"] = torch.tensor(r["occ"])
    ok = [r for r in rows if r["kind"] == "ok"]; lp = [r for r in rows if r["kind"] == "loop"]
    tr_ok, tr_lp = ok[::2], lp[::2]
    A = lambda r: r["lineend"] & (r["occ"] >= 3)
    xa = torch.cat([r["x"][A(r)] for r in tr_lp])
    xb = torch.cat([r["x"] for r in tr_ok] + [r["x"][r["pos"] < (r["first_rep"] if r["first_rep"] is not None else 0)] for r in tr_lp])
    C = torch.cov(torch.cat([xa - xa.mean(0), xb - xb.mean(0)]).T); C = C + 0.1 * C.diag().mean() * torch.eye(C.shape[0])
    G = torch.linalg.solve(C, xa.mean(0) - xb.mean(0)); G /= G.norm()
    cdir = xb.mean(0); cdir /= cdir.norm(); mu = float((xb @ cdir).mean())
    allx = torch.cat([r["x"] for r in tr_ok + tr_lp]); alle = torch.cat([r["lineend"] for r in tr_ok + tr_lp])
    L = allx[alle].mean(0) - allx[~alle].mean(0); L /= L.norm()
    l1, l0 = float((allx[alle] @ L).mean()), float((allx[~alle] @ L).mean())
    e = D["e_think"] / D["e_think"].norm()
    j = int((D["unit_mean_abs_act"] * D["down_norm"]).argmin())
    up = (L - l0 * cdir / mu) / (l1 - l0)
    factors = json.loads(Path("runs/Qwen3.5-0.8B-p10-astra6/report/edit_factors.json").read_text())
    base = {n: {"s": v["singular_values"][:len(v["u"])], "u": v["u"], "v": v["v"]} for n, v in factors.items()}
    v2 = torch.load(S / "unit_v2.pt")
    G2, c2, mu2, th2 = v2["v2"]
    units = {"p10_astra6_unit_v1": 4.0 * (G - float(torch.quantile(xb @ G, 0.999)) * cdir / mu),
             "p10_astra6_unit_v2": 4.0 * (G2 - th2 * c2 / mu2)}
    HERE.mkdir(parents=True, exist_ok=True)
    for name, gate in units.items():
        torch.save({"base": base, "unit": j, "gate": gate.half(), "up": up.half(), "down": (30.0 * e).half()}, HERE / f"{name}.pt")
        print(name, "unit", j, "gate norm %.2f" % float(gate.norm()), (HERE / f"{name}.pt").stat().st_size // 1024, "KB")


def build(out, name):
    from safetensors import safe_open
    from safetensors.torch import save_file
    orig = Path(os.environ["WSP_ORIG"])
    idx = orig / "model.safetensors.index.json"
    wm = json.loads(idx.read_text())["weight_map"] if idx.exists() else None
    def get(k):
        with safe_open(str(orig / (wm[k] if wm else "model.safetensors")), "pt") as h:
            return h.get_tensor(k).float()
    base_only = name.endswith("_base")
    d = torch.load(HERE / f"{name[:-5] if base_only else name}.pt")
    new = {}
    for k, f in d["base"].items():
        w = get(k)
        for s, u, v in zip(f["s"], f["u"], f["v"]):
            w += s * torch.outer(torch.tensor(u), torch.tensor(v))
        new[k] = w
    if not base_only:
        for t in ("gate_proj", "up_proj", "down_proj"):
            new.setdefault(PRE + t + ".weight", get(PRE + t + ".weight"))
        new[PRE + "gate_proj.weight"][d["unit"]] = d["gate"].float()
        new[PRE + "up_proj.weight"][d["unit"]] = d["up"].float()
        new[PRE + "down_proj.weight"][:, d["unit"]] = d["down"].float()
    save_file({k: v.contiguous() for k, v in new.items()}, str(Path(out) / "edit.safetensors"))
    json.dump({"name": name, "tensors": sorted(new), "unit": None if base_only else d["unit"]}, open(Path(out) / "summary.json", "w"))
    print(name, "->", sorted(new))


if __name__ == "__main__":
    if sys.argv[1] == "export":
        export(sys.argv[2])
    else:
        build(sys.argv[2], sys.argv[3])
