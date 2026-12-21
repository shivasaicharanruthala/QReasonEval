"""Selective precision restoration: copy a fake-quantized checkpoint and put the BF16 weights back for chosen
modules in chosen layers (everything else stays quantized).

  python scripts/restore_layers.py --qckpt /workspace/ckpt/r1d-1.5b-awq-w3g128 \
      --bf16 deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --layers 14-26 --modules self_attn.o_proj,mlp.down_proj \
      --out /root/ckpt/awq3-restore-L14-26
"""
import argparse
import json
import re
import shutil
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file


def parse_layers(s):
    out = set()
    for part in s.split(","):
        lo, _, hi = part.partition("-")
        out |= set(range(int(lo), int(hi or lo) + 1))
    return out


def load_all(d):
    t = {}
    for f in sorted(Path(d).glob("*.safetensors")):
        with safe_open(f, "pt") as h:
            for k in h.keys():
                t[k] = h.get_tensor(k)
    return t


ap = argparse.ArgumentParser()
ap.add_argument("--qckpt", required=True)
ap.add_argument("--bf16", required=True)
ap.add_argument("--layers", required=True)
ap.add_argument("--modules", default="self_attn.o_proj,mlp.down_proj",
                help="comma list of module names, or 'all' for every tensor of the layer (needed with AWQ: its scales "
                     "are folded into the layer norms and the preceding linear of each pair, all inside one layer)")
ap.add_argument("--out", required=True)
a = ap.parse_args()

layers, mods = parse_layers(a.layers), a.modules.split(",")
bdir = a.bf16 if Path(a.bf16).is_dir() else snapshot_download(a.bf16, allow_patterns=["*.safetensors", "*.json"])
bf = load_all(bdir)
out = Path(a.out)
if out.exists():
    shutil.rmtree(out)
shutil.copytree(a.qckpt, out, ignore=shutil.ignore_patterns("*.safetensors", "*.safetensors.index.json"))
q = load_all(a.qckpt)
pat = re.compile(r"model\.layers\.(\d+)\.(.+)\.(weight|bias)$")
n_rep = n_par = n_tot = 0
for k, v in q.items():
    n_tot += v.numel()
    m = pat.match(k)
    if m and int(m.group(1)) in layers and (mods == ["all"] or (m.group(2) in mods and m.group(3) == "weight")):
        assert bf[k].shape == v.shape, k
        diff = (bf[k].float() - v.float()).abs().mean().item()
        q[k] = bf[k].to(v.dtype).contiguous()
        n_rep += 1
        n_par += v.numel()
        print(f"restored {k} (mean |bf16 - quant| = {diff:.2e})")
if mods != ["all"]:
    assert n_rep == len(layers) * len(mods), f"expected {len(layers) * len(mods)} tensors, restored {n_rep}"
else:
    left = [k for k in q if (mm := pat.match(k)) and int(mm.group(1)) in layers and not torch.equal(q[k], bf[k].to(q[k].dtype))]
    assert not left, left[:3]
save_file({k: v.contiguous() for k, v in q.items()}, str(out / "model.safetensors"), metadata={"format": "pt"})
info = {"qckpt": a.qckpt, "layers": sorted(layers), "modules": mods, "tensors": n_rep,
        "params_restored": n_par, "params_total": n_tot, "fraction": round(n_par / n_tot, 4)}
(out / "restore_info.json").write_text(json.dumps(info, indent=2))
print(json.dumps(info, indent=2))
