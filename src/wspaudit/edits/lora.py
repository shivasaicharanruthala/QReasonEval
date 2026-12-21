"""A projection edit on residual-stream writers, packaged as a rank-1 LoRA per module.

For a writer W (o_proj or down_proj, shape [d_model, d_in]) in layer l and unit direction u_l:
    W' = (I - alpha * u u^T) W = W + B A,   B = -alpha * u  [d_model, 1],   A = u^T W  [1, d_in]
so the base (quantized) weights stay untouched and vLLM serves the edit as a LoRA adapter.
alpha = 1 removes the layer's write along u completely; alpha < 1 shrinks it.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

TARGETS = {"o_proj": "self_attn.o_proj", "down_proj": "mlp.down_proj"}


def parse_layers(spec: str, n_layers: int) -> list[int]:
    """'all', '9-18', or '3,5,9-12'."""
    if spec == "all":
        return list(range(n_layers))
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def _base_weights(base_path: str, names: list[str]) -> dict[str, torch.Tensor]:
    base = Path(base_path)
    if not base.exists():
        from huggingface_hub import snapshot_download
        base = Path(snapshot_download(base_path, allow_patterns=["*.safetensors", "*.json"]))
    out = {}
    for f in sorted(base.glob("*.safetensors")):
        with safe_open(str(f), "pt") as sf:
            for k in sf.keys():
                if k in names:
                    out[k] = sf.get_tensor(k)
    missing = set(names) - set(out)
    if missing:
        raise KeyError(f"missing weights in {base}: {sorted(missing)[:3]} ...")
    return out


def lora_factors(W: torch.Tensor, u: torch.Tensor, alpha: float):
    u = u.float() / u.float().norm()
    A = (u[None, :] @ W.float())             # [1, d_in]
    B = (-alpha * u)[:, None]                # [d_model, 1]
    return A, B


def make_adapter(base_path: str, directions: dict, layers: list[int], alpha: float, out_dir: str,
                 targets=("o_proj", "down_proj"), dtype=torch.bfloat16) -> Path:
    u_all = directions["u"]
    names = {(l, t): f"model.layers.{l}.{TARGETS[t]}.weight" for l in layers for t in targets}
    W = _base_weights(base_path, list(names.values()))
    tensors = {}
    for (l, t), wname in names.items():
        A, B = lora_factors(W[wname], u_all[l], alpha)
        pre = f"base_model.model.model.layers.{l}.{TARGETS[t]}"
        tensors[f"{pre}.lora_A.weight"] = A.to(dtype).contiguous()
        tensors[f"{pre}.lora_B.weight"] = B.to(dtype).contiguous()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out / "adapter_model.safetensors"))
    cfg = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "r": 1, "lora_alpha": 1, "lora_dropout": 0.0,
           "bias": "none", "target_modules": list(targets), "layers_to_transform": layers,
           "base_model_name_or_path": base_path, "fan_in_fan_out": False, "use_rslora": False,
           "use_dora": False, "modules_to_save": None}
    (out / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
    meta = {"edit": "projection", "contrast": directions.get("contrast"), "alpha": alpha, "layers": layers,
            "targets": list(targets), "base": base_path}
    (out / "edit_meta.json").write_text(json.dumps(meta, indent=2))
    return out


@torch.no_grad()
def apply_in_place(model, directions: dict, layers: list[int], alpha: float, targets=("o_proj", "down_proj")):
    """Merge the same edit into a loaded HF model (for checking the adapter against vLLM)."""
    for l in layers:
        layer = model.model.layers[l]
        for t in targets:
            lin = layer.self_attn.o_proj if t == "o_proj" else layer.mlp.down_proj
            A, B = lora_factors(lin.weight.data, directions["u"][l].to(lin.weight.device), alpha)
            lin.weight.data += (B.to(lin.weight.device) @ A).to(lin.weight.dtype)
