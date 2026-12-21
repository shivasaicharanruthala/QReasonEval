#!/usr/bin/env python
"""What is the edit direction? (CPU is enough.)

1. Similarity: per-layer cosine between direction files (AWQ-3-derived, BF16-derived, shuffled-label controls,
   random), over the edited layers.
2. Logit lens: push each layer's unit direction u_l through the final RMSNorm weight and the unembedding, and list
   the tokens it raises most (the edit removes this component, so these are what the edit pushes down) and lowers
   most. Also report where the overthinking markers and </think> rank.

  python scripts/direction_analysis.py --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B \\
      --dirs awq3=/workspace/edits/dirs_awq3_marker.pt bf16=/workspace/edits/dirs_bf16_marker.pt ... \\
      --layers 14-26 --out results/analysis/direction_analysis
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from wspaudit.eval.penalties import META_MARKERS  # noqa: E402


def load_u(path):
    d = torch.load(path, map_location="cpu")
    u = d["u"] if isinstance(d, dict) else d
    return torch.nn.functional.normalize(u.float(), dim=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dirs", nargs="+", required=True, help="label=path.pt; the first is the one analysed with the logit lens")
    ap.add_argument("--layers", default="14-26")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lo, hi = map(int, a.layers.split("-"))
    layers = list(range(lo, hi + 1))
    U = {lab: load_u(p) for lab, p in (s.split("=", 1) for s in a.dirs)}
    labs = list(U)
    sim = {}
    for i, x in enumerate(labs):
        for y in labs[i + 1:]:
            cos = [(U[x][l] @ U[y][l]).item() for l in layers]
            sim[f"{x} vs {y}"] = {"mean": round(sum(cos) / len(cos), 3), "min": round(min(cos), 3), "max": round(max(cos), 3)}

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32).eval()
    W = model.lm_head.weight.detach()                     # [V, d]
    g = model.model.norm.weight.detach()                  # RMSNorm scale
    u = U[labs[0]]
    with torch.no_grad():
        per_layer = torch.stack([W @ (g * u[l]) for l in layers])   # [L, V]
        mean_logits = per_layer.mean(0)
    z = (mean_logits - mean_logits.mean()) / mean_logits.std()
    order = torch.argsort(z, descending=True)
    show = lambda ids: [(tok.decode([i]), round(z[i].item(), 2)) for i in ids.tolist()]
    raised, lowered = show(order[:a.top]), show(order.flip(0)[:a.top])
    V = len(z)
    rank = {int(i): r for r, i in enumerate(order.tolist())}
    probes = {}
    for m in list(META_MARKERS) + ["</think>", " So", " Therefore", " Final", "**"]:
        ids = tok.encode(m, add_special_tokens=False)
        if len(ids) == 1:
            probes[m] = {"z": round(z[ids[0]].item(), 2), "rank_from_top": rank[ids[0]], "percentile": round(100 * (1 - rank[ids[0]] / V), 2)}
    marker_z = [v["z"] for k, v in probes.items() if k in META_MARKERS]
    res = {"layers": a.layers, "similarity": sim, "logit_lens_of": labs[0], "raised_by_direction": raised,
           "lowered_by_direction": lowered, "probe_tokens": probes,
           "marker_mean_z": round(sum(marker_z) / max(1, len(marker_z)), 3), "n_markers_single_token": len(marker_z)}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({k: res[k] for k in ("similarity", "marker_mean_z")}, indent=1))
    print("raised:", raised[:15])
    print("lowered:", lowered[:15])
    print("probes:", {k: v for k, v in probes.items() if k in ("</think>", " Wait", " Alternatively", " But", " Hmm", " So", " Therefore")})


if __name__ == "__main__":
    main()
