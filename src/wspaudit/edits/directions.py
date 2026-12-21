"""Estimate an "overthinking" direction per layer from a model's own reasoning traces.

Contrast (v1, "marker"): residual-stream states at positions whose NEXT token is one of Meta's
overthinking markers (" Wait", " But", " Alternatively", ...) versus a sample of other positions
inside the thinking span. Per layer l, u_l = normalize(mean_marker - mean_other).

hidden_states[l + 1] from Hugging Face Qwen2 is the residual stream after decoder layer l
(the last entry is after the final norm; that layer is usually excluded from edits).
"""
from __future__ import annotations

import random

import torch


@torch.no_grad()
def collect_directions(model, tok, rows, marker_ids, max_tokens: int = 8192, per_trace: int = 64,
                       seed: int = 0, device: str = "cuda", shuffle_labels: bool = False):
    """rows: list of (prompt_text, generated_text). Returns dict with u [L, d] (float32, unit rows)
    and diagnostics."""
    rng = random.Random(seed)
    markers = set(marker_ids)
    n_layers = model.config.num_hidden_layers
    d = model.config.hidden_size
    sum_m = torch.zeros(n_layers, d, dtype=torch.float64, device=device)
    sum_o = torch.zeros_like(sum_m)
    sq_m = torch.zeros(n_layers, dtype=torch.float64, device=device)
    n_m = n_o = 0
    keep_m, keep_o = [], []   # a few states for the separability check
    for prompt, text in rows:
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        ids = tok(prompt + text, add_special_tokens=False)["input_ids"][:max_tokens]
        start = len(p_ids)
        if len(ids) - start < 50:
            continue
        pos_m = [t for t in range(start, len(ids) - 1) if ids[t + 1] in markers]
        pos_o = [t for t in range(start, len(ids) - 1) if ids[t + 1] not in markers]
        if not pos_m:
            continue
        if shuffle_labels:
            # Null control: equal counts per trace (so neither group over-weights long, marker-heavy
            # traces), then labels assigned at random among those positions.
            k = min(per_trace, len(pos_m), len(pos_o))
            pos_m, pos_o = rng.sample(pos_m, k), rng.sample(pos_o, k)
        else:
            pos_m = rng.sample(pos_m, min(per_trace, len(pos_m)))
            pos_o = rng.sample(pos_o, min(per_trace, len(pos_o)))
        if shuffle_labels:   # control: same positions, labels assigned at random
            pool = pos_m + pos_o
            rng.shuffle(pool)
            pos_m, pos_o = pool[:len(pos_m)], pool[len(pos_m):]
        x = torch.tensor([ids], device=device)
        hs = model(x, output_hidden_states=True).hidden_states       # L+1 x [1, T, d]
        H = torch.stack(hs[1:], 0)[:, 0]                              # [L, T, d]
        hm, ho = H[:, pos_m].double(), H[:, pos_o].double()
        sum_m += hm.sum(1)
        sum_o += ho.sum(1)
        n_m += len(pos_m)
        n_o += len(pos_o)
        keep_m.append(hm[:, :8].float().cpu())
        keep_o.append(ho[:, :8].float().cpu())
        del hs, H
    diff = sum_m / n_m - sum_o / n_o
    u = (diff / diff.norm(dim=1, keepdim=True)).float().cpu()
    # Separability per layer: projection gap over pooled std, on the kept states.
    km, ko = torch.cat(keep_m, 1), torch.cat(keep_o, 1)               # [L, n, d]
    pm, po = (km * u[:, None]).sum(-1), (ko * u[:, None]).sum(-1)
    pooled = torch.sqrt(0.5 * (pm.var(1) + po.var(1)))
    gap = ((pm.mean(1) - po.mean(1)) / pooled).tolist()
    return {"u": u, "n_marker": n_m, "n_other": n_o, "gap_over_std": [round(g, 3) for g in gap],
            "diff_norm": [round(v, 3) for v in diff.norm(dim=1).tolist()],
            "contrast": "shuffled-balanced" if shuffle_labels else "marker",
            "max_tokens": max_tokens, "per_trace": per_trace, "seed": seed}


def random_directions(n_layers: int, d: int, seed: int = 0):
    """Control: one random unit direction per layer."""
    g = torch.Generator().manual_seed(seed)
    u = torch.randn(n_layers, d, generator=g)
    return {"u": u / u.norm(dim=1, keepdim=True), "contrast": "random", "seed": seed}
