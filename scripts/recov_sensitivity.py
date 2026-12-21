"""Recoverability sensitivity (from the existing prefix-switching cells, no new generation).

Two controls for the R(t) curve:
  1. Equal continuation budget: a continuation counts as correct only if it was correct and used at most B new
     tokens (B = 16384 by default). With the same seed and sampler, a run capped at B would have produced the same
     text up to B, so this is what a B-capped run would score; it removes the extra room early switches had.
  2. Same problems at every t: only problems whose AWQ-3 trace was still thinking at the largest t (these were
     thinking at every smaller t too).
R(t) = (Q->F - Q->Q) / (F0 - Q->Q), F0 = BF16 from scratch on the same problems; 95% bootstrap CI over problems.

  python scripts/recov_sensitivity.py --results results --out results/analysis/recov_sensitivity.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results")
ap.add_argument("--budget", type=int, default=16384)
ap.add_argument("--out", default="results/analysis/recov_sensitivity.json")
a = ap.parse_args()
R = Path(a.results)
F = {(c["source"], c["t"], c["problem_id"]): c for c in map(json.loads, open(R / "prefix_switch/bf16.jsonl"))}
Q = {(c["source"], c["t"], c["problem_id"]): c for c in map(json.loads, open(R / "prefix_switch/awq3.jsonl"))}
bf = {r["problem_id"]: r["correct"] for r in map(json.loads, open(R / "math500_r1-distill-qwen-1.5b_bf16_noedit_plain_s0.jsonl"))}
pts = sorted({k[1] for k in F})
cont = {t: {k[2] for k, c in F.items() if k[0] == "awq3" and k[1] == t and c["status"] == "continued"} for t in pts}
nested = set.intersection(*cont.values())
rng = np.random.default_rng(0)
out = {"budget": a.budget, "n_nested": len(nested), "rows": []}
for label, budget, sets in [("as_run", None, cont), ("equal_budget", a.budget, cont),
                            ("nested", None, {t: nested for t in pts}), ("nested_equal_budget", a.budget, {t: nested for t in pts})]:
    for t in pts:
        ids = sorted(sets[t])
        ok = lambda c: bool(c["correct"]) and (budget is None or c["cont_tokens"] <= budget)
        qf = np.array([ok(F[("awq3", t, i)]) for i in ids], float)
        qq = np.array([ok(Q[("awq3", t, i)]) for i in ids], float)
        f0 = np.array([bool(bf[i]) for i in ids], float)
        n = len(ids); idx = rng.integers(0, n, (5000, n))
        rb = (qf[idx].mean(1) - qq[idx].mean(1)) / (f0[idx].mean(1) - qq[idx].mean(1))
        out["rows"].append({"analysis": label, "t": t, "n": n, "QF": round(qf.mean() * 100, 1), "QQ": round(qq.mean() * 100, 1),
                            "F0": round(f0.mean() * 100, 1), "R": round((qf.mean() - qq.mean()) / (f0.mean() - qq.mean()), 3),
                            "R_ci95": [round(float(x), 3) for x in np.percentile(rb, [2.5, 97.5])]})
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(out, indent=1))
for r in out["rows"]:
    print(r)
