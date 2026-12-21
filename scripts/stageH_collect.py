"""Stage H collection: counts, exact McNemar tests and bootstrap CIs (no scipy needed).

  python scripts/stageH_collect.py --results results --out results/analysis/stageH_stats.json
"""
import argparse
import glob
import json
import math
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results")
ap.add_argument("--out", default="results/analysis/stageH_stats.json")
a = ap.parse_args()
R = Path(a.results)
rng = np.random.default_rng(0)


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def load(name):
    p = R / f"{name}.jsonl"
    if not p.exists():
        return None
    return {(r["problem_id"], r.get("sample", 0)): r for r in map(json.loads, open(p))}


def cell(D, ids=None):
    ks = ids if ids is not None else sorted(D)
    rows = [D[k] for k in ks]
    n = len(rows)
    return {"n": n, "acc": round(100 * sum(r["correct"] for r in rows) / n, 1),
            "capped": round(100 * sum(bool(r.get("hit_cap")) for r in rows) / n, 1),
            "tokens": round(sum(r["total_tokens"] for r in rows) / n)}


def pair(A, B, ids=None):
    ks = ids if ids is not None else sorted(set(A) & set(B))
    b = sum(A[k]["correct"] and not B[k]["correct"] for k in ks)
    c = sum(B[k]["correct"] and not A[k]["correct"] for k in ks)
    d = 100 * np.array([float(A[k]["correct"]) - float(B[k]["correct"]) for k in ks])
    idx = rng.integers(0, len(ks), (5000, len(ks)))
    lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
    return {"n": len(ks), "diff": round(float(d.mean()), 1), "ci95": [round(float(lo), 1), round(float(hi), 1)],
            "b": b, "c": c, "p": float(f"{mcnemar(b, c):.3g}")}


def gap_share(X, Q, F, ids):
    x = np.array([float(X[k]["correct"]) for k in ids]); q = np.array([float(Q[k]["correct"]) for k in ids])
    f = np.array([float(F[k]["correct"]) for k in ids])
    idx = rng.integers(0, len(ids), (5000, len(ids)))
    s = (x[idx].mean(1) - q[idx].mean(1)) / (f[idx].mean(1) - q[idx].mean(1))
    return {"share": round(float((x.mean() - q.mean()) / (f.mean() - q.mean())), 3),
            "ci95": [round(float(v), 3) for v in np.percentile(s, [2.5, 97.5])]}


P = "math500_r1-distill-qwen-1.5b_"
out = {}
none = load(P + "awq3_noedit_plain_s0"); bf = load(P + "bf16_noedit_plain_s0")
# 1. restoration on all 500
r14 = load(P + "awq3-restoreAll500L14-26_noedit_plain_s0"); r1 = load(P + "awq3-restoreAll500L1-13_noedit_plain_s0")
ids = sorted(set(none) & set(r14) & set(r1))
out["restore500"] = {
    "cells": {"awq3_none": cell(none, ids), "restore_14-26": cell(r14, ids), "restore_1-13": cell(r1, ids), "bf16": cell(bf, ids)},
    "share_14-26": gap_share(r14, none, bf, ids), "share_1-13": gap_share(r1, none, bf, ids),
    "14-26_vs_none": pair(r14, none, ids), "1-13_vs_none": pair(r1, none, ids), "14-26_vs_1-13": pair(r14, r1, ids)}
# 2. random-layer controls, first 200
ra = load(P + "awq3-restoreAllrandA_noedit_plain_s0"); rb = load(P + "awq3-restoreAllrandB_noedit_plain_s0")
s14 = load(P + "awq3-restoreAllL14-26_noedit_plain_s0"); s1 = load(P + "awq3-restoreAllL1-13_noedit_plain_s0")
ids2 = sorted(set(ra) & set(rb) & set(s14) & set(s1))
out["restore200_controls"] = {
    "cells": {"awq3_none": cell(none, ids2), "14-26": cell(s14, ids2), "1-13": cell(s1, ids2), "randA": cell(ra, ids2),
              "randB": cell(rb, ids2), "bf16": cell(bf, ids2)},
    "shares": {k: gap_share(v, none, bf, ids2) for k, v in [("14-26", s14), ("1-13", s1), ("randA", ra), ("randB", rb)]},
    "14-26_vs_randA": pair(s14, ra, ids2), "14-26_vs_randB": pair(s14, rb, ids2), "14-26_vs_1-13": pair(s14, s1, ids2)}
# 3. calibration draws, all 500
draws = {"seed42": ("awq3_noedit_plain_s0", "awq3_noedit_plain-bf8192_s0"),
         "seed1": ("awq3cs1full_noedit_plain_s0", "awq3cs1full_noedit_plain-bf8192_s0"),
         "seed2": ("awq3cs2full_noedit_plain_s0", "awq3cs2full_noedit_plain-bf8192_s0")}
cd = {}
for k, (n0, n8) in draws.items():
    A, B = load(P + n0), load(P + n8)
    cd[k] = {"none": cell(A), "b8k": cell(B)}
cal = {"cells": cd}
for fix in ("none", "b8k"):
    accs = [cd[k][fix]["acc"] for k in cd]
    cal[f"{fix}_range"] = [min(accs), max(accs)]; cal[f"{fix}_sd"] = round(float(np.std(accs, ddof=1)), 2)
A42, A1, A2 = load(P + "awq3_noedit_plain_s0"), load(P + "awq3cs1full_noedit_plain_s0"), load(P + "awq3cs2full_noedit_plain_s0")
cal["none_seed2_vs_seed42"] = pair(A2, A42); cal["none_seed1_vs_seed42"] = pair(A1, A42)
out["calibration_draws"] = cal
# 4. Qwen3
Q = "math500_qwen3-1.7b_"
qn, qb = load(Q + "bf16_noedit_plain_s0"), load(Q + "awq3_noedit_plain_s0")
q8 = load(Q + "awq3_noedit_plain-bf8192_s0"); q8a = load(Q + "awq3_noedit_plain-bf8192a4096_s0")
qmp = load(Q + "awq3_noedit_mp3_s0")
qe_name = [Path(f).stem for f in glob.glob(str(R / (Q + "awq3_q3awq3*_plain_s0.jsonl")))]
qe = load(qe_name[0]) if qe_name else None
q = {"cells": {k: cell(v) for k, v in [("bf16", qn), ("awq3", qb), ("awq3_b8k", q8), ("awq3_b8k_a4k", q8a),
                                        ("awq3_penalty", qmp), ("awq3_edit", qe)] if v}}
for k, v in [("edit", qe), ("penalty", qmp), ("b8k_a4k", q8a)]:
    if v:
        q[f"{k}_vs_none"] = pair(v, qb); q[f"{k}_vs_b8k"] = pair(v, q8)
        q[f"{k}_share"] = gap_share(v, qb, qn, sorted(set(v) & set(qb) & set(qn)))
out["qwen3"] = q
# 5. history repair
hr = [json.loads(l) for l in open(R / "history_repair/bf16_cont.jsonl")]
H = {}
for t in sorted({c["t"] for c in hr}):
    by = {}
    for c in hr:
        if c["t"] == t:
            by.setdefault(c["variant"], {})[(c["problem_id"], 0)] = dict(c, total_tokens=c["cont_tokens"])
    o = by["original"]
    H[str(t)] = {v: dict(cell(d), kept_chars=round(float(np.mean([r["prefix_chars"] / max(1, r["orig_chars"]) for r in d.values()])), 3),
                         **({"vs_original": pair(d, o, sorted(set(d) & set(o)))} if v != "original" else {}))
                 for v, d in by.items()}
out["history_repair"] = H
# 6. perplexity
for k in ("wikitext2", "reasoning"):
    p = R / f"analysis/ppl_{k}_stageH.json"
    if p.exists():
        out[f"ppl_{k}"] = json.load(open(p))["ppl"]
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(out, indent=1))
print(json.dumps(out, separators=(",", ":")))
