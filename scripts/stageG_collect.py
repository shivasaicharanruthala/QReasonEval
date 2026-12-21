"""Stage G: per-cell counts and paired discordance tables from the run files (no text), for the stats.

  python scripts/stageG_collect.py --results results --out results/analysis/stageG_counts.json
Discordance (b, c) for A vs B over the same items: b = A right & B wrong, c = A wrong & B right.
"""
import argparse
import json
from pathlib import Path


def load(p, key):
    return {key(r): r for r in map(json.loads, open(p))}


def pair(A, B):
    ks = sorted(set(A) & set(B))
    a = sum(A[k]["correct"] for k in ks); b_ = sum(B[k]["correct"] for k in ks)
    b = sum(A[k]["correct"] and not B[k]["correct"] for k in ks)
    c = sum(B[k]["correct"] and not A[k]["correct"] for k in ks)
    return {"n": len(ks), "correct_a": a, "correct_b": b_, "b": b, "c": c}


def cell(rows):
    n = len(rows)
    return {"n": n, "correct": sum(r["correct"] for r in rows), "hit_cap": sum(bool(r.get("hit_cap")) for r in rows),
            "mean_tokens": round(sum(r.get("total_tokens", r.get("cont_tokens", 0)) for r in rows) / max(n, 1), 1)}


ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results")
ap.add_argument("--out", default="results/analysis/stageG_counts.json")
a = ap.parse_args()
R = Path(a.results)
out = {}

# 1. prefix switching
ps = {c: load(R / "prefix_switch" / f"{c}.jsonl", lambda r: (r["source"], r["t"], r["problem_id"])) for c in ("bf16", "awq3")}
pts = sorted({k[1] for k in ps["bf16"]})
out["prefix"] = {}
for src in ("awq3", "bf16"):
    for t in pts:
        ks = [k for k in ps["bf16"] if k[0] == src and k[1] == t]
        cont = [k for k in ks if ps["bf16"][k]["status"] == "continued"]
        F = {k: ps["bf16"][k] for k in cont}; Q = {k: ps["awq3"][k] for k in cont}
        d = pair(F, Q)
        d.update(n_all=len(ks), source_correct_on_continued=sum(F[k]["source_correct"] for k in cont),
                 capped_F=sum(F[k]["hit_cap"] for k in cont), capped_Q=sum(Q[k]["hit_cap"] for k in cont),
                 tokens_F=round(sum(F[k]["cont_tokens"] for k in cont) / max(1, len(cont)), 1),
                 tokens_Q=round(sum(Q[k]["cont_tokens"] for k in cont) / max(1, len(cont)), 1),
                 finished_before_t_correct=sum(ps["bf16"][k]["correct"] for k in ks if k not in F))
        out["prefix"][f"{src}@{t}"] = d   # a = continued by BF16, b = continued by AWQ-3
# per-problem 0/1 strings (problem order = sorted ids) for bootstrap: for each source and t, over the problems
# continued at t: QF/QQ (or FF/FQ) = continuation by BF16 / AWQ-3; F0, Q0 = the BF16 / AWQ-3 from-scratch run
# (the source traces) on the same problems.
src_rows = {s: {k[2]: ps["bf16"][k] for k in ps["bf16"] if k[0] == s and k[1] == pts[0]} for s in ("awq3", "bf16")}
out["prefix_vectors"] = {}
for src in ("awq3", "bf16"):
    for t in pts:
        cont = sorted(k for k in ps["bf16"] if k[0] == src and k[1] == t and ps["bf16"][k]["status"] == "continued")
        v = lambda rows: "".join("1" if r["correct"] else "0" for r in rows)
        out["prefix_vectors"][f"{src}@{t}"] = {
            "cont_bf16": v([ps["bf16"][k] for k in cont]), "cont_awq3": v([ps["awq3"][k] for k in cont]),
            "scratch_bf16": "".join("1" if src_rows["bf16"][k[2]]["source_correct"] else "0" for k in cont),
            "scratch_awq3": "".join("1" if src_rows["awq3"][k[2]]["source_correct"] else "0" for k in cont),
            "capped_bf16": "".join("1" if ps["bf16"][k]["hit_cap"] else "0" for k in cont)}
# same problems at every t, for the problems still thinking at the largest t in both sources
out["prefix_points"] = pts

# 2. other runs: summaries + paired tables
def run(name):
    p = R / f"{name}.jsonl"
    return load(p, lambda r: (r["problem_id"], r.get("sample", 0))) if p.exists() else None

runs = {
    "7b_bf16": "math500_r1-distill-qwen-7b_bf16full_noedit_plain_s0",
    "7b_awq3": "math500_r1-distill-qwen-7b_awq3full_noedit_plain_s0",
    "7b_awq3_b8k": "math500_r1-distill-qwen-7b_awq3full_noedit_plain-bf8192_s0",
    "7b_bf16_b8k": "math500_r1-distill-qwen-7b_bf16full_noedit_plain-bf8192_s0",
    "aime_awq3_b8k_a2k": "aime_r1-distill-qwen-1.5b_awq3_noedit_plain-bf8192_s0k4",
    "aime_awq3_b8k_a4k": "aime_r1-distill-qwen-1.5b_awq3_noedit_plain-bf8192a4096_s0k4",
    "aime_bf16_b8k_a2k": "aime_r1-distill-qwen-1.5b_bf16_noedit_plain-bf8192_s0k4",
    "aime_bf16_b8k_a4k": "aime_r1-distill-qwen-1.5b_bf16_noedit_plain-bf8192a4096_s0k4",
    "aime_edit_b8k_a2k": "aime_r1-distill-qwen-1.5b_awq3_awq3_proj_L14-26_a0.5_plain-bf8192_s0k4",
    "aime_edit_b8k_a4k": "aime_r1-distill-qwen-1.5b_awq3_awq3_proj_L14-26_a0.5_plain-bf8192a4096_s0k4",
    "aime_gptq3_b8k_a2k": "aime_r1-distill-qwen-1.5b_gptq3_noedit_plain-bf8192_s0k4",
    "aime_gptq3_b8k_a4k": "aime_r1-distill-qwen-1.5b_gptq3_noedit_plain-bf8192a4096_s0k4",
    "aime_awq3_none": "aime_r1-distill-qwen-1.5b_awq3_noedit_plain_s0k4",
    "aime_bf16_none": "aime_r1-distill-qwen-1.5b_bf16_noedit_plain_s0k4",
    "q3_bf16": "math500_qwen3-1.7b_bf16_noedit_plain_s0",
    "q3_awq3": "math500_qwen3-1.7b_awq3_noedit_plain_s0",
    "q3_awq3_b8k": "math500_qwen3-1.7b_awq3_noedit_plain-bf8192_s0",
    "awq3_none_1p5": "math500_r1-distill-qwen-1.5b_awq3_noedit_plain_s0",
    "bf16_none_1p5": "math500_r1-distill-qwen-1.5b_bf16_noedit_plain_s0",
    "rs_L14-26": "math500_r1-distill-qwen-1.5b_awq3-restoreL14-26_noedit_plain_s0",
    "rs_L1-13": "math500_r1-distill-qwen-1.5b_awq3-restoreL1-13_noedit_plain_s0",
}
D = {k: run(v) for k, v in runs.items()}
out["cells"] = {k: cell(list(v.values())) for k, v in D.items() if v}
out["missing"] = [k for k, v in D.items() if not v]
pairs = [("7b_awq3", "7b_bf16"), ("7b_awq3_b8k", "7b_awq3"), ("7b_bf16_b8k", "7b_bf16"),
         ("aime_awq3_b8k_a4k", "aime_awq3_b8k_a2k"), ("aime_bf16_b8k_a4k", "aime_bf16_b8k_a2k"),
         ("aime_edit_b8k_a4k", "aime_edit_b8k_a2k"), ("aime_gptq3_b8k_a4k", "aime_gptq3_b8k_a2k"),
         ("aime_awq3_b8k_a4k", "aime_awq3_none"), ("aime_edit_b8k_a4k", "aime_awq3_b8k_a4k"),
         ("q3_awq3", "q3_bf16"), ("q3_awq3_b8k", "q3_awq3"),
         ("rs_L14-26", "awq3_none_1p5"), ("rs_L1-13", "awq3_none_1p5"), ("rs_L14-26", "rs_L1-13"),
         ("bf16_none_1p5", "awq3_none_1p5")]
out["pairs"] = {f"{x}|{y}": pair(D[x], D[y]) for x, y in pairs if D[x] and D[y]}
# restoration is on the first 200 problems; the matching baseline cells on those problems
if D["rs_L14-26"] or D["rs_L1-13"]:
    ids = set(next(v for v in (D["rs_L14-26"], D["rs_L1-13"]) if v))
    for k in ("awq3_none_1p5", "bf16_none_1p5"):
        out["cells"][k + "_first200"] = cell([D[k][i] for i in ids])
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(out, indent=1))
print(json.dumps(out, separators=(",", ":")))
