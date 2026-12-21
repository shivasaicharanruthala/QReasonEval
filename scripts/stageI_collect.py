"""Stage I collection: history-repair robustness (4 seeds), BF16-history and AWQ-3-continuation controls,
calibration-dependent method rankings (5 draws), last-layer restoration, recovery-vs-token-saving table.

Multi-seed comparisons are made per problem (mean over seeds) and tested with a sign-flip permutation test and a
problem-level bootstrap (problems are the unit; seeds within a problem are correlated).

  python scripts/stageI_collect.py --results results --out results/analysis/stageI_stats.json
"""
import argparse
import glob
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results")
ap.add_argument("--out", default="results/analysis/stageI_stats.json")
a = ap.parse_args()
R = Path(a.results)
rng = np.random.default_rng(0)
B = 5000


def jl(p):
    return [json.loads(l) for l in open(p)]


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def paired(d):
    """d: per-problem differences (points). Mean, bootstrap 95% CI, sign-flip permutation p."""
    d = np.asarray(d, float); n = len(d)
    boot = d[rng.integers(0, n, (B, n))].mean(1)
    flips = (rng.integers(0, 2, (10000, n)) * 2 - 1) * d
    p = (np.sum(np.abs(flips.mean(1)) >= abs(d.mean()) - 1e-12) + 1) / 10001
    return {"n": n, "diff": round(float(d.mean()), 1), "ci95": [round(float(x), 1) for x in np.percentile(boot, [2.5, 97.5])],
            "p": float(f"{p:.3g}")}


def by_problem(rows, t=None):
    """{variant: {pid: [correct...]}} plus cap rates."""
    out, cap = {}, {}
    for r in rows:
        if t is not None and r["t"] != t:
            continue
        out.setdefault(r["variant"], {}).setdefault(r["problem_id"], []).append(float(r["correct"]))
        cap.setdefault(r["variant"], []).append(float(r["hit_cap"]))
    return out, {k: round(100 * np.mean(v), 1) for k, v in cap.items()}


def compare(V, x, y):
    ids = sorted(set(V[x]) & set(V[y]))
    return paired([100 * (np.mean(V[x][i]) - np.mean(V[y][i])) for i in ids])


out = {}
HR = R / "history_repair"
# (a) AWQ-3 histories at 8k, BF16 continues, seeds 1-4
rows = [r for r in jl(HR / "bf16_cont.jsonl") if r["t"] == 8192]
for s in (2, 3, 4):
    rows += jl(HR / f"bf16_cont_t8k_s{s}.jsonl")
V, cap = by_problem(rows)
vs = ["original", "dedup", "rand_dedup", "recheck", "rand_recheck", "compressed", "bf16_clean"]
acc = {v: round(100 * float(np.mean([np.mean(x) for x in V[v].values()])), 1) for v in vs if v in V}
recov = {v: {"problems": len(V[v]), "share_correct_in_any_seed": round(float(np.mean([max(x) for x in V[v].values()])), 3),
             "share_correct_in_all_seeds": round(float(np.mean([min(x) for x in V[v].values()])), 3)} for v in vs if v in V}
out["repair_awq_hist_8k_4seeds"] = {
    "acc": acc, "capped": cap, "recovery": recov,
    "vs_original": {v: compare(V, v, "original") for v in vs[1:] if v in V},
    "targeted_vs_random": {"dedup_vs_rand_dedup": compare(V, "dedup", "rand_dedup"),
                           "recheck_vs_rand_recheck": compare(V, "recheck", "rand_recheck"),
                           "compressed_vs_rand_recheck": compare(V, "compressed", "rand_recheck")}}
Vawq8 = V
# (b) BF16 histories (4 seeds) vs AWQ-3 histories: repair benefit
brows = sum((jl(HR / f"bf16hist_bf16cont_s{s}.jsonl") for s in (1, 2, 3, 4)), [])
awq4 = [r for r in jl(HR / "bf16_cont.jsonl") if r["t"] == 4096]
outb = {}
for t, Vawq in [(4096, by_problem(awq4)[0]), (8192, Vawq8)]:
    Vb, capb = by_problem(brows, t)
    res = {"bf16_hist_acc": {v: round(100 * float(np.mean([np.mean(x) for x in Vb[v].values()])), 1) for v in Vb},
           "bf16_hist_capped": capb, "n_bf16_problems": len(Vb["original"])}
    for v in ["dedup", "rand_dedup", "recheck", "rand_recheck", "compressed"]:
        db = np.array([100 * (np.mean(Vb[v][i]) - np.mean(Vb["original"][i])) for i in sorted(Vb["original"])])
        da = np.array([100 * (np.mean(Vawq[v][i]) - np.mean(Vawq["original"][i])) for i in sorted(Vawq["original"])])
        bb = db[rng.integers(0, len(db), (B, len(db)))].mean(1); ba = da[rng.integers(0, len(da), (B, len(da)))].mean(1)
        res[v] = {"benefit_bf16_hist": round(float(db.mean()), 1), "benefit_awq_hist": round(float(da.mean()), 1),
                  "excess_awq_minus_bf16": round(float(da.mean() - db.mean()), 1),
                  "excess_ci95": [round(float(x), 1) for x in np.percentile(ba - bb, [2.5, 97.5])]}
    res["note"] = "AWQ-3 histories: 4 seeds at 8k, 1 seed at 4k; BF16 histories: 4 seeds; BF16 traces mostly finish early, so n is small"
    outb[str(t)] = res
out["repair_bf16_vs_awq_history"] = outb
# (c) AWQ-3 continues repaired AWQ-3 histories (8k, seed 1) vs BF16 continuing (seed 1)
Q = {(r["variant"], r["problem_id"]): r for r in jl(HR / "awq3_cont_t8k_s1.jsonl")}
F = {(r["variant"], r["problem_id"]): r for r in jl(HR / "bf16_cont.jsonl") if r["t"] == 8192}
oc = {}
for v in ["original", "dedup", "rand_dedup", "recheck", "rand_recheck", "compressed"]:
    ks = sorted(k for k in Q if k[0] == v)
    qa = np.mean([Q[k]["correct"] for k in ks]); fa = np.mean([F[k]["correct"] for k in ks if k in F])
    d = {"n": len(ks), "awq3_cont_acc": round(100 * float(qa), 1), "awq3_cont_capped": round(100 * float(np.mean([Q[k]["hit_cap"] for k in ks])), 1),
         "bf16_cont_acc": round(100 * float(fa), 1)}
    if v != "original":
        o = {k[1]: Q[k]["correct"] for k in Q if k[0] == "original"}
        b = sum(Q[k]["correct"] and not o[k[1]] for k in ks); c = sum(o[k[1]] and not Q[k]["correct"] for k in ks)
        d["awq3_cont_vs_original"] = {"b": b, "c": c, "diff": round(100 * (b - c) / len(ks), 1), "p": float(f"{mcnemar(b, c):.3g}")}
    oc[v] = d
out["repair_awq3_continuation_8k"] = oc


# (d) calibration-dependent rankings, first 200
def load(name):
    p = R / f"{name}.jsonl"
    return {r["problem_id"]: r for r in jl(p) if r.get("sample", 0) == 0} if p.exists() else None


P = "math500_r1-distill-qwen-1.5b_"
ids200 = sorted(load(P + "awq3cs3r_noedit_plain_s0"))
cells = {
    "seed42": {"none": "awq3_noedit_plain_s0", "b8k": "awq3_noedit_plain-bf8192_s0", "penalty": "awq3_noedit_mp3_s0",
               "edit": "awq3_awq3_proj_L14-26_a0.5_plain_s0", "edit_b8k": "awq3_awq3_proj_L14-26_a0.5_plain-bf8192_s0"}}
for s in (1, 2, 3, 4):
    t = f"awq3cs{s}r"
    base = f"awq3cs{s}full" if s <= 2 else t
    cells[f"seed{s}"] = {"none": f"{base}_noedit_plain_s0", "b8k": f"{base}_noedit_plain-bf8192_s0",
                         "penalty": f"{t}_noedit_mp3_s0", "edit": f"{t}_awq3cs{s}_proj_L14-26_a0.5_plain_s0",
                         "edit_b8k": f"{t}_awq3cs{s}_proj_L14-26_a0.5_plain-bf8192_s0"}
methods = ["none", "b8k", "penalty", "edit", "edit_b8k"]
tab, toks, data = {}, {}, {}
for d, m in cells.items():
    tab[d], toks[d] = {}, {}
    for meth, name in m.items():
        D = load(P + name)
        if D is None:
            tab[d][meth] = None; continue
        data[(d, meth)] = D
        tab[d][meth] = round(100 * float(np.mean([D[i]["correct"] for i in ids200])), 1)
        toks[d][meth] = round(float(np.mean([D[i]["total_tokens"] for i in ids200])))


def kendall(x, y):
    c = dsc = 0
    for i, j in combinations(range(len(x)), 2):
        s = np.sign(x[i] - x[j]) * np.sign(y[i] - y[j])
        c += s > 0; dsc += s < 0
    return round((c - dsc) / (len(x) * (len(x) - 1) / 2), 3)


draws = [d for d in tab if all(tab[d][m] is not None for m in methods)]
fixes = methods[1:]
taus = {f"{x}|{y}": kendall([tab[x][m] for m in fixes], [tab[y][m] for m in fixes]) for x, y in combinations(draws, 2)}
spread = {m: {"min": min(tab[d][m] for d in draws), "max": max(tab[d][m] for d in draws),
              "sd": round(float(np.std([tab[d][m] for d in draws], ddof=1)), 2)} for m in methods}
best = {d: max(fixes, key=lambda m: tab[d][m]) for d in draws}
pairs = {}
for d in draws:
    for x, y in [("edit", "b8k"), ("edit_b8k", "b8k"), ("penalty", "b8k")]:
        A, Bd = data[(d, x)], data[(d, y)]
        b = sum(A[i]["correct"] and not Bd[i]["correct"] for i in ids200); c = sum(Bd[i]["correct"] and not A[i]["correct"] for i in ids200)
        pairs[f"{d}:{x}_vs_{y}"] = {"diff": round(100 * (b - c) / len(ids200), 1), "b": b, "c": c, "p": float(f"{mcnemar(b, c):.3g}")}
out["calibration_rankings_first200"] = {"n_problems": len(ids200), "draws": draws, "acc": tab, "tokens": toks,
                                        "kendall_tau_fixes": taus, "mean_tau": round(float(np.mean(list(taus.values()))), 3),
                                        "spread": spread, "best_fix_per_draw": best, "paired_vs_budget": pairs}
# (e) last-layer restoration, first 200
none, bf = load(P + "awq3_noedit_plain_s0"), load(P + "bf16_noedit_plain_s0")
qa, fa = np.array([none[i]["correct"] for i in ids200], float), np.array([bf[i]["correct"] for i in ids200], float)
sets = {"L27": True, "L26": False, "L26-27": True, "W27a": True, "W27b": True, "randA": True,
        "randB": False, "X27a": False, "X27b": False, "L14-26": False, "L1-13": False}
ll = {}
for k, has27 in sets.items():
    D = load(P + f"awq3-restoreAll{k}_noedit_plain_s0")
    if D is None:
        ll[k] = None; continue
    x = np.array([D[i]["correct"] for i in ids200], float)
    idx = rng.integers(0, len(ids200), (B, len(ids200)))
    sh = (x[idx].mean(1) - qa[idx].mean(1)) / (fa[idx].mean(1) - qa[idx].mean(1))
    b = int(((x == 1) & (qa == 0)).sum()); c = int(((x == 0) & (qa == 1)).sum())
    ll[k] = {"has_27": has27, "acc": round(100 * x.mean(), 1), "capped": round(100 * float(np.mean([D[i]["hit_cap"] for i in ids200])), 1),
             "tokens": round(float(np.mean([D[i]["total_tokens"] for i in ids200]))),
             "share": round(float((x.mean() - qa.mean()) / (fa.mean() - qa.mean())), 3),
             "share_ci95": [round(float(v), 3) for v in np.percentile(sh, [2.5, 97.5])], "vs_none_p": float(f"{mcnemar(b, c):.3g}")}
w = [ll[k]["acc"] for k in ("randA", "W27a", "W27b") if ll.get(k)]; wo = [ll[k]["acc"] for k in ("randB", "X27a", "X27b") if ll.get(k)]
out["last_layer_first200"] = {"none_acc": round(100 * qa.mean(), 1), "bf16_acc": round(100 * fa.mean(), 1), "sets": ll,
                              "random13_with27_mean": round(float(np.mean(w)), 1) if w else None,
                              "random13_without27_mean": round(float(np.mean(wo)), 1) if wo else None}


# (f) recovery vs token saving (summaries, full runs)
def summ(name):
    p = R / f"{name}.summary.json"
    return json.load(open(p)) if p.exists() else None


rt = []
for model, q, f, fixes_ in [
    ("R1-1.5B", P + "awq3_noedit_plain_s0", P + "bf16_noedit_plain_s0",
     {"8k budget": P + "awq3_noedit_plain-bf8192_s0", "marker penalty": P + "awq3_noedit_mp3_s0",
      "edit": P + "awq3_awq3_proj_L14-26_a0.5_plain_s0", "edit + 8k": P + "awq3_awq3_proj_L14-26_a0.5_plain-bf8192_s0",
      "restore L14-26": P + "awq3-restoreAll500L14-26_noedit_plain_s0", "restore L1-13": P + "awq3-restoreAll500L1-13_noedit_plain_s0"}),
    ("Qwen3-1.7B", "math500_qwen3-1.7b_awq3_noedit_plain_s0", "math500_qwen3-1.7b_bf16_noedit_plain_s0",
     {"8k budget": "math500_qwen3-1.7b_awq3_noedit_plain-bf8192_s0", "8k budget, 4k answer": "math500_qwen3-1.7b_awq3_noedit_plain-bf8192a4096_s0",
      "marker penalty": "math500_qwen3-1.7b_awq3_noedit_mp3_s0",
      "edit": next((Path(g).name[:-len(".summary.json")] for g in glob.glob(str(R / "math500_qwen3-1.7b_awq3_q3awq3*_plain_s0.summary.json"))), "")}),
    ("R1-7B", "math500_r1-distill-qwen-7b_awq3full_noedit_plain_s0", "math500_r1-distill-qwen-7b_bf16full_noedit_plain_s0",
     {"8k budget": "math500_r1-distill-qwen-7b_awq3full_noedit_plain-bf8192_s0"})]:
    Sq, Sf = summ(q), summ(f)
    for fix, name in fixes_.items():
        S = summ(name) if name else None
        if not (S and Sq and Sf):
            continue
        rt.append({"model": model, "fix": fix, "acc": round(100 * S["accuracy"], 1),
                   "recovered_share": round((S["accuracy"] - Sq["accuracy"]) / (Sf["accuracy"] - Sq["accuracy"]), 3),
                   "token_saving": round(1 - S["mean_tokens"] / Sq["mean_tokens"], 3)})
out["recovery_vs_tokens"] = rt
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(out, indent=1))
print(json.dumps(out, separators=(",", ":")))
