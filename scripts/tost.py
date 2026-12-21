"""Paired equivalence tests (TOST) with a fixed margin, on per-problem accuracy averaged over samples.

For each comparison A vs B: per-problem difference d_i = mean_correct_A(i) - mean_correct_B(i) (in points),
then two one-sided t-tests against -margin and +margin. Equivalent if both reject at alpha=0.05, i.e. the
90% CI of the mean difference lies inside (-margin, +margin). A bootstrap 90% CI is reported as a check.
Margin is fixed before looking: 3 points.

  python scripts/tost.py --results results --out results/analysis/tost.json
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

P = "math500_r1-distill-qwen-1.5b_"
MS = ["_s0", "_s1k2"]   # seed-0 run (1 sample) + seed-1 run (2 samples) = 3 samples per problem
COMPARISONS = [
    ("AWQ-3 edit vs 8k budget", "awq3_awq3_proj_L14-26_a0.5_plain", "awq3_noedit_plain-bf8192"),
    ("AWQ-3 edit+8k vs 8k budget", "awq3_awq3_proj_L14-26_a0.5_plain-bf8192", "awq3_noedit_plain-bf8192"),
    ("BF16 8k budget vs no fix", "bf16_noedit_plain-bf8192", "bf16_noedit_plain"),
    ("BF16 edit vs no fix", "bf16_bf16_proj_L14-26_a0.5_plain", "bf16_noedit_plain"),
    ("BF16 edit vs 8k budget", "bf16_bf16_proj_L14-26_a0.5_plain", "bf16_noedit_plain-bf8192"),
]


def per_problem(results, stem):
    acc = defaultdict(list)
    files = []
    for suf in MS:
        f = Path(results) / f"{P}{stem}{suf}.jsonl"
        if f.exists():
            files.append(f.name)
            for line in open(f):
                r = json.loads(line)
                acc[r["problem_id"]].append(float(r["correct"]))
    return {k: np.mean(v) for k, v in acc.items()}, files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--margin", type=float, default=3.0)
    ap.add_argument("--out", default="results/analysis/tost.json")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    out = []
    for name, sa, sb in COMPARISONS:
        A, fa = per_problem(a.results, sa)
        B, fb = per_problem(a.results, sb)
        ids = sorted(set(A) & set(B))
        if not ids:
            out.append({"comparison": name, "error": "missing files", "files_a": fa, "files_b": fb})
            continue
        d = 100 * np.array([A[i] - B[i] for i in ids])
        n, m, se = len(d), d.mean(), d.std(ddof=1) / np.sqrt(len(d))
        p_lo = 1 - stats.t.cdf((m + a.margin) / se, n - 1)   # H0: diff <= -margin
        p_hi = stats.t.cdf((m - a.margin) / se, n - 1)       # H0: diff >= +margin
        ci = (m - stats.t.ppf(0.95, n - 1) * se, m + stats.t.ppf(0.95, n - 1) * se)
        boot = [d[rng.integers(0, n, n)].mean() for _ in range(10000)]
        out.append({"comparison": name, "n_problems": n, "files_a": fa, "files_b": fb,
                    "mean_diff_points": round(m, 2), "ci90_t": [round(ci[0], 2), round(ci[1], 2)],
                    "ci90_boot": [round(float(np.percentile(boot, 5)), 2), round(float(np.percentile(boot, 95)), 2)],
                    "p_tost": round(float(max(p_lo, p_hi)), 4), "margin": a.margin,
                    "equivalent": bool(max(p_lo, p_hi) < 0.05)})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))
    for r in out:
        print(json.dumps(r))


if __name__ == "__main__":
    main()
