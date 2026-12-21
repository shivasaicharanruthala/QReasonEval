#!/usr/bin/env python
"""Holm-Bonferroni correction over the paper's main comparisons (one family, 34 tests).

p-values come from the paired tests already run: exact McNemar for single-sample cells (results/cmp_*.json
or computed on the pod), and paired sign-flip permutation tests (4,000-5,000 permutations, so the smallest
reportable p is ~2e-4) for multi-sample cells (MATH-500 3 samples/problem, AIME 4 samples/problem).
McNemar p-values printed as 0.0 in cmp_*.json are entered as 1e-6 (they are below that).

  python scripts/holm_main_table.py --out results/analysis/holm_main_table
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

PERM_FLOOR = 1 / 4001
TINY = 1e-6

# (benchmark, model, comparison, difference in points, p, test, source)
TESTS = [
    # MATH-500, single sample (500 problems), exact McNemar
    ("MATH-500", "AWQ-3", "penalty vs no fix", +25.6, TINY, "McNemar", "cmp_awq3_math500.json"),
    ("MATH-500", "AWQ-3", "edit vs no fix", +37.0, TINY, "McNemar", "cmp_awq3_math500.json"),
    ("MATH-500", "AWQ-3", "penalty vs edit", -11.4, TINY, "McNemar", "cmp_awq3_edit_vs_baselines.json"),
    ("MATH-500", "AWQ-3", "NoThinking vs edit", -10.8, 6e-6, "McNemar", "cmp_awq3_edit_vs_baselines.json"),
    ("MATH-500", "AWQ-3", "3k budget vs edit", -1.0, 0.687885, "McNemar", "cmp_awq3_edit_vs_baselines.json"),
    ("MATH-500", "AWQ-3", "edit vs 8k budget", -1.2, 0.633756, "McNemar", "cmp_awq3_gate.json"),
    ("MATH-500", "AWQ-3", "8k budget vs edit + 8k", -1.0, 0.693686, "McNemar", "cmp_awq3_edit_plus_budget.json"),
    ("MATH-500", "AWQ-3", "gated edit vs 8k budget", -23.2, TINY, "McNemar", "cmp_awq3_gate.json"),
    ("MATH-500", "BF16", "edit vs no fix", -4.0, 0.013489, "McNemar", "cmp_bf16_math500.json"),
    ("MATH-500", "GPTQ-3", "penalty vs no fix", -3.8, 0.042165, "McNemar", "cmp_gptq3_math500.json"),
    ("MATH-500", "GPTQ-3", "edit vs no fix", -3.4, 0.085689, "McNemar", "cmp_gptq3_math500.json"),
    ("MATH-500", "AWQ-4", "edit vs no fix", -1.6, 0.439705, "McNemar", "cmp_awq4_math500.json"),
    ("MATH-500", "AWQ-4", "penalty vs no fix", +1.4, 0.463818, "McNemar", "cmp_awq4_math500.json"),
    ("MATH-500", "GPTQ-4", "edit vs no fix", -3.2, 0.092912, "McNemar", "cmp_gptq4_math500.json"),
    ("MATH-500", "GPTQ-4", "penalty vs no fix", -1.2, 0.518958, "McNemar", "cmp_gptq4_math500.json"),
    # MATH-500, 3 samples per problem, sign-flip permutation
    ("MATH-500 (3 samples)", "AWQ-3", "8k budget vs no fix", +36.5, PERM_FLOOR, "perm", "pod analysis 2026-12-19"),
    ("MATH-500 (3 samples)", "AWQ-3", "edit vs 8k budget", -1.3, 0.3897, "perm", "pod analysis 2026-12-19"),
    ("MATH-500 (3 samples)", "AWQ-3", "edit + 8k vs 8k budget", -0.5, 0.7506, "perm", "pod analysis 2026-12-19"),
    ("MATH-500 (3 samples)", "AWQ-3", "penalty vs 8k budget", -10.2, PERM_FLOOR, "perm", "pod analysis 2026-12-19"),
    ("MATH-500 (3 samples)", "BF16", "8k budget vs no fix", -1.0, 0.2512, "perm", "pod analysis 2026-12-19"),
    ("MATH-500 (3 samples)", "BF16", "edit vs no fix", -3.1, 0.0032, "perm", "pod analysis 2026-12-19"),
    ("MATH-500 (3 samples)", "BF16", "edit vs 8k budget", -2.1, 0.0377, "perm", "pod analysis 2026-12-19"),
    # AIME 2024+2025, 4 samples per problem, sign-flip permutation
    ("AIME (4 samples)", "AWQ-3", "8k budget vs no fix", +6.2, 0.0176, "perm", "pod analysis 2026-12-16"),
    ("AIME (4 samples)", "GPTQ-3", "8k budget vs no fix", +3.7, 0.4273, "perm", "pod analysis 2026-12-16"),
    ("AIME (4 samples)", "BF16", "8k budget vs no fix", -5.8, 0.1896, "perm", "pod analysis 2026-12-16"),
    ("AIME (4 samples)", "BF16", "16k budget vs no fix", -3.8, 0.414, "perm", "pod analysis 2026-12-17"),
    ("AIME (4 samples)", "AWQ-3", "16k budget vs 8k budget", -4.6, 0.195, "perm", "pod analysis 2026-12-17"),
    ("AIME (4 samples)", "AWQ-3", "penalty vs 8k budget", -5.0, 0.337, "perm", "pod analysis 2026-12-17"),
    ("AIME (4 samples)", "AWQ-3", "edit + 8k vs 8k budget", -5.0, 0.30, "perm", "pod analysis 2026-12-17"),
    ("AIME (4 samples)", "BF16", "calibrated loop-stop vs 8k budget", -9.6, 0.046, "perm", "pod analysis 2026-12-17"),
    ("AIME (4 samples)", "AWQ-3", "calibrated loop-stop vs 8k budget", -8.3, 0.018, "perm", "pod analysis 2026-12-17"),
    # GSM8K (1,319 problems), exact McNemar
    ("GSM8K", "AWQ-3", "edit vs 8k budget", +4.5, 0.0005, "McNemar", "pod analysis 2026-12-18"),
    ("GSM8K", "GPTQ-3", "edit vs 8k budget", -0.8, 0.5385, "McNemar", "pod analysis 2026-12-18"),
    ("GSM8K", "BF16", "edit vs 8k budget", -2.0, 0.0382, "McNemar", "pod analysis 2026-12-18"),
]


def holm(ps):
    """Holm step-down adjusted p-values (monotone, capped at 1)."""
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    adj, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * ps[i]))
        adj[i] = running
    return adj


def fmt(p):
    return "<1e-6" if p <= TINY else ("<2.5e-4" if p <= PERM_FLOOR else f"{p:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    adj = holm([t[4] for t in TESTS])
    rows = []
    for t, q in zip(TESTS, adj):
        bench, model, comp, diff, p, test, src = t
        rows.append({"benchmark": bench, "model": model, "comparison": comp, "diff_points": diff, "p": p,
                     "p_holm": q, "significant_raw": p < a.alpha, "significant_holm": q < a.alpha,
                     "test": test, "source": src})
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps({"family_size": len(rows), "alpha": a.alpha, "tests": rows}, indent=2))
    lines = [f"# Holm-Bonferroni correction over the main comparisons ({len(rows)} tests, alpha = {a.alpha})", "",
             "| Benchmark | Model | Comparison | Diff (pts) | p | p (Holm) | Holm sig. | Test |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        mark = "yes" if r["significant_holm"] else ("lost" if r["significant_raw"] else "no")
        lines.append(f"| {r['benchmark']} | {r['model']} | {r['comparison']} | {r['diff_points']:+.1f} | "
                     f"{fmt(r['p'])} | {fmt(r['p_holm'])} | {mark} | {r['test']} |")
    lost = [r for r in rows if r["significant_raw"] and not r["significant_holm"]]
    lines += ["", f"Significant before correction: {sum(r['significant_raw'] for r in rows)}; after Holm: "
              f"{sum(r['significant_holm'] for r in rows)}. \"lost\" = significant at {a.alpha} only before correction.",
              "Permutation p-values are floored at ~2.5e-4 by the number of permutations."]
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("lost:", [(r["model"], r["benchmark"], r["comparison"]) for r in lost])


if __name__ == "__main__":
    main()
