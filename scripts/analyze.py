#!/usr/bin/env python
"""Compare runs on the same problems: accuracy with bootstrap 95% CI, accuracy by MATH level,
and paired tests (exact McNemar; paired bootstrap of the accuracy difference) against a reference.

  python scripts/analyze.py --ref results/A.jsonl results/B.jsonl results/C.jsonl --out results/cmp.json
Labels default to the run names; pass --labels to shorten.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path


def load(path):
    """problem_id -> merged record; with several samples per problem, 'correct' becomes the mean over samples
    and tokens/hit_cap are averaged too."""
    groups = defaultdict(list)
    for line in open(path):
        r = json.loads(line)
        groups[r["problem_id"]].append(r)
    rows = {}
    for pid, rs in groups.items():
        m = dict(rs[0])
        m["correct"] = sum(bool(r["correct"]) for r in rs) / len(rs)
        m["total_tokens"] = sum(r["total_tokens"] for r in rs) / len(rs)
        m["hit_cap"] = sum(bool(r["hit_cap"]) for r in rs) / len(rs)
        m["n_samples"] = len(rs)
        rows[pid] = m
    return rows


def boot_ci(xs, n=2000, seed=0):
    rng = random.Random(seed)
    k = len(xs)
    means = sorted(sum(xs[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n)]


def mcnemar_exact(b, c):
    """Two-sided exact binomial test on discordant pairs b (ref right, other wrong) and c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--labels", nargs="*")
    ap.add_argument("--out")
    a = ap.parse_args()
    paths = [a.ref] + a.runs
    labels = a.labels or [Path(p).stem for p in paths]
    data = [load(p) for p in paths]
    ids = sorted(set.intersection(*[set(d) for d in data]))
    ref = data[0]
    report = {"n_common": len(ids), "runs": {}}
    for lab, d in zip(labels, data):
        xs = [float(d[i]["correct"]) for i in ids]
        lo, hi = boot_ci(xs)
        by_level = defaultdict(list)
        for i in ids:
            by_level[str((d[i].get("meta") or {}).get("level"))].append(float(d[i]["correct"]))
        entry = {
            "accuracy": round(sum(xs) / len(xs), 4), "ci95": [round(lo, 4), round(hi, 4)],
            "mean_tokens": round(sum(d[i]["total_tokens"] for i in ids) / len(ids), 1),
            "hit_cap": round(sum(float(d[i]["hit_cap"]) for i in ids) / len(ids), 4),
            "samples_per_problem": max(d[i]["n_samples"] for i in ids),
            "by_level": {k: [round(sum(v) / len(v), 3), len(v)] for k, v in sorted(by_level.items())},
        }
        if d is not ref:
            diffs = [float(d[i]["correct"]) - float(ref[i]["correct"]) for i in ids]
            dlo, dhi = boot_ci(diffs)
            entry["vs_ref"] = {"diff": round(sum(diffs) / len(diffs), 4), "diff_ci95": [round(dlo, 4), round(dhi, 4)]}
            single = all(d[i]["n_samples"] == 1 and ref[i]["n_samples"] == 1 for i in ids)
            if single:   # exact McNemar needs one sample per problem
                b = sum(1 for i in ids if ref[i]["correct"] and not d[i]["correct"])
                c = sum(1 for i in ids if d[i]["correct"] and not ref[i]["correct"])
                entry["vs_ref"].update({"ref_only_correct": b, "this_only_correct": c,
                                        "mcnemar_p": round(mcnemar_exact(b, c), 6)})
            else:        # paired sign-flip permutation test on per-problem mean differences
                rng = random.Random(1)
                obs = abs(sum(diffs))
                hits = sum(abs(sum(x if rng.random() < 0.5 else -x for x in diffs)) >= obs - 1e-12 for _ in range(5000))
                entry["vs_ref"]["perm_p"] = round((hits + 1) / 5001, 5)
        report["runs"][lab] = entry
    print(json.dumps(report, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
