#!/usr/bin/env python
"""Pick the marker-penalty strength per checkpoint from the sweep on MATH train problems.

Rule (fixed before looking at test results): among penalty > 0, highest accuracy; ties broken
by lower mean tokens. Writes results/lambda_choice.json: {tag: {"lambda": x, "table": [...]}}.

  python scripts/select_lambda.py --tags awq4 awq3 --dataset math_train
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--dataset", default="math_train")
    ap.add_argument("--model", default="r1-distill-qwen-1.5b")
    ap.add_argument("--results", default=str(ROOT / "results"))
    a = ap.parse_args()
    res = Path(a.results)
    choice = {}
    for tag in a.tags:
        rows = []
        for f in sorted(res.glob(f"{a.dataset}_{a.model}_{tag}-sweep_noedit_*_s0.summary.json")):
            s = json.loads(f.read_text())
            decode = s["run"].split("_noedit_")[1].rsplit("_s", 1)[0]
            lam = 0.0 if decode == "plain" else float(decode.replace("mp", ""))
            rows.append({"lambda": lam, "accuracy": s["accuracy"], "mean_tokens": s["mean_tokens"],
                         "hit_cap_rate": s["hit_cap_rate"], "n": s["n"]})
        rows.sort(key=lambda r: r["lambda"])
        cands = [r for r in rows if r["lambda"] > 0]
        if not cands:
            raise SystemExit(f"no sweep results for {tag}")
        best = max(cands, key=lambda r: (r["accuracy"], -r["mean_tokens"]))
        choice[tag] = {"lambda": best["lambda"], "rule": "max accuracy, ties -> fewer tokens", "table": rows}
        print(tag, "->", best["lambda"])
        for r in rows:
            print("   ", r)
    (res / "lambda_choice.json").write_text(json.dumps(choice, indent=2))


if __name__ == "__main__":
    main()
