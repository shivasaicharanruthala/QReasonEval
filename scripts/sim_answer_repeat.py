#!/usr/bin/env python
"""Offline simulation of an early stopping rule: stop thinking as soon as the model has stated the same
candidate answer k times (\\boxed{X} or "the answer is X"), and answer with that candidate.

This fires at the start of re-verification - before a loop forms - instead of waiting for loop evidence.
It is simulated on finished no-fix traces: the trace is cut at the k-th repeat, the repeated candidate is
graded as the final answer, and tokens are counted up to the cut plus a fixed answer cost. Traces where the
rule never fires keep their original outcome and length. This is slightly optimistic: it assumes the model
would write the repeated candidate as its final answer after the thinking is closed.

  python scripts/sim_answer_repeat.py results/A.jsonl ... --k 2 3 --out results/answer_repeat_sim.json
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from token_location import ANS, BOXED, boxed_at  # noqa: E402
from wspaudit.eval.grading import is_correct, split_thinking  # noqa: E402

ANSWER_COST = 150   # tokens to write the final answer after the thinking is closed


def norm(c: str) -> str:
    c = c.strip().strip(".$ ")
    c = re.sub(r"\\(left|right|!|,|;|displaystyle)", "", c)
    c = c.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace(" ", "")
    return c


def candidates(thinking: str):
    cs = [(m.start(), boxed_at(thinking, m.start())) for m in BOXED.finditer(thinking)]
    cs += [(m.start(), m.group(1)) for m in ANS.finditer(thinking)]
    return [(p, norm(c)) for p, c in sorted(cs) if c and norm(c)]


def simulate(path: str, ks):
    rows = [json.loads(l) for l in open(path)]
    out = {}
    for k in ks:
        acc, toks, fired, fired_correct = [], [], 0, 0
        by_pid = defaultdict(list)
        for r in rows:
            thinking, _, _ = split_thinking(r["text"])
            tt = r.get("thinking_tokens") or r["total_tokens"]
            counts, stop = defaultdict(int), None
            for pos, c in candidates(thinking):
                counts[c] += 1
                if counts[c] >= k:
                    stop = (pos, c)
                    break
            if stop is None:
                ok, n = bool(r["correct"]), r["total_tokens"]
            else:
                fired += 1
                ok = is_correct(stop[1], r["gold"])
                fired_correct += ok
                n = int(tt * stop[0] / max(1, len(thinking))) + ANSWER_COST
            by_pid[r["problem_id"]].append(ok)
            toks.append(n)
        per_problem = [sum(v) / len(v) for v in by_pid.values()]
        out[f"k{k}"] = {"accuracy": round(statistics.mean(per_problem), 4),
                        "mean_tokens": int(statistics.mean(toks)),
                        "fired_share": round(fired / len(rows), 3),
                        "acc_when_fired": round(fired_correct / max(1, fired), 3)}
    base = defaultdict(list)
    for r in rows:
        base[r["problem_id"]].append(bool(r["correct"]))
    out["no_fix"] = {"accuracy": round(statistics.mean(sum(v) / len(v) for v in base.values()), 4),
                     "mean_tokens": int(statistics.mean(r["total_tokens"] for r in rows))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--k", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--out")
    a = ap.parse_args()
    res = {Path(p).stem: simulate(p, a.k) for p in a.runs}
    for name, r in res.items():
        print(name, json.dumps(r))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
