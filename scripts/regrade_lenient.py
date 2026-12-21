#!/usr/bin/env python
"""Re-grade finished runs under two answer-extraction rules.

strict  (ours): a trace that never closes its thinking has no answer and counts as wrong; otherwise the last
                \\boxed{} (or last number) after </think> is graded.
lenient       : grade the last \\boxed{} anywhere in the output, including inside unfinished thinking
                (what many evaluation harnesses do). Falls back to the strict answer when there is no box.

Used to reconcile our AWQ-3 1.5B MATH-500 accuracy (27.8%) with Lotfi et al. (47.0%) at the same length.

  python scripts/regrade_lenient.py results/math500_*_noedit_plain_s0.jsonl --out results/regrade_lenient.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from wspaudit.eval.grading import extract_answer, is_correct, last_boxed, split_thinking  # noqa: E402


def regrade(path: str):
    n = strict = lenient = unfinished = unfinished_lenient_ok = 0
    for line in open(path):
        r = json.loads(line)
        thinking, final, finished = split_thinking(r["text"])
        s_pred = extract_answer(final) if finished else None
        l_pred = last_boxed(r["text"]) or s_pred
        s_ok, l_ok = is_correct(s_pred, r["gold"]), is_correct(l_pred, r["gold"])
        n += 1
        strict += s_ok
        lenient += l_ok
        if not finished:
            unfinished += 1
            unfinished_lenient_ok += l_ok
    return {"n": n, "strict_acc": round(strict / n, 4), "lenient_acc": round(lenient / n, 4),
            "unfinished_share": round(unfinished / n, 4),
            "unfinished_but_lenient_correct_share": round(unfinished_lenient_ok / n, 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out")
    a = ap.parse_args()
    res = {Path(p).stem: regrade(p) for p in a.runs}
    for k, v in res.items():
        print(k, json.dumps(v))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
