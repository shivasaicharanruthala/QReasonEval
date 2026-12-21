#!/usr/bin/env python
"""Where does each fix spend (or cut) thinking? For every trace, find the first point in the thinking where
a correct intermediate answer is stated (a boxed value or "the answer is X" equal to the gold answer).
Thinking before that point is "exploration"; thinking after it is re-verification of an answer already
reached (the "repetitive reflection" of Graph-Based CoT Pruning, arXiv 2604.05643; the overthinking of
Lotfi et al.). Token counts are estimated from character share of the thinking text.

  python scripts/token_location.py results/A.jsonl results/B.jsonl --labels a b --out results/token_location.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from wspaudit.eval.grading import is_correct, split_thinking  # noqa: E402

BOXED = re.compile(r"\\boxed\{")
ANS = re.compile(r"answer is\s*:?\s*\$?([^\n$]{1,40})", re.I)


def boxed_at(s: str, i: int):
    j, depth = i + len("\\boxed{"), 1
    k = j
    while k < len(s) and depth:
        depth += {"{": 1, "}": -1}.get(s[k], 0)
        k += 1
    return s[j:k - 1] if depth == 0 else None


def first_correct_pos(thinking: str, gold: str):
    cands = [(m.start(), boxed_at(thinking, m.start())) for m in BOXED.finditer(thinking)]
    cands += [(m.start(), m.group(1).strip(" .$")) for m in ANS.finditer(thinking)]
    for pos, c in sorted(cands, key=lambda x: x[0]):
        if c and is_correct(c, gold):
            return pos
    return None


def analyze(path: str, think_end: str = "</think>"):
    n = had = 0
    before = after = think_total = 0.0
    correct_given_had = 0
    for line in open(path):
        r = json.loads(line)
        n += 1
        thinking, _, _ = split_thinking(r["text"], think_end)
        toks = r.get("thinking_tokens") or r.get("total_tokens") or 0
        think_total += toks
        pos = first_correct_pos(thinking, r["gold"]) if thinking else None
        if pos is None:
            continue
        had += 1
        frac = pos / max(1, len(thinking))
        before += frac * toks
        after += (1 - frac) * toks
        correct_given_had += int(bool(r["correct"]))
    return {"n": n, "share_with_correct_intermediate": round(had / n, 3),
            "acc_when_correct_was_reached": round(correct_given_had / max(1, had), 3),
            "mean_tokens_before_first_correct": round(before / max(1, had)),
            "mean_tokens_after_first_correct": round(after / max(1, had)),
            "share_of_all_thinking_after_first_correct": round(after / max(1, think_total), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--labels", nargs="*")
    ap.add_argument("--out")
    a = ap.parse_args()
    labels = a.labels or [Path(p).stem for p in a.runs]
    res = {lab: analyze(p) for lab, p in zip(labels, a.runs)}
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
