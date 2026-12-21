#!/usr/bin/env python
"""Calibrate the loop detector used by --loop-stop / --loop-edit on fitting-split traces only (MATH train).

Positives: traces that ran to the 32k cap without closing their thinking (runaway loops).
Negatives: traces that closed their thinking on their own (whatever their correctness).
The detector is replayed every ~1024 tokens (4096 characters) on the growing thinking text, exactly as in
run_eval.loop_stop. For each setting we report the false-alarm rate (negatives flagged before they ended),
the hit rate on positives, and the median token at which positives are flagged.

  python scripts/calibrate_loop.py results/math_train_*.jsonl --out results/loop_calibration.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from wspaudit.eval.grading import split_thinking  # noqa: E402
from wspaudit.loops.metrics import repeated_line_fraction, tail_compression_ratio  # noqa: E402

CHUNK_CHARS = 4096


def first_fire(thinking: str, tcr: float, rep: float, min_chars: int):
    for end in range(CHUNK_CHARS, len(thinking) + 1, CHUNK_CHARS):
        if end < min_chars:
            continue
        t = thinking[:end]
        if tail_compression_ratio(t) < tcr or (rep < 1 and repeated_line_fraction(t) > rep):
            return end
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--max-per-class", type=int, default=400)
    ap.add_argument("--out")
    a = ap.parse_args()
    pos, neg = [], []
    for p in a.runs:
        for line in open(p):
            r = json.loads(line)
            thinking, _, closed = split_thinking(r["text"])
            if closed and len(neg) < a.max_per_class:
                neg.append(thinking)
            elif not closed and r.get("hit_cap") and len(pos) < a.max_per_class:
                pos.append(thinking)
    print(f"{len(pos)} runaway traces, {len(neg)} traces that ended on their own")
    res = []
    for tcr, rep, min_chars in itertools.product([0.2, 0.15, 0.12, 0.1, 0.08], [0.5, 0.7, 0.9, 1.0],
                                                 [4000, 16000, 32000, 48000]):
        fp = sum(first_fire(t, tcr, rep, min_chars) is not None for t in neg) / len(neg)
        fires = [first_fire(t, tcr, rep, min_chars) for t in pos]
        hits = [f for f in fires if f is not None]
        res.append({"tcr": tcr, "rep": rep, "min_tokens": min_chars // 4, "false_alarm": round(fp, 4),
                    "hit_rate": round(len(hits) / len(pos), 4),
                    "median_fire_token": int(statistics.median(hits) / 4) if hits else None})
    res.sort(key=lambda x: (x["false_alarm"] > 0.01, -x["hit_rate"], x["median_fire_token"] or 1e9))
    for r in res[:12]:
        print(r)
    cur = next(r for r in res if r["tcr"] == 0.2 and r["rep"] == 0.5 and r["min_tokens"] == 1000)
    print("current setting:", cur)
    if a.out:
        Path(a.out).write_text(json.dumps({"n_pos": len(pos), "n_neg": len(neg), "grid": res}, indent=1))


if __name__ == "__main__":
    main()
