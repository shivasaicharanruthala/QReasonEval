#!/usr/bin/env python
"""Rule-based error taxonomy for wrong answers, plus example excerpts.

Each wrong answer gets exactly one label:
  runaway_after_correct   thinking never closed (hit the length cap) after a correct intermediate answer appeared
  runaway_no_correct      thinking never closed, no correct intermediate answer anywhere
  abandoned_correct       thinking closed, a correct intermediate answer appeared, the final answer is wrong
  wrong_path              thinking closed, no correct intermediate answer, final answer present but wrong
  no_final_answer         thinking closed but no answer could be extracted after </think>
  answer_cut              a forced close (budget) whose answer section hit its 2,048-token answer cap
  answer_loop             thinking closed on its own, then the answer section ran to the length cap (it loops there)
"Correct intermediate answer" = a \\boxed{} or "answer is X" inside the thinking that grades as correct.

  python scripts/error_analysis.py --runs label=path.jsonl ... --out results/analysis/error_taxonomy --examples 3
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from token_location import first_correct_pos  # noqa: E402
from wspaudit.eval.grading import extract_answer, split_thinking  # noqa: E402

FORCED = "I think I have finished thinking"


def label(r):
    if r["correct"]:
        return None, None
    thinking, final, closed = split_thinking(r["text"])
    pos = first_correct_pos(thinking[:200000], r["gold"])
    forced = FORCED in r["text"]
    if not closed:
        return ("runaway_after_correct" if pos is not None else "runaway_no_correct"), pos
    if forced and r.get("hit_cap"):
        return "answer_cut", pos
    if r.get("hit_cap") or r["total_tokens"] >= 32000:
        return "answer_loop", pos
    if extract_answer(final) is None:
        return "no_final_answer", pos
    return ("abandoned_correct" if pos is not None else "wrong_path"), pos


def work(args):
    lab, path = args
    rows = [json.loads(l) for l in open(path)]
    out = []
    for r in rows:
        k, pos = label(r)
        out.append({"problem_id": r["problem_id"], "correct": bool(r["correct"]), "label": k, "first_correct_char": pos,
                    "tokens": r["total_tokens"], "level": (r.get("meta") or {}).get("level")})
    return lab, out


def excerpt(text, pos, width=500):
    if pos is None:
        return text[:width].strip() + "\n[...]\n" + text[-width:].strip()
    a = max(0, pos - width // 2)
    return "[...] " + text[a:pos + width // 2].strip() + "\n[...]\n" + text[-width:].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="label=path.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--examples", type=int, default=2)
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    jobs = [tuple(s.split("=", 1)) for s in a.runs]
    with Pool(a.procs) as pool:
        res = dict(pool.map(work, jobs))
    table = {}
    for lab, rows in res.items():
        n = len(rows)
        errs = [r for r in rows if not r["correct"]]
        c = Counter(r["label"] for r in errs)
        table[lab] = {"n": n, "errors": len(errs), "accuracy": round(1 - len(errs) / n, 4),
                      "share_of_errors": {k: round(v / max(1, len(errs)), 3) for k, v in c.most_common()},
                      "count": dict(c.most_common())}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps({"taxonomy": table, "per_problem": res}, indent=1))
    cats = ["runaway_after_correct", "runaway_no_correct", "answer_loop", "abandoned_correct", "wrong_path",
            "no_final_answer", "answer_cut"]
    md = ["# Error taxonomy (share of wrong answers)", "",
          "| Run | Acc. | Errors | " + " | ".join(cats) + " |", "|---|---|---|" + "---|" * len(cats)]
    for lab, t in table.items():
        md.append(f"| {lab} | {100 * t['accuracy']:.1f}% | {t['errors']} | " +
                  " | ".join(f"{100 * t['share_of_errors'].get(k, 0):.0f}%" for k in cats) + " |")
    # examples: for the first run, a few traces per category
    rng = random.Random(0)
    first_lab, first_path = jobs[0]
    texts = {json.loads(l)["problem_id"]: json.loads(l) for l in open(first_path)}
    md += ["", f"## Example excerpts ({first_lab})", ""]
    for k in cats:
        pool_ = [r for r in res[first_lab] if r["label"] == k]
        for r in rng.sample(pool_, min(a.examples, len(pool_))):
            t = texts[r["problem_id"]]
            md += [f"### {k}: {r['problem_id']} (gold {t['gold']}, {r['tokens']} tokens)", "", "```",
                   excerpt(t["text"], r["first_correct_char"]), "```", ""]
    out.with_suffix(".md").write_text("\n".join(md) + "\n")
    print("\n".join(md[:4 + len(table)]))


if __name__ == "__main__":
    main()
