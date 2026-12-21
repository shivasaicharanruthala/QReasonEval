"""Does a continuation that gets stuck copy the prefix's loop, or loop on new text?

For prefix-switching cells whose continuation hit the cap, compare the continuation's tail (last 4000 characters)
with the prefix it was given (the first t tokens of the source trace):
  line_copy:  share of distinct non-trivial lines (>= 20 chars) of the tail that occur verbatim in the prefix
  ngram_copy: share of 64-character windows of the tail (stride 32) that occur verbatim in the prefix
  prefix_looping: the prefix's own last 4000 characters compress below 0.2 (zlib), i.e. it was already looping at t
Run separately for continuations by BF16 (Q->F) and by AWQ-3 (Q->Q) of the same AWQ-3 prefixes.

  python scripts/loop_copy.py --results results --out results/analysis/loop_copy.json
"""
import argparse
import json
import statistics
import zlib
from collections import defaultdict
from pathlib import Path

from transformers import AutoTokenizer


def ratio(s):
    b = s.encode()
    return len(zlib.compress(b)) / max(1, len(b))


def measures(prefix, cont):
    tail = cont[-4000:]
    lines = {l.strip() for l in tail.split("\n") if len(l.strip()) >= 20}
    line_copy = sum(l in prefix for l in lines) / len(lines) if lines else None
    wins = [tail[i:i + 64] for i in range(0, max(1, len(tail) - 64), 32)]
    ngram_copy = sum(w in prefix for w in wins) / len(wins) if wins else None
    return line_copy, ngram_copy, ratio(prefix[-4000:]) < 0.2, ratio(tail) < 0.2


ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results")
ap.add_argument("--tokenizer", default="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
ap.add_argument("--out", default="results/analysis/loop_copy.json")
a = ap.parse_args()
R = Path(a.results)
tok = AutoTokenizer.from_pretrained(a.tokenizer)
src = {r["problem_id"]: r for r in map(json.loads, open(R / "math500_r1-distill-qwen-1.5b_awq3_noedit_plain_s0.jsonl"))}
toks = {}
out = {}
for cont in ("bf16", "awq3"):
    agg = defaultdict(list)
    for c in map(json.loads, open(R / "prefix_switch" / f"{cont}.jsonl")):
        if c["source"] != "awq3" or c["status"] != "continued" or not c["hit_cap"]:
            continue
        pid, t = c["problem_id"], c["t"]
        if pid not in toks:
            toks[pid] = tok(src[pid]["text"], add_special_tokens=False)["input_ids"]
        prefix = tok.decode(toks[pid][:t], skip_special_tokens=False)
        agg[t].append(measures(prefix, c["cont_text"]))
    res = {}
    for t, ms in sorted(agg.items()):
        lc = [m[0] for m in ms if m[0] is not None]
        nc = [m[1] for m in ms if m[1] is not None]
        res[str(t)] = {"n_capped": len(ms),
                       "line_copy_median": round(statistics.median(lc), 3) if lc else None,
                       "line_copy_mean": round(statistics.mean(lc), 3) if lc else None,
                       "ngram_copy_median": round(statistics.median(nc), 3) if nc else None,
                       "share_mostly_copied(ngram>=0.5)": round(sum(x >= 0.5 for x in nc) / len(nc), 3) if nc else None,
                       "share_prefix_already_looping": round(sum(m[2] for m in ms) / len(ms), 3),
                       "share_tail_looping": round(sum(m[3] for m in ms) / len(ms), 3)}
    out[f"cont_{cont}"] = res
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
