"""Counterfactual reasoning-history repair: what in a long AWQ-3 history keeps BF16 from recovering?

Take the AWQ-3 prefixes from the prefix-switching run (AWQ-3 trace cut at t tokens, still thinking at t), build
controlled variants of each prefix, and let BF16 continue every variant with the same continuation budget.
Variants (sentence level; a "sentence" ends at . ! ? or a line break, delimiters kept):
  original      unmodified prefix (re-joined from its pieces, identical text)
  dedup         later repeats of an already-seen sentence removed (normalized: lower case, spaces collapsed)
  rand_dedup    random sentences removed until as many characters are gone as in dedup (length control)
  recheck       re-checking / hedging sentences removed (start with a hedge phrase or contain a verify phrase)
  rand_recheck  random removal matched to recheck's characters (length control)
  compressed    only sentences that state a result (contain "=", \\boxed, "answer", or "therefore"/"thus")
  bf16_clean    the BF16 trace's first t tokens (only where the BF16 trace was still thinking at t)
One continuation per cell, BF16, seed 1, --cont-budget new tokens for every variant.

  python scripts/history_repair.py --points 4096,8192 --out-dir results/history_repair
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from wspaudit.eval.backends import VLLMBackend, build_prompt  # noqa: E402
from wspaudit.eval.data import load_problems  # noqa: E402
from wspaudit.eval.grading import extract_answer, is_correct, split_thinking  # noqa: E402

PROMPT_SUFFIX = "Please reason step by step, and put your final answer within \\boxed{}."
HEDGE_START = ("Wait", "Hmm", "Alternatively", "Hold on", "Actually", "But wait", "Let me double-check",
               "Let me check", "Let me verify", "Let me make sure", "Let me think again", "Let me re",
               "Maybe I", "Perhaps I", "Is that right", "Did I", "Or maybe", "Or perhaps", "No,", "Oh,")
VERIFY_IN = ("double-check", "double check", "verify", "re-check", "recheck", "make sure", "did I make a mistake")
RESULT_RE = re.compile(r"=|\\boxed|answer|[Tt]herefore|[Tt]hus")
SPLIT_RE = re.compile(r"((?<=[.!?])\s+|\n+)")


def pieces(text):
    parts = SPLIT_RE.split(text)
    out = []  # (sentence, delimiter)
    for i in range(0, len(parts), 2):
        out.append((parts[i], parts[i + 1] if i + 1 < len(parts) else ""))
    return out


def join(ps):
    return "".join(s + d for s, d in ps)


def norm(s):
    return " ".join(s.lower().split())


def is_hedge(s):
    t = s.strip()
    return t.startswith(HEDGE_START) or any(v in t for v in VERIFY_IN)


def rand_remove(ps, chars, rng):
    idx = [i for i, (s, _) in enumerate(ps) if s.strip()]
    rng.shuffle(idx)
    drop, gone = set(), 0
    for i in idx:
        if gone >= chars:
            break
        drop.add(i)
        gone += len(ps[i][0]) + len(ps[i][1])
    return [p for i, p in enumerate(ps) if i not in drop]


def variants(prefix, rng):
    ps = pieces(prefix)
    seen, dd = set(), []
    for s, d in ps:
        k = norm(s)
        if k and k in seen and len(k) > 10:
            continue
        seen.add(k)
        dd.append((s, d))
    rc = [(s, d) for s, d in ps if not is_hedge(s)]
    cp = [(s, d) for s, d in ps if RESULT_RE.search(s)]
    full = len(join(ps))
    return {
        "original": join(ps),
        "dedup": join(dd),
        "rand_dedup": join(rand_remove(ps, full - len(join(dd)), rng)),
        "recheck": join(rc),
        "rand_recheck": join(rand_remove(ps, full - len(join(rc)), rng)),
        "compressed": join(cp),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="r1-distill-qwen-1.5b")
    ap.add_argument("--cont-path", default="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
    ap.add_argument("--prefix-run", default=str(ROOT / "results/prefix_switch/bf16.jsonl"),
                    help="prefix-switching cells (gives which problems were still thinking at t)")
    ap.add_argument("--awq-src", default=str(ROOT / "results/math500_r1-distill-qwen-1.5b_awq3_noedit_plain_s0.jsonl"))
    ap.add_argument("--bf16-src", default=str(ROOT / "results/math500_r1-distill-qwen-1.5b_bf16_noedit_plain_s0.jsonl"))
    ap.add_argument("--prefix-source", default="awq3", choices=["awq3", "bf16"],
                    help="whose histories to repair: AWQ-3 traces (default) or BF16 traces (control)")
    ap.add_argument("--tag", default="bf16_cont", help="output name: results/history_repair/<tag>.jsonl")
    ap.add_argument("--points", default="4096,8192")
    ap.add_argument("--cont-budget", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--gpu-mem", type=float, default=0.88)
    ap.add_argument("--out-dir", default=str(ROOT / "results/history_repair"))
    a = ap.parse_args()

    mcfg = yaml.safe_load(open(ROOT / "configs/models.yaml"))[a.model]
    think_end = mcfg.get("think_end", "</think>")
    points = [int(x) for x in a.points.split(",")]
    awq = {r["problem_id"]: r for r in map(json.loads, open(a.awq_src)) if r.get("sample", 0) == 0}
    bf = {r["problem_id"]: r for r in map(json.loads, open(a.bf16_src)) if r.get("sample", 0) == 0}
    cells_src = [c for c in map(json.loads, open(a.prefix_run))
                 if c["source"] == a.prefix_source and c["status"] == "continued" and c["t"] in points]
    qs = {p["id"]: p for p in load_problems("math500")}
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{a.tag}.jsonl"
    if out_path.exists():
        sys.exit(f"{out_path} exists")

    be = VLLMBackend(a.cont_path, dtype="bfloat16", max_model_len=max(points) + a.cont_budget + 2048,
                     gpu_memory_utilization=a.gpu_mem)
    tok = be.tok
    rng = random.Random(0)
    cells, prompts = [], []
    for c in sorted(cells_src, key=lambda c: (c["t"], c["problem_id"])):
        pid, t = c["problem_id"], c["t"]
        base = build_prompt(be.templater, qs[pid]["question"], PROMPT_SUFFIX, mcfg.get("chat_template_kwargs") or {})
        src_text = (awq if a.prefix_source == "awq3" else bf)[pid]["text"]
        prefix = tok.decode(tok(src_text, add_special_tokens=False)["input_ids"][:t], skip_special_tokens=False)
        vs = variants(prefix, rng)
        if a.prefix_source == "awq3":
            btoks = tok(bf[pid]["text"], add_special_tokens=False)["input_ids"]
            bpre = tok.decode(btoks[:t], skip_special_tokens=False)
            if len(btoks) > t and think_end not in bpre:
                vs["bf16_clean"] = bpre
        for name, text in vs.items():
            cells.append({"t": t, "problem_id": pid, "variant": name, "gold": qs[pid]["gold"],
                          "prefix_chars": len(text), "prefix_tokens": len(tok(text, add_special_tokens=False)["input_ids"]),
                          "orig_chars": len(vs["original"])})
            prompts.append(base + text)
    print(f"[history_repair] {len(cells)} continuations "
          f"({len({(c['t'], c['problem_id']) for c in cells})} prefixes)", flush=True)
    t0 = time.time()
    gens = be.generate(prompts, a.cont_budget, mcfg.get("temperature", 0.6), mcfg.get("top_p", 0.95), a.seed)
    with out_path.open("w") as f:
        for c, p, g in zip(cells, prompts, gens):
            prefix_text = p[len(p) - c["prefix_chars"]:] if c["prefix_chars"] else ""
            thinking, final, finished = split_thinking(prefix_text + g.text, think_end)
            pred = extract_answer(final) if finished else None
            c.update(pred=pred, correct=is_correct(pred, c["gold"]), finished_thinking=finished, hit_cap=g.hit_cap,
                     cont_tokens=g.n_tokens)
            f.write(json.dumps(c) + "\n")
    summ = defaultdict(dict)
    for t in points:
        for v in ["original", "dedup", "rand_dedup", "recheck", "rand_recheck", "compressed", "bf16_clean"]:
            cs = [c for c in cells if c["t"] == t and c["variant"] == v]
            if cs:
                summ[str(t)][v] = {"n": len(cs), "accuracy": round(sum(c["correct"] for c in cs) / len(cs), 4),
                                   "hit_cap": round(sum(c["hit_cap"] for c in cs) / len(cs), 4),
                                   "kept_chars_share": round(sum(c["prefix_chars"] / max(1, c["orig_chars"]) for c in cs) / len(cs), 3)}
    summary = {"cont": a.cont_path, "prefix_source": a.prefix_source, "cont_budget": a.cont_budget, "seed": a.seed, "points": points,
               "wall_seconds": round(time.time() - t0, 1), "by_t": summ}
    (out_dir / f"{a.tag}.summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
