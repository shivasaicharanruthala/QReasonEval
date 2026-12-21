"""Cross-precision prefix switching (recoverability).

Take existing full-length traces from a source model (e.g. AWQ-3 and BF16, 32k thinking cap), cut each trace
after t tokens, and let a continuation model finish it from that text. The continuation model re-reads the
prefix (its KV cache is recomputed), so only the text history carries over, not the source's internal state.
Continuations use a different sampling seed from the source run, so source == continuation model is a fresh
resample from the same prefix (the "no switch" baseline).

The total generation cap is the same as the source run's: prefix t + continuation <= --cap tokens.
A source trace that already closed its thinking before t is not continued; it is recorded with
status "finished_before_t" and its original grade.

One process = one continuation model, all (source, t, problem) cells:
  python scripts/prefix_switch.py --cont-path /workspace/ckpt/r1d-1.5b-awq-w3g128 --cont-tag awq3 \
      --source awq3=results/math500_..._awq3_noedit_plain_s0.jsonl --source bf16=results/..._bf16_noedit_plain_s0.jsonl
Writes results/prefix_switch/<cont-tag>.jsonl (one row per cell) and <cont-tag>.summary.json.
"""
from __future__ import annotations

import argparse
import json
import random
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


def stratified_ids(rows, n, seed):
    """n problem ids, stratified by MATH level (proportional allocation, largest remainders)."""
    by = defaultdict(list)
    for r in rows:
        by[str(r["meta"].get("level"))].append(r["problem_id"])
    total = sum(len(v) for v in by.values())
    rng = random.Random(seed)
    quota = {k: n * len(v) / total for k, v in by.items()}
    take = {k: int(q) for k, q in quota.items()}
    for k in sorted(quota, key=lambda k: quota[k] - take[k], reverse=True)[: n - sum(take.values())]:
        take[k] += 1
    ids = []
    for k in sorted(by):
        v = sorted(by[k])
        rng.shuffle(v)
        ids += v[: take[k]]
    return sorted(ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="r1-distill-qwen-1.5b")
    ap.add_argument("--cont-path", required=True, help="checkpoint that writes the continuation")
    ap.add_argument("--cont-tag", required=True)
    ap.add_argument("--source", action="append", required=True, help="tag=path.jsonl (a sample-0 run, 32k cap)")
    ap.add_argument("--points", default="256,1024,2048,4096,8192")
    ap.add_argument("--n-problems", type=int, default=150)
    ap.add_argument("--select-seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1, help="sampling seed for continuations (sources used 0)")
    ap.add_argument("--cap", type=int, default=32768)
    ap.add_argument("--gpu-mem", type=float, default=0.88)
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "prefix_switch"))
    a = ap.parse_args()

    mcfg = yaml.safe_load(open(ROOT / "configs/models.yaml"))[a.model]
    think_end = mcfg.get("think_end", "</think>")
    temperature, top_p = mcfg.get("temperature", 0.6), mcfg.get("top_p", 0.95)
    points = [int(x) for x in a.points.split(",")]

    sources = {}
    for s in a.source:
        tag, path = s.split("=", 1)
        rows = [json.loads(l) for l in open(path)]
        sources[tag] = {r["problem_id"]: r for r in rows if r.get("sample", 0) == 0}
    first = next(iter(sources.values()))
    ids = stratified_ids(list(first.values()), a.n_problems, a.select_seed)
    ids = [i for i in ids if all(i in src for src in sources.values())]
    questions = {p["id"]: p for p in load_problems("math500")}

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{a.cont_tag}.jsonl"
    if out_path.exists():
        sys.exit(f"{out_path} exists")

    be = VLLMBackend(a.cont_path, dtype="bfloat16", max_model_len=a.cap + 2048, gpu_memory_utilization=a.gpu_mem)
    tok = be.tok

    cells, prompts, max_new = [], [], []
    for stag, src in sources.items():
        for pid in ids:
            r = src[pid]
            q = questions[pid]
            base = build_prompt(be.templater, q["question"], PROMPT_SUFFIX, mcfg.get("chat_template_kwargs") or {})
            toks = tok(r["text"], add_special_tokens=False)["input_ids"]
            for t in points:
                prefix_ids = toks[:t]
                prefix = tok.decode(prefix_ids, skip_special_tokens=False)
                cell = {"source": stag, "cont": a.cont_tag, "t": t, "problem_id": pid, "level": q["meta"].get("level"),
                        "gold": q["gold"], "source_correct": r["correct"], "source_tokens": r["total_tokens"]}
                if think_end in prefix or len(toks) <= t:
                    cell.update(status="finished_before_t", correct=r["correct"], cont_tokens=0, hit_cap=False)
                    cells.append(cell)
                    continue
                cell["status"] = "continued"
                cells.append(cell)
                prompts.append((len(cells) - 1, base + prefix, prefix))
                max_new.append(a.cap - len(prefix_ids))
    print(f"[prefix_switch] {len(ids)} problems, {len(cells)} cells, {len(prompts)} continuations")

    t0 = time.time()
    # vLLM takes one max_tokens per call: group continuations by their remaining budget.
    groups = defaultdict(list)
    for (ci, p, prefix), m in zip(prompts, max_new):
        groups[m].append((ci, p, prefix))
    for m, items in sorted(groups.items()):
        gens = be.generate([p for _, p, _ in items], m, temperature, top_p, a.seed)
        for (ci, _, prefix), g in zip(items, gens):
            full = prefix + g.text
            thinking, final, finished = split_thinking(full, think_end)
            pred = extract_answer(final) if finished else None
            cells[ci].update(pred=pred, correct=is_correct(pred, cells[ci]["gold"]), finished_thinking=finished,
                             hit_cap=g.hit_cap, cont_tokens=g.n_tokens, cont_text=g.text)
    wall = time.time() - t0

    with out_path.open("w") as f:
        for c in cells:
            f.write(json.dumps(c) + "\n")
    summ = defaultdict(dict)
    for stag in sources:
        for t in points:
            cs = [c for c in cells if c["source"] == stag and c["t"] == t]
            cont = [c for c in cs if c["status"] == "continued"]
            summ[stag][str(t)] = {
                "n": len(cs), "n_continued": len(cont),
                "accuracy_all": round(sum(c["correct"] for c in cs) / max(1, len(cs)), 4),
                "accuracy_continued": round(sum(c["correct"] for c in cont) / max(1, len(cont)), 4),
                "hit_cap_continued": round(sum(c["hit_cap"] for c in cont) / max(1, len(cont)), 4),
                "mean_cont_tokens": round(sum(c["cont_tokens"] for c in cont) / max(1, len(cont)), 1)}
    summary = {"cont": a.cont_tag, "cont_path": a.cont_path, "problems": len(ids), "points": points,
               "seed": a.seed, "cap": a.cap, "wall_seconds": round(wall, 1), "by_source": summ}
    (out_dir / f"{a.cont_tag}.summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
