"""One evaluation run = one model checkpoint x one decoding setting x one benchmark.

Writes one JSONL row per problem to results/<run_name>.jsonl and a summary to results/<run_name>.summary.json.

Examples (GPU pod):
  # anchor: BF16 1.5B on MATH-500
  python scripts/run_eval.py --model r1-distill-qwen-1.5b --dataset math500
  # 3-bit checkpoint (local folder), with and without Meta's marker penalty
  python scripts/run_eval.py --model r1-distill-qwen-1.5b --model-path /workspace/ckpt/r1d-1.5b-awq-w3g128 --tag awq3
  python scripts/run_eval.py --model r1-distill-qwen-1.5b --model-path /workspace/ckpt/r1d-1.5b-awq-w3g128 --tag awq3 --marker-penalty 2  # Meta sweeps 0.5-4.0
  # a weight edit served as a LoRA adapter on the quantized base
  python scripts/run_eval.py --model r1-distill-qwen-1.5b --model-path ... --lora /workspace/edits/loopdir-a2 --tag awq3-edit
  # quick check: 20 problems, 4k tokens
  python scripts/run_eval.py --model r1-distill-qwen-1.5b --dataset math500 --n 20 --max-new-tokens 4096 --tag smoke
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wspaudit.eval.backends import HFBackend, VLLMBackend, build_prompt  # noqa: E402
from wspaudit.eval.data import load_problems  # noqa: E402
from wspaudit.eval.grading import extract_answer, is_correct, split_thinking  # noqa: E402
from wspaudit.eval.penalties import build_logit_bias  # noqa: E402
from wspaudit.loops.metrics import (is_looping, marker_rate, overthinking_error,  # noqa: E402
                                    tail_compression_ratio)

PROMPT_SUFFIX = "Please reason step by step, and put your final answer within \\boxed{}."


def loop_tag(a):
    """Default detector settings keep the original labels; other settings are written into the run name."""
    if (a.loop_tcr, a.loop_rep, a.loop_min_tokens) == (0.2, 0.5, 1000):
        return ""
    return f"[t{a.loop_tcr:g}r{a.loop_rep:g}m{a.loop_min_tokens}]"


def loop_stop(gen, prompts, close, think_end, a, chunk=1024, mode="stop"):
    """Loop-triggered control. Generate in chunks; after each chunk, if a trace is still thinking and the tail
    of its thinking is looping (tail compresses below 0.2 or more than half its recent lines repeat):
      mode="stop": close the thinking and give the model up to 2048 tokens to answer;
      mode="edit": switch the LoRA edit on for the rest of that trace (it runs edit-free until then).
    """
    from wspaudit.eval.backends import Generation
    from wspaudit.loops.metrics import repeated_line_fraction, tail_compression_ratio
    n = len(prompts)
    text, toks = [""] * n, [0] * n
    stopped, switched_at = [False] * n, [None] * n
    active = list(range(n))
    while active:
        nxt = []
        on = [i for i in active if switched_at[i] is not None]
        off = [i for i in active if switched_at[i] is None]
        for group, lora in ((off, mode != "edit"), (on, True)):
            if not group:
                continue
            out = gen([prompts[i] + text[i] for i in group], min(chunk, a.max_new_tokens - min(toks[i] for i in group)),
                      use_lora=lora)
            for i, g in zip(group, out):
                text[i] += g.text
                toks[i] += g.n_tokens
                if think_end in g.text or not g.hit_cap or toks[i] >= a.max_new_tokens:
                    continue
                if switched_at[i] is None and len(text[i]) >= 4 * a.loop_min_tokens and (
                        tail_compression_ratio(text[i]) < a.loop_tcr
                        or (a.loop_rep < 1 and repeated_line_fraction(text[i]) > a.loop_rep)):
                    if mode == "stop":
                        stopped[i] = True
                        continue
                    switched_at[i] = toks[i]
                nxt.append(i)
        active = nxt
    todo = [i for i in range(n) if stopped[i]]
    ans = gen([prompts[i] + text[i] + "\n\n" + close for i in todo], 2048) if todo else []
    extra = dict(zip(todo, ans))
    res = []
    for i in range(n):
        if i in extra:
            g2 = extra[i]
            res.append(Generation(text[i] + "\n\n" + close + g2.text, toks[i] + g2.n_tokens, g2.hit_cap, 0.0))
        else:
            res.append(Generation(text[i], toks[i], think_end not in text[i] and toks[i] >= a.max_new_tokens, 0.0))
    if mode == "stop":
        print(f"[loopstop] stopped {len(todo)}/{n} traces as looping")
    else:
        sw = [t for t in switched_at if t is not None]
        print(f"[loopedit] switched the edit on in {len(sw)}/{n} traces"
              + (f" (median at {sorted(sw)[len(sw) // 2]} tokens)" if sw else ""))
    return res, switched_at


def probe_stop(be, gen, prompts, close, think_end, a, temperature, top_p):
    """Answer-consistency early stopping (in the spirit of probe-based stopping for quantized models,
    e.g. arXiv 2612.12491, simplified): generate in chunks of N tokens; after each chunk, for traces
    still thinking, close the thinking in a side branch and greedily ask for the boxed answer (<=48
    tokens). Stop a trace when two consecutive probes give the same answer; its output is the thinking
    so far + the close + that probe's answer. Probe tokens are counted in n_tokens."""
    from wspaudit.eval.backends import Generation
    from wspaudit.eval.grading import is_correct, last_boxed
    n = len(prompts)
    text = [""] * n
    toks = [0] * n
    probe_toks = [0] * n
    last = [None] * n
    done = [False] * n
    final = [None] * n
    active = list(range(n))
    while active:
        chunk = gen([prompts[i] + text[i] for i in active], a.probe_every)
        nxt = []
        for i, g in zip(active, chunk):
            text[i] += g.text
            toks[i] += g.n_tokens
            if think_end in g.text or not g.hit_cap or toks[i] >= a.max_new_tokens:
                done[i] = True        # finished on its own (or out of budget): keep as is
            else:
                nxt.append(i)
        if not nxt:
            break
        sp_prompts = [prompts[i] + text[i] + "\n\n" + close + "The final answer is $\\boxed{" for i in nxt]
        probes = be.generate(sp_prompts, 48, 0.0, 1.0, a.seed)
        active = []
        for i, pg in zip(nxt, probes):
            probe_toks[i] += pg.n_tokens
            ans = last_boxed("\\boxed{" + pg.text)
            if ans is not None and last[i] is not None and is_correct(ans, last[i]):
                final[i] = "\n\n" + close + "The final answer is $\\boxed{" + pg.text
                done[i] = True
            else:
                last[i] = ans
                active.append(i)
    out = []
    for i in range(n):
        t = text[i] + (final[i] or "")
        out.append(Generation(t, toks[i] + probe_toks[i], (final[i] is None and think_end not in text[i]
                                                           and toks[i] >= a.max_new_tokens), 0.0))
    stopped = sum(f is not None for f in final)
    print(f"[probe] stopped early by agreement: {stopped}/{n}; probe tokens {sum(probe_toks)}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="key in configs/models.yaml")
    ap.add_argument("--model-path", help="checkpoint folder (e.g. a quantized model); default: the hf_id")
    ap.add_argument("--tag", default="bf16", help="short label for the checkpoint, e.g. bf16, awq3, gptq2")
    ap.add_argument("--dataset", default="math500", choices=["math500", "gsm8k", "math_train", "aime"])
    ap.add_argument("--n", type=int, default=None, help="number of problems (default: all)")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=32768)
    ap.add_argument("--temperature", type=float, default=None, help="default: from models.yaml")
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--marker-penalty", type=float, default=0.0, help="logit penalty on overthinking markers (0 = off)")
    ap.add_argument("--repetition-penalty", type=float, default=1.0)
    ap.add_argument("--lora", help="LoRA adapter folder holding a weight edit")
    ap.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    ap.add_argument("--device", default="cuda", help="hf backend only")
    ap.add_argument("--dtype", default="auto", help="vllm: auto/bfloat16/float16 (T4: float16)")
    ap.add_argument("--no-thinking", action="store_true",
                    help="NoThinking baseline: prefill the end of thinking so the model answers directly")
    ap.add_argument("--think-budget", type=int, default=0,
                    help="budget forcing: stop thinking after N tokens, close it, then let the model answer")
    ap.add_argument("--bias-map", help="JSON {token_id: logit_bias} (e.g. RATIO token-specific penalties)")
    ap.add_argument("--probe-every", type=int, default=0,
                    help="probe-based early stop: every N thinking tokens, ask for the answer in a side branch; "
                         "stop when two consecutive probes agree")
    ap.add_argument("--lora-after", type=int, default=0,
                    help="gated edit: generate the first N tokens without the LoRA; only traces still thinking "
                         "after N tokens continue with the LoRA switched on")
    ap.add_argument("--samples", type=int, default=1,
                    help="answers sampled per problem (accuracy is then the average over samples)")
    ap.add_argument("--loop-stop", action="store_true",
                    help="adaptive stop: check the thinking every 1024 tokens; if its tail is looping, close the "
                         "thinking and let the model answer")
    ap.add_argument("--loop-tcr", type=float, default=0.2,
                    help="loop detector: tail zlib compression ratio below this counts as looping")
    ap.add_argument("--loop-rep", type=float, default=0.5,
                    help="loop detector: repeated-line fraction above this counts as looping (1 = off)")
    ap.add_argument("--loop-min-tokens", type=int, default=1000,
                    help="loop detector: never fire before this many thinking tokens")
    ap.add_argument("--loop-edit", action="store_true",
                    help="loop-triggered edit: run without the LoRA until the thinking loops, then switch it on "
                         "for the rest of that trace (needs --lora)")
    ap.add_argument("--answer-tokens", type=int, default=2048,
                    help="with --think-budget: tokens allowed for the answer after the thinking is closed")
    ap.add_argument("--gpu-mem", type=float, default=0.88, help="vllm gpu_memory_utilization (0.44 to run two jobs on one GPU)")
    ap.add_argument("--out-dir", default=str(ROOT / "results"))
    a = ap.parse_args()

    mcfg = yaml.safe_load(open(ROOT / "configs/models.yaml"))[a.model]
    model_id = a.model_path or mcfg["hf_id"]
    temperature = a.temperature if a.temperature is not None else mcfg.get("temperature", 0.6)
    top_p = a.top_p if a.top_p is not None else mcfg.get("top_p", 0.95)
    chat_kwargs = mcfg.get("chat_template_kwargs") or {}
    think_end = mcfg.get("think_end", "</think>")

    decode = "plain"
    if a.marker_penalty:
        decode = f"mp{a.marker_penalty:g}"
    if a.repetition_penalty != 1.0:
        decode += f"-rp{a.repetition_penalty:g}"
    if a.no_thinking:
        decode += "-nothink"
    if a.think_budget:
        decode += f"-bf{a.think_budget}" + (f"a{a.answer_tokens}" if a.answer_tokens != 2048 else "")
    if a.no_thinking and a.think_budget:
        sys.exit("--no-thinking and --think-budget are exclusive")
    if a.bias_map:
        if a.marker_penalty:
            sys.exit("--bias-map and --marker-penalty are exclusive")
        decode += "-" + Path(a.bias_map).parent.name if Path(a.bias_map).name == "token_bias_map.json" else "-biasmap"
    if a.probe_every:
        if a.think_budget or a.no_thinking or a.lora_after:
            sys.exit("--probe-every excludes --think-budget/--no-thinking/--lora-after")
        decode += f"-probe{a.probe_every}"
    if a.loop_edit:
        if not a.lora or a.loop_stop or a.think_budget or a.no_thinking or a.lora_after or a.probe_every:
            sys.exit("--loop-edit needs --lora and excludes the other stopping options")
        decode += "-loopedit" + loop_tag(a)
    if a.loop_stop:
        if a.think_budget or a.no_thinking or a.lora_after or a.probe_every:
            sys.exit("--loop-stop excludes the other stopping options")
        decode += "-loopstop" + loop_tag(a)
    if a.lora_after:
        if not a.lora or a.think_budget or a.no_thinking:
            sys.exit("--lora-after needs --lora and excludes --think-budget/--no-thinking")
        decode += f"-gate{a.lora_after}"
    edit = Path(a.lora).name if a.lora else "noedit"
    run_name = f"{a.dataset}_{a.model}_{a.tag}_{edit}_{decode}_s{a.seed}" + (f"k{a.samples}" if a.samples > 1 else "")
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{run_name}.jsonl"
    if out_path.exists():
        sys.exit(f"{out_path} exists; delete it or change --tag/--seed to rerun")

    problems = load_problems(a.dataset, max_problems=a.n, offset=a.offset)
    if a.samples > 1:   # repeat each problem; rows carry a "sample" index
        problems = [dict(p, sample=k) for p in problems for k in range(a.samples)]
    if a.backend == "vllm":
        be = VLLMBackend(model_id, dtype=a.dtype, max_model_len=max(a.max_new_tokens, (a.think_budget or 0) + a.answer_tokens) + 2048, lora_path=a.lora,
                         gpu_memory_utilization=a.gpu_mem)
    else:
        if a.lora or a.marker_penalty:
            sys.exit("--lora and --marker-penalty need the vllm backend")
        be = HFBackend(model_id, device=a.device, dtype="bfloat16" if a.dtype == "auto" else a.dtype)

    bias = build_logit_bias(be.tok, a.marker_penalty) if a.marker_penalty else None
    if a.bias_map:
        bias = {int(k): float(v) for k, v in json.load(open(a.bias_map)).items()}
    prompts = [build_prompt(be.templater, p["question"], PROMPT_SUFFIX, chat_kwargs) for p in problems]
    CLOSE = f"Okay, I think I have finished thinking.\n{think_end}\n\n"
    if a.no_thinking:
        prompts = [p + CLOSE for p in prompts]

    def gen(ps, max_new, use_lora=True):
        if a.backend == "vllm":
            return be.generate(ps, max_new, temperature, top_p, a.seed,
                               logit_bias=bias, repetition_penalty=a.repetition_penalty, use_lora=use_lora)
        return be.generate(ps, max_new, temperature, top_p, a.seed)

    t0 = time.time()
    if a.think_budget:
        # Budget forcing (s1-style): think for at most N tokens; if thinking has not ended, close it
        # and give the model up to 2048 tokens to write its answer.
        first = gen(prompts, a.think_budget)
        todo = [i for i, g in enumerate(first) if think_end not in g.text]
        second = gen([prompts[i] + first[i].text + "\n\n" + CLOSE for i in todo], a.answer_tokens) if todo else []
        gens = list(first)
        for i, g2 in zip(todo, second):
            g1 = first[i]
            gens[i] = type(g1)(text=g1.text + "\n\n" + CLOSE + g2.text, n_tokens=g1.n_tokens + g2.n_tokens,
                               hit_cap=g2.hit_cap, seconds=g1.seconds + g2.seconds)
    elif a.loop_stop:
        gens, _ = loop_stop(gen, prompts, CLOSE, think_end, a)
    elif a.loop_edit:
        gens, switched_at = loop_stop(gen, prompts, CLOSE, think_end, a, mode="edit")
    elif a.probe_every:
        gens = probe_stop(be, gen, prompts, CLOSE, think_end, a, temperature, top_p)
    elif a.lora_after:
        first = gen(prompts, a.lora_after, use_lora=False)
        todo = [i for i, g in enumerate(first) if think_end not in g.text and g.hit_cap]
        second = gen([prompts[i] + first[i].text for i in todo], a.max_new_tokens - a.lora_after) if todo else []
        gens = list(first)
        for i, g2 in zip(todo, second):
            g1 = first[i]
            gens[i] = type(g1)(text=g1.text + g2.text, n_tokens=g1.n_tokens + g2.n_tokens,
                               hit_cap=g2.hit_cap, seconds=g1.seconds + g2.seconds)
        print(f"[gate] {len(todo)}/{len(prompts)} traces were still thinking at {a.lora_after} tokens; "
              "the edit was switched on for those")
    else:
        gens = gen(prompts, a.max_new_tokens)
    if a.no_thinking:   # put the prefilled close back so thinking/answer splitting works
        gens = [type(g)(text=CLOSE + g.text, n_tokens=g.n_tokens, hit_cap=g.hit_cap, seconds=g.seconds) for g in gens]
    wall = time.time() - t0

    rows = []
    tmp_path = out_path.with_suffix(".partial")      # renamed only once every row is written
    with tmp_path.open("w") as f:
        for idx, (p, g) in enumerate(zip(problems, gens)):
            thinking, final, finished = split_thinking(g.text, think_end)
            pred = extract_answer(final) if finished else None   # no answer if thinking never ended
            ok = is_correct(pred, p["gold"])
            row = {
                "run": run_name, "model": a.model, "model_path": model_id, "tag": a.tag, "edit": edit,
                "decode": decode, "marker_penalty": a.marker_penalty, "repetition_penalty": a.repetition_penalty,
                "dataset": a.dataset, "problem_id": p["id"], "sample": p.get("sample", 0), "meta": p["meta"], "gold": p["gold"], "pred": pred,
                "correct": ok, "finished_thinking": finished, "hit_cap": g.hit_cap,
                "looping": is_looping(g.text, g.hit_cap), "tail_compression": round(tail_compression_ratio(g.text), 3),
                "overthinking_error": overthinking_error(thinking, ok, p["gold"]),
                "marker_rate": round(marker_rate(thinking), 2),
                "thinking_tokens": len(be.tok(thinking, add_special_tokens=False)["input_ids"]),
                "total_tokens": g.n_tokens, "max_new_tokens": a.max_new_tokens,
                "temperature": temperature, "top_p": top_p, "seed": a.seed, "text": g.text,
            }
            if a.loop_edit:
                row["edit_switched_at"] = switched_at[idx]
            rows.append(row)
            f.write(json.dumps(row) + "\n")

    tmp_path.rename(out_path)
    n = len(rows)
    acc = sum(r["correct"] for r in rows) / n
    toks = [r["total_tokens"] for r in rows]
    summary = {
        "run": run_name, "n": n, "accuracy": round(acc, 4),
        "mean_tokens": round(statistics.mean(toks), 1), "median_tokens": statistics.median(toks),
        "accuracy_per_1k_tokens": round(1000 * acc / statistics.mean(toks), 4),
        "hit_cap_rate": round(sum(r["hit_cap"] for r in rows) / n, 4),
        "finished_thinking_rate": round(sum(r["finished_thinking"] for r in rows) / n, 4),
        "loop_rate": round(sum(r["looping"] for r in rows) / n, 4),
        "overthinking_error_share_of_errors": round(
            sum(r["overthinking_error"] for r in rows) / max(1, sum(not r["correct"] for r in rows)), 4),
        "wall_seconds": round(wall, 1), "tokens_per_second": round(sum(toks) / max(wall, 1e-9), 1),
    }
    (out_dir / f"{run_name}.summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
