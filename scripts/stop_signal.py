#!/usr/bin/env python
"""Mechanism test: does quantization weaken a stop signal that the healthy model already has?

Take finished traces in which a correct intermediate answer appears in the thinking. Teacher-force each
trace through several models (BF16, a quantized checkpoint, the quantized checkpoint with the edit merged
in) and measure, at every paragraph break ("\\n\\n") of the thinking:
  * p_stop: probability that the next token is </think>   (the model's own urge to stop thinking)
  * proj:   mean projection of the residual stream on the edit direction u_l over the edited layers
Positions are grouped as "before" the first correct intermediate answer, "after" it (the next 40 breaks),
and "loop" (the last 2k tokens of traces that hit the length cap).

  python scripts/stop_signal.py --traces results/math500_..._awq3_noedit_plain_s0.jsonl \\
      --model bf16=deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --model awq3=/workspace/ckpt/r1d-1.5b-awq-w3g128 \\
      --model awq3+edit=/workspace/ckpt/r1d-1.5b-awq-w3g128 --dirs /workspace/edits/dirs_awq3_marker.pt \\
      --out results/stop_signal_awq3traces.json
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from token_location import first_correct_pos  # noqa: E402
from wspaudit.edits.lora import apply_in_place, parse_layers  # noqa: E402
from wspaudit.eval.backends import build_prompt  # noqa: E402
from wspaudit.eval.data import load_problems  # noqa: E402
from wspaudit.eval.grading import split_thinking  # noqa: E402
from wspaudit.eval.penalties import build_logit_bias  # noqa: E402

SUFFIX = "Please reason step by step, and put your final answer within \\boxed{}."


def select(rows, n, max_tokens):
    """Traces with a correct intermediate answer (for before/after), plus capped traces (for loop windows)."""
    with_correct, capped = [], []
    for r in rows:
        if len(with_correct) >= n and len(capped) >= n // 2:
            break
        thinking, _, _ = split_thinking(r["text"])
        if r.get("hit_cap") and len(capped) < n // 2:
            # capped traces go to the loop window; look for a correct answer only in the first 60k chars
            if first_correct_pos(thinking[:60000], r["gold"]) is None:
                capped.append((r, thinking, None))
            continue
        if len(with_correct) < n:
            pos = first_correct_pos(thinking, r["gold"])
            if pos is not None:
                with_correct.append((r, thinking, pos))
    return with_correct, capped


@torch.no_grad()
def measure(model, tok, prompt, thinking, pos, u, layers, think_id, max_tokens, is_capped, marker_ids=None):
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    enc = tok(thinking, add_special_tokens=False, return_offsets_mapping=True)
    t_ids, offs = enc["input_ids"], enc["offset_mapping"]
    if is_capped:   # keep the last part of a looping trace (where the loop is)
        keep = max_tokens - len(p_ids)
        cut0 = max(0, len(t_ids) - keep)
        t_ids, offs = t_ids[cut0:], offs[cut0:]
        first_tok = None
    else:
        first_tok = next((k for k, (a, b) in enumerate(offs) if b > pos), len(offs))
        end = min(len(t_ids), max_tokens - len(p_ids), first_tok + 6000)
        if end - first_tok < 300:      # the correct answer comes too late to measure what follows it
            return None
        t_ids, offs = t_ids[:end], offs[:end]
    ids = torch.tensor([p_ids + t_ids], device=model.device)
    out = model.model(ids, output_hidden_states=True)   # no full-vocab logits (12k x 152k would not fit)
    hs = out.hidden_states                              # embeddings + one per layer; the last is post-norm
    proj = torch.stack([(hs[l + 1][0].float() @ u[l].to(model.device).float()) for l in layers]).mean(0)  # [T]
    P = len(p_ids)
    # every line break: R1 closes its thinking with "\n</think>", so </think> is a candidate after any newline
    breaks = [k for k in range(len(t_ids)) if "\n" in thinking[offs[k][0]:offs[k][1]]]
    if not breaks:
        return {"before": [], "after": [], "loop": []}
    pos_t = torch.tensor([P + k for k in breaks], device=model.device)
    logits = model.lm_head(out.last_hidden_state[0, pos_t]).float()
    lsm = torch.log_softmax(logits, -1)
    lp = lsm[:, think_id]
    logp = {P + k: lp[j] for j, k in enumerate(breaks)}
    # total probability that the next paragraph opens with an overthinking marker ("Wait", "Alternatively", ...)
    lm = torch.logsumexp(lsm[:, marker_ids], -1) if marker_ids is not None else lp * 0
    logm = {P + k: lm[j] for j, k in enumerate(breaks)}
    rec = {"before": [], "after": [], "loop": []}
    for k in breaks:
        g = P + k                              # logits at position g predict token g+1
        item = (logp[g].item() / math.log(10), proj[g].item(), logm[g].item() / math.log(10))
        if is_capped:
            if k >= len(t_ids) - 2000:
                rec["loop"].append(item)
        elif k < first_tok:
            rec["before"].append(item)
        elif len(rec["after"]) < 40:
            rec["after"].append(item)
    return rec


def summarize(recs):
    out = {}
    for w in ("before", "after", "loop"):
        items = [x for r in recs for x in r[w]]
        if not items:
            continue
        lps = [x[0] for x in items]
        per_trace_max = [max(x[0] for x in r[w]) for r in recs if r[w]]
        out[w] = {"n_points": len(items), "n_traces": len(per_trace_max),
                  "mean_log10_p_stop": round(statistics.mean(lps), 3),
                  "median_log10_p_stop": round(statistics.median(lps), 3),
                  "mean_max_log10_p_stop_per_trace": round(statistics.mean(per_trace_max), 3),
                  "share_traces_max_p_stop_over_0.01": round(sum(m > -2 for m in per_trace_max) / len(per_trace_max), 3),
                  "share_traces_max_p_stop_over_0.1": round(sum(m > -1 for m in per_trace_max) / len(per_trace_max), 3),
                  "mean_proj": round(statistics.mean(x[1] for x in items), 3),
                  "mean_log10_p_marker": round(statistics.mean(x[2] for x in items), 3),
                  "mean_p_marker": round(statistics.mean(10 ** x[2] for x in items), 4)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True, help="results jsonl whose traces are teacher-forced")
    ap.add_argument("--dataset", default="math500")
    ap.add_argument("--model", action="append", required=True,
                    help="label=path; a label ending in +edit gets the edit merged in")
    ap.add_argument("--dirs", required=True, help="directions .pt used for the edit and the projection")
    ap.add_argument("--layers", default="14-26")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--max-tokens", type=int, default=12000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    rows = [json.loads(l) for l in open(a.traces)]
    questions = {p["id"]: p["question"] for p in load_problems(a.dataset)}
    dirs = torch.load(a.dirs, map_location="cpu")
    u = dirs["u"]
    first = a.model[0].split("=", 1)[1]
    tok = AutoTokenizer.from_pretrained(first)
    think_id = tok.convert_tokens_to_ids("</think>")
    marker_ids = torch.tensor(sorted(int(k) for k in build_logit_bias(tok, 1.0)))
    with_correct, capped = select(rows, a.n, a.max_tokens)
    print(f"{len(with_correct)} traces with a correct intermediate answer, {len(capped)} capped traces")

    results = {}
    for spec in a.model:
        label, path = spec.split("=", 1)
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16,
                                                     attn_implementation="sdpa").to(a.device).eval()
        layers = parse_layers(a.layers, model.config.num_hidden_layers)
        if label.endswith("+edit"):
            apply_in_place(model, dirs, layers, a.alpha)
        recs_c, recs_l = [], []
        for r, thinking, pos in with_correct + capped:
            prompt = build_prompt(tok, questions[r["problem_id"]], SUFFIX, {})
            rec = measure(model, tok, prompt, thinking, pos, u, layers, think_id, a.max_tokens, pos is None,
                          marker_ids.to(a.device))
            if rec is None:
                continue
            (recs_l if pos is None else recs_c).append(rec)
        results[label] = summarize(recs_c + recs_l)
        results[label]["n_traces_used"] = {"with_correct": len(recs_c), "capped": len(recs_l)}
        print(label, json.dumps(results[label]))
        del model
        torch.cuda.empty_cache()
    Path(a.out).write_text(json.dumps({"traces": a.traces, "results": results}, indent=2))


if __name__ == "__main__":
    main()
