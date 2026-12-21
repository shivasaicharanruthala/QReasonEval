#!/usr/bin/env python
"""RATIO-lite: token-specific logit penalties for quantized reasoning models (Bao et al., arXiv 2609.39801).

Faithful to RATIO's penalty step (TSPD, keyword_selection/calibration.py in github.com/steven-bao1/RATIO):
  * teacher-force fixed BF16 trajectories through BF16, AWQ and GPTQ checkpoints;
  * per position, temperature-scaled (T=0.6) log-probs and top-p (0.95) nuclei; a selected token that is
    in either nucleus is an event; a token missing from a nucleus gets log(0.001);
  * where the quantized model over-prefers it, the exact logit correction logit(p_q) - logit(p_bf16);
  * per token: median per quantizer, min over AWQ/GPTQ, divided by the median over the set, rounded to
    0.01; raw logit bias = -value.
Deviation (why "lite"): RATIO's token SELECTION (QRBA) also uses quantized rollouts on four benchmarks,
loop/error evidence and a manual contextual review. Here a token is a candidate when its decoded piece
(strip+casefold) is in RATIO's public 63-family lexicon (configs/selection/table10_lexicon.json), its mean
log-prob shift is positive under BOTH quantizers, and it has positive events in >= --min-support
trajectories for both. The selected list is written out for review.

  python scripts/ratio_lite.py --bf16 deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B \
     --awq /workspace/ckpt/r1d-1.5b-awq-w3g128 --gptq /workspace/ckpt/r1d-1.5b-gptq-w3g128 \
     --traces results/math_train_r1-distill-qwen-1.5b_bf16-sweep_noedit_plain_s0.jsonl \
     --lexicon /workspace/ratio/configs/selection/table10_lexicon.json --out /workspace/edits/ratio_lite
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from wspaudit.eval.backends import build_prompt, load_tokenizer_and_template  # noqa: E402
from wspaudit.eval.data import load_problems  # noqa: E402

PROMPT_SUFFIX = "Please reason step by step, and put your final answer within \\boxed{}."
SAT = -1e-7


def logit_of(lp: float) -> float:
    return lp - math.log(-math.expm1(lp))


@torch.no_grad()
def nucleus_logps(model, ids, start, cand, temperature, top_p, chunk=512):
    """For response positions t >= start (predicting ids[t+1]... we score next-token distributions at
    positions start-1 .. len-2), return per position a dict {cand token: logp} for cand tokens in the
    top-p nucleus."""
    x = torch.tensor([ids], device="cuda")
    logits = model(x).logits[0, start - 1: len(ids) - 1].float() / temperature
    out = []
    cand_t = torch.tensor(sorted(cand), device="cuda")
    for i in range(0, logits.shape[0], chunk):
        lp = torch.log_softmax(logits[i:i + chunk], -1)
        p = lp.exp()
        sp, si = p.sort(-1, descending=True)
        keep_sorted = (sp.cumsum(-1) - sp) < top_p              # nucleus: tokens until mass >= top_p
        keep = torch.zeros_like(keep_sorted).scatter(-1, si, keep_sorted)
        kc = keep[:, cand_t]
        lpc = lp[:, cand_t]
        for r in range(kc.shape[0]):
            idx = kc[r].nonzero().flatten()
            out.append({int(cand_t[j]): float(lpc[r, j]) for j in idx.tolist()})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bf16", required=True)
    ap.add_argument("--awq", required=True)
    ap.add_argument("--gptq", required=True)
    ap.add_argument("--traces", required=True)
    ap.add_argument("--lexicon", required=True)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--floor", type=float, default=0.001)
    ap.add_argument("--min-support", type=int, default=20)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM

    templater, tok = load_tokenizer_and_template(a.bf16)
    fam = set(json.load(open(a.lexicon))["families"])
    cand = {i for i in range(len(tok)) if tok.decode([i]).strip().casefold() in fam}
    rows = [json.loads(l) for l in open(a.traces)]
    qs = {p["id"]: p["question"] for p in load_problems(rows[0]["dataset"])}
    seqs = []
    for r in rows:
        prompt = build_prompt(templater, qs[r["problem_id"]], PROMPT_SUFFIX, {})
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        ids = tok(prompt + r["text"], add_special_tokens=False)["input_ids"][: len(p_ids) + a.max_tokens]
        seqs.append((ids, len(p_ids)))
    print(f"{len(cand)} candidate token ids from {len(fam)} lexicon families; {len(seqs)} trajectories", flush=True)

    nuc = {}
    for name, path in (("bf16", a.bf16), ("awq", a.awq), ("gptq", a.gptq)):
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()
        nuc[name] = [nucleus_logps(model, ids, s, cand, a.temperature, a.top_p) for ids, s in seqs]
        del model
        torch.cuda.empty_cache()
        print("scored", name, flush=True)

    floor = math.log(a.floor)
    stats = {q: defaultdict(lambda: {"events": 0, "shift_sum": 0.0, "pos": [], "traj": set()}) for q in ("awq", "gptq")}
    for q in ("awq", "gptq"):
        for t, (qn, fn) in enumerate(zip(nuc[q], nuc["bf16"])):
            for qmap, fmap in zip(qn, fn):
                for k in qmap.keys() | fmap.keys():
                    qlp, flp = qmap.get(k, floor), fmap.get(k, floor)
                    s = stats[q][k]
                    s["events"] += 1
                    s["shift_sum"] += qlp - flp
                    if qlp > flp and qlp < SAT and flp < SAT:
                        s["pos"].append(logit_of(qlp) - logit_of(flp))
                        s["traj"].add(t)
    selected = []
    for k in cand:
        sa, sg = stats["awq"].get(k), stats["gptq"].get(k)
        if not sa or not sg or not sa["pos"] or not sg["pos"]:
            continue
        if sa["shift_sum"] / sa["events"] <= 0 or sg["shift_sum"] / sg["events"] <= 0:
            continue
        if len(sa["traj"]) < a.min_support or len(sg["traj"]) < a.min_support:
            continue
        ma, mg = float(torch.tensor(sa["pos"]).median()), float(torch.tensor(sg["pos"]).median())
        selected.append({"token_id": k, "piece": tok.decode([k]), "median_awq": ma, "median_gptq": mg,
                         "robust": min(ma, mg), "events_awq": sa["events"], "events_gptq": sg["events"],
                         "mean_shift_awq": sa["shift_sum"] / sa["events"], "mean_shift_gptq": sg["shift_sum"] / sg["events"],
                         "support_awq": len(sa["traj"]), "support_gptq": len(sg["traj"])})
    if not selected:
        raise SystemExit("no tokens selected")
    denom = float(torch.tensor([r["robust"] for r in selected]).median())
    for r in selected:
        r["penalty"] = round(r["robust"] / denom, 2)
    selected.sort(key=lambda r: -r["penalty"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "token_bias_map.json").write_text(json.dumps({str(r["token_id"]): -r["penalty"] for r in selected}, indent=1))
    (out / "selected_tokens.json").write_text(json.dumps({"normalization_denominator": denom, "tokens": selected,
                                                         "args": vars(a)}, indent=1))
    print(f"selected {len(selected)} tokens; median robust correction {denom:.3f}")
    for r in selected[:60]:
        print(f"  {r['piece']!r:>16} penalty {r['penalty']:.2f}  shift awq {r['mean_shift_awq']:+.3f} gptq {r['mean_shift_gptq']:+.3f}"
              f"  support {r['support_awq']}/{r['support_gptq']}")


if __name__ == "__main__":
    main()
