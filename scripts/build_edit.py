#!/usr/bin/env python
"""Build the Paper 1 weight edit: overthinking direction -> rank-1 projection LoRA.

  # 1. directions from a checkpoint's own traces (a run_eval .jsonl on math_train)
  python scripts/build_edit.py directions --model-path /workspace/ckpt/r1d-1.5b-awq-w3g128 \
      --traces results/math_train_r1-distill-qwen-1.5b_awq3-sweep_noedit_plain_s0.jsonl \
      --out /workspace/edits/dirs_awq3_marker.pt
  # 2. adapter for any checkpoint (A = u^T W uses that checkpoint's weights)
  python scripts/build_edit.py adapter --base /workspace/ckpt/r1d-1.5b-awq-w3g128 \
      --dirs /workspace/edits/dirs_awq3_marker.pt --layers 9-18 --alpha 1 \
      --out /workspace/edits/awq3_proj_L9-18_a1
  # 3. check vLLM-with-LoRA against the same edit merged into HF weights (greedy tokens)
  python scripts/build_edit.py check --base ... --dirs ... --layers 9-18 --alpha 1 --adapter ...
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from wspaudit.edits.directions import collect_directions, random_directions  # noqa: E402
from wspaudit.edits.lora import apply_in_place, make_adapter, parse_layers  # noqa: E402
from wspaudit.eval.backends import build_prompt, load_tokenizer_and_template  # noqa: E402
from wspaudit.eval.data import load_problems  # noqa: E402
from wspaudit.eval.penalties import meta_marker_token_ids  # noqa: E402

PROMPT_SUFFIX = "Please reason step by step, and put your final answer within \\boxed{}."


def load_model(path):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()


def cmd_directions(a):
    templater, tok = load_tokenizer_and_template(a.model_path)
    mcfg = yaml.safe_load(open(ROOT / "configs/models.yaml"))[a.model]
    rows_json = [json.loads(l) for t in a.traces for l in open(t)]
    ds = {r["dataset"] for r in rows_json}
    qs = {p["id"]: p["question"] for d in ds for p in load_problems(d)}
    rows = [(build_prompt(templater, qs[r["problem_id"]], PROMPT_SUFFIX, mcfg.get("chat_template_kwargs") or {}),
             r["text"]) for r in rows_json]
    ids, multi = meta_marker_token_ids(tok)
    model = load_model(a.model_path)
    res = collect_directions(model, tok, rows, ids, max_tokens=a.max_tokens, per_trace=a.per_trace, seed=a.seed,
                             shuffle_labels=a.shuffle_labels)
    res.update({"source_model": a.model_path, "traces": a.traces, "markers_skipped": multi})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(res, a.out)
    print(json.dumps({k: v for k, v in res.items() if k != "u"}, indent=1))


def cmd_random(a):
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(a.model_path)
    res = random_directions(cfg.num_hidden_layers, cfg.hidden_size, a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(res, a.out)
    print("wrote random directions", tuple(res["u"].shape), "->", a.out)


def cmd_adapter(a):
    d = torch.load(a.dirs)
    layers = parse_layers(a.layers, d["u"].shape[0])
    out = make_adapter(a.base, d, layers, a.alpha, a.out, targets=tuple(a.targets.split(",")))
    print("wrote", out, "layers", layers)


@torch.no_grad()
def cmd_check(a):
    """Greedy continuation from HF with the edit merged vs vLLM with the LoRA; prints agreement."""
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    templater, tok = load_tokenizer_and_template(a.base)
    probs = load_problems("math_train", max_problems=3, offset=500)
    prompts = [build_prompt(templater, p["question"], PROMPT_SUFFIX, {}) for p in probs]
    d = torch.load(a.dirs)
    layers = parse_layers(a.layers, d["u"].shape[0])
    model = load_model(a.base)
    apply_in_place(model, d, layers, a.alpha, targets=tuple(a.targets.split(",")))
    hf = []
    for p in prompts:
        x = tok(p, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
        y = model.generate(x, max_new_tokens=a.n, do_sample=False)
        hf.append(y[0, x.shape[1]:].tolist())
    del model
    torch.cuda.empty_cache()
    llm = LLM(model=a.base, dtype="bfloat16", enable_lora=True, max_lora_rank=8, max_model_len=4096,
              gpu_memory_utilization=0.6, seed=0)
    sp = SamplingParams(temperature=0.0, max_tokens=a.n)
    lr = LoRARequest("edit", 1, a.adapter)
    vl = [o.outputs[0].token_ids for o in llm.generate(prompts, sp, lora_request=lr)]
    base = [o.outputs[0].token_ids for o in llm.generate(prompts, sp)]
    for i, (h, v, b) in enumerate(zip(hf, vl, base)):
        agree = next((k for k, (s, t) in enumerate(zip(h, v)) if s != t), min(len(h), len(v)))
        diff_base = next((k for k, (s, t) in enumerate(zip(v, b)) if s != t), min(len(v), len(b)))
        print(f"prompt {i}: HF-merged vs vLLM-LoRA agree for {agree}/{a.n} tokens; "
              f"LoRA output departs from base at token {diff_base}")


def cmd_check_logprobs(a):
    """Teacher-forced check on a real trace: per-token logprob shift caused by the edit, computed with
    HF (edit merged into the weights) and with vLLM (edit as LoRA). If the adapter is served correctly
    the two shifts agree closely (correlation near 1), whatever small kernel differences exist."""
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from vllm.inputs import TokensPrompt
    templater, tok = load_tokenizer_and_template(a.base)
    rows = [json.loads(l) for l in open(a.trace)][: a.k]
    qs = {p["id"]: p["question"] for p in load_problems(rows[0]["dataset"])}
    seqs = []
    for r in rows:
        p = build_prompt(templater, qs[r["problem_id"]], PROMPT_SUFFIX, {})
        seqs.append(tok(p + r["text"], add_special_tokens=False)["input_ids"][: a.n])

    @torch.no_grad()
    def hf_lp(model):
        out = []
        for s in seqs:
            x = torch.tensor([s]).cuda()
            lp = torch.log_softmax(model(x).logits[0, :-1].float(), -1)
            out.append(lp.gather(1, x[0, 1:, None])[:, 0].cpu())
        return torch.cat(out)
    d = torch.load(a.dirs)
    layers = parse_layers(a.layers, d["u"].shape[0])
    model = load_model(a.base)
    hf_base = hf_lp(model)
    apply_in_place(model, d, layers, a.alpha, targets=tuple(a.targets.split(",")))
    hf_edit = hf_lp(model)
    del model
    torch.cuda.empty_cache()
    llm = LLM(model=a.base, dtype="bfloat16", enable_lora=True, max_lora_rank=8, max_model_len=a.n + 16,
              gpu_memory_utilization=0.6, seed=0)
    sp = SamplingParams(max_tokens=1, prompt_logprobs=0)
    lr = LoRARequest("edit", 1, a.adapter)

    def vl_lp(lora):
        outs = llm.generate([TokensPrompt(prompt_token_ids=s) for s in seqs], sp, lora_request=lora)
        vals = []
        for s, o in zip(seqs, outs):
            vals += [pl[t].logprob for t, pl in zip(s[1:], o.prompt_logprobs[1:])]
        return torch.tensor(vals)
    vl_base, vl_edit = vl_lp(None), vl_lp(lr)
    dh, dv = hf_edit - hf_base, vl_edit - vl_base
    corr = torch.corrcoef(torch.stack([dh, dv]))[0, 1].item()
    print(json.dumps({"tokens": len(dh), "corr_shift_hf_vs_vllm": round(corr, 4),
                      "mean_abs_shift_hf": round(dh.abs().mean().item(), 4),
                      "mean_abs_shift_vllm": round(dv.abs().mean().item(), 4),
                      "mean_abs_base_gap_hf_vs_vllm": round((hf_base - vl_base).abs().mean().item(), 4)}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("directions")
    p.add_argument("--model", default="r1-distill-qwen-1.5b")
    p.add_argument("--model-path", required=True)
    p.add_argument("--traces", nargs="+", required=True)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--per-trace", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shuffle-labels", action="store_true", help="control: random marker/other labels")
    p.add_argument("--out", required=True)
    p = sub.add_parser("random")
    p.add_argument("--model-path", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p = sub.add_parser("adapter")
    p.add_argument("--base", required=True)
    p.add_argument("--dirs", required=True)
    p.add_argument("--layers", default="all")
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--targets", default="o_proj,down_proj")
    p.add_argument("--out", required=True)
    p = sub.add_parser("check")
    p.add_argument("--base", required=True)
    p.add_argument("--dirs", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--layers", default="all")
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--targets", default="o_proj,down_proj")
    p.add_argument("--n", type=int, default=64)
    p = sub.add_parser("check-logprobs")
    p.add_argument("--base", required=True)
    p.add_argument("--dirs", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--trace", required=True, help="run_eval .jsonl whose texts are teacher-forced")
    p.add_argument("--layers", default="all")
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--targets", default="o_proj,down_proj")
    p.add_argument("--k", type=int, default=4, help="number of traces")
    p.add_argument("--n", type=int, default=1024, help="tokens per trace")
    a = ap.parse_args()
    {"directions": cmd_directions, "random": cmd_random, "adapter": cmd_adapter, "check": cmd_check,
     "check-logprobs": cmd_check_logprobs}[a.cmd](a)


if __name__ == "__main__":
    main()
