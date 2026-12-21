#!/usr/bin/env python
"""Generate self-produced reasoning traces for GPTQ calibration (as Meta / Quantized-Reasoning-Models do).

Writes a JSON array of {full_prompt, generated_text: [text]} in the layout the Quantized-Reasoning-Models
GPTQ loader reads: <qrm>/datasets/gen_data/<model basename>/NuminaMath-1.5.jsonl

  python scripts/gen_calib.py --model r1-distill-qwen-1.5b --n 256 \
      --out /workspace/qrm/datasets/gen_data/DeepSeek-R1-Distill-Qwen-1.5B/NuminaMath-1.5.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import yaml
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from wspaudit.eval.backends import VLLMBackend, build_prompt  # noqa: E402

PROMPT_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="r1-distill-qwen-1.5b")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--max-new-tokens", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-mem", type=float, default=0.88)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    mcfg = yaml.safe_load(open(ROOT / "configs/models.yaml"))[a.model]
    ds = load_dataset("AI-MO/NuminaMath-1.5", split="train")
    rng = random.Random(a.seed)
    idx = rng.sample(range(len(ds)), a.n * 3)
    problems = [ds[i]["problem"] for i in idx if ds[i]["problem"] and len(ds[i]["problem"]) < 2000][: a.n]

    be = VLLMBackend(mcfg["hf_id"], dtype="bfloat16", max_model_len=a.max_new_tokens + 2048,
                     gpu_memory_utilization=a.gpu_mem)
    prompts = [build_prompt(be.templater, q, PROMPT_SUFFIX, mcfg.get("chat_template_kwargs") or {})
               for q in problems]
    gens = be.generate(prompts, a.max_new_tokens, mcfg.get("temperature", 0.6), mcfg.get("top_p", 0.95), a.seed)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Despite the .jsonl name, the Quantized-Reasoning-Models loader calls json.load on the
    # whole file, so write one JSON array.
    rows = [{"full_prompt": p, "generated_text": [g.text]} for p, g in zip(prompts, gens)]
    out.write_text(json.dumps(rows))
    tot = sum(g.n_tokens for g in gens)
    print(f"wrote {len(gens)} traces, {tot} generated tokens -> {out}")


if __name__ == "__main__":
    main()
