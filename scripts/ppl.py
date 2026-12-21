#!/usr/bin/env python
"""WikiText-2 (raw, test) perplexity, GPTQ-paper style: join with "\\n\\n", non-overlapping
2048-token windows, mean NLL over all predicted tokens.

  python scripts/ppl.py --name bf16 deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B \
      --name awq3 /workspace/ckpt/r1d-1.5b-awq-w3g128 --out results/ppl_wikitext2.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


@torch.no_grad()
def perplexity(path: str, text: str, seqlen: int, edit=None) -> float:
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()
    if edit:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
        from wspaudit.edits.lora import apply_in_place, parse_layers
        d = torch.load(edit[0])
        apply_in_place(model, d, parse_layers(edit[1], d["u"].shape[0]), float(edit[2]))
    ids = tok(text, return_tensors="pt").input_ids
    n = ids.shape[1] // seqlen
    nll, count = 0.0, 0
    for i in range(n):
        x = ids[:, i * seqlen:(i + 1) * seqlen].cuda()
        logits = model(x).logits[:, :-1].float()
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1),
                                                 reduction="sum")
        nll += loss.item()
        count += x.shape[1] - 1
    del model
    torch.cuda.empty_cache()
    return math.exp(nll / count)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", nargs=2, action="append", metavar=("TAG", "PATH"), required=True)
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--edit", nargs=3, metavar=("DIRS", "LAYERS", "ALPHA"),
                    help="merge the projection edit into every model before measuring")
    ap.add_argument("--text-jsonl", help="instead of WikiText: run_eval .jsonl whose correct texts are scored "
                    "(reasoning-text perplexity), first --max-traces correct rows")
    ap.add_argument("--max-traces", type=int, default=200)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.text_jsonl:
        rows = [r for r in map(json.loads, open(a.text_jsonl)) if r["correct"]][: a.max_traces]
        text = "\n\n".join(r["text"] for r in rows)
    else:
        text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    res = {}
    for tag, path in a.name:
        res[tag] = round(perplexity(path, text, a.seqlen, a.edit), 3)
        print(tag, res[tag], flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"dataset": a.text_jsonl or "wikitext-2-raw-v1/test", "seqlen": a.seqlen, "edit": a.edit,
                                       "ppl": res}, indent=2))


if __name__ == "__main__":
    main()
