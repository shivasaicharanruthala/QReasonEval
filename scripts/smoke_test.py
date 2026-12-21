"""Load a model, answer N problems, write one JSONL row per problem.

Local (UM870, CPU):   python scripts/smoke_test.py --n 5 --max-new-tokens 2048
Local (UM870, ROCm):  python scripts/smoke_test.py --device cuda --n 5
GPU (Kaggle T4):      python scripts/smoke_test.py --backend vllm --dtype float16 --n 50 --max-new-tokens 8192
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wspaudit.eval.backends import HFBackend, VLLMBackend, build_prompt  # noqa: E402
from wspaudit.eval.data import load_problems  # noqa: E402
from wspaudit.eval.grading import extract_answer, is_correct, split_thinking  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/smoke.yaml"))
    ap.add_argument("--model", help="key in configs/models.yaml (overrides config)")
    ap.add_argument("--model-path", help="local checkpoint folder, e.g. an edited model (overrides hf_id)")
    ap.add_argument("--backend", choices=["hf", "vllm"], default="hf")
    ap.add_argument("--device", default="cpu", help="hf backend: cpu or cuda (ROCm also reports as cuda)")
    ap.add_argument("--dtype", default=None, help="default: bfloat16 for hf, float16 for vllm")
    ap.add_argument("--n", type=int, help="number of problems (overrides config max_problems)")
    ap.add_argument("--max-new-tokens", type=int)
    ap.add_argument("--edit-id", default="base", help="label for the weights being evaluated")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config))
    models = yaml.safe_load(open(ROOT / "configs/models.yaml"))
    model_key = a.model or cfg["model"]
    mcfg = models[model_key]
    model_id = a.model_path or mcfg["hf_id"]
    n = a.n or cfg["max_problems"]
    max_new = a.max_new_tokens or cfg["max_new_tokens"]
    chat_kwargs = mcfg.get("chat_template_kwargs") or {}
    think_end = mcfg.get("think_end", "</think>")

    problems = load_problems(cfg["dataset"], cfg["split"], n)
    if a.backend == "hf":
        be = HFBackend(model_id, device=a.device, dtype=a.dtype or "bfloat16")
    else:
        be = VLLMBackend(model_id, dtype=a.dtype or "float16", max_model_len=max_new + 2048)

    prompts = [build_prompt(be.templater, p["question"], cfg["prompt_suffix"], chat_kwargs) for p in problems]
    gens = be.generate(prompts, max_new, cfg["temperature"], cfg["top_p"], cfg["seed"])

    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = Path(a.out or ROOT / f"results/smoke_{model_key}_{a.edit_id}_{a.backend}_{stamp}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    n_right = 0
    with out.open("w") as f:
        for p, g in zip(problems, gens):
            thinking, final, finished = split_thinking(g.text, think_end)
            pred = extract_answer(final if finished else "")  # no answer if it never stopped thinking
            ok = is_correct(pred, p["gold"])
            n_right += ok
            row = {
                "model": model_key, "model_path": model_id, "edit_id": a.edit_id, "backend": a.backend,
                "problem_id": p["id"], "gold": p["gold"], "pred": pred, "correct": ok,
                "finished_thinking": finished, "hit_cap": g.hit_cap,
                "thinking_tokens": len(be.tok(thinking, add_special_tokens=False)["input_ids"]),
                "total_tokens": g.n_tokens, "seconds": round(g.seconds, 2),
                "max_new_tokens": max_new, "temperature": cfg["temperature"], "seed": cfg["seed"],
                "text": g.text,
            }
            f.write(json.dumps(row) + "\n")
            print(f"{p['id']}: correct={ok} pred={pred} gold={p['gold']} tokens={g.n_tokens} "
                  f"cap={g.hit_cap} {g.seconds:.1f}s")

    tot_tok = sum(g.n_tokens for g in gens)
    tot_s = sum(g.seconds for g in gens)
    print(f"\naccuracy {n_right}/{len(problems)} | cap hits {sum(g.hit_cap for g in gens)} | "
          f"{tot_tok} tokens | ~{tot_tok / max(tot_s, 1e-9):.1f} tok/s | wrote {out}")


if __name__ == "__main__":
    main()
