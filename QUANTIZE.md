# Making the quantized checkpoints (week 1)

Goal: for the anchor model (`deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`), produce BF16, 4-bit,
3-bit and 2-bit weight-only checkpoints that `scripts/run_eval.py --model-path` can load.
Meta's main setting is **AWQ 3-bit, group size 128**; add GPTQ at the same bit-widths.

## Done (2026-12-15, RTX 4090 pod, Route A, AWQ only)

- Repo `ruikangliu/Quantized-Reasoning-Models` cloned to `/workspace/qrm`; its own venv at
  `/workspace/venvs/qrm` (torch 2.5.1+cu124, transformers 4.47.1, datasets 3.3.1, numpy 2.x;
  set `HF_HUB_ENABLE_HF_TRANSFER=0`). Calibration: `mit-han-lab/pile-val-backup`, 128 x 512 tokens
  (their defaults, matching Meta's AWQ setup). Command: `python -m methods.awq.run_awq --model
  deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --w_bits B --w_groupsize 128 --w_asym
  --save_qmodel_path /workspace/ckpt/r1d-1.5b-awq-wBg128`. About 2.5 min per bit-width.
- Output is fake-quantized BF16 (3.4 GB each). Checked: at most 2^B distinct values per 128-group.
- 20-problem MATH-500 smoke (8192-token cap): w4 70%, w3 30% (65% hit cap, 40% loops),
  w2 0% (pure gibberish: plain AWQ w2g128 collapses this model; the zlib loop detector misses
  gibberish, so add a gibberish check before using 2-bit numbers).
- Meta's penalty list: 49 of 50 markers are single tokens for this tokenizer (" recheck" splits).
- Still to do: GPTQ (needs reasoning-trace calibration data), WikiText-2 perplexity.

## Route A (recommended first): the Quantized-Reasoning-Models repo

The COLM 2025 study "Quantization Hurts Reasoning?" released code for AWQ/GPTQ on the
DeepSeek-R1-Distill models: https://github.com/ruikangliu/Quantized-Reasoning-Models

1. Clone it on the pod (outside this repo) and follow its README to set up its environment
   (it uses conda, Python 3.12 and git submodules).
2. Use its scripts to quantize R1-Distill-Qwen-1.5B with AWQ and GPTQ at w4g128, w3g128 and w2g128.
3. Check what it writes out. If it saves *fake-quantized* weights (dequantized back to fp16/bf16),
   vLLM loads them like any model: that is fine for accuracy studies. Real speed is then measured
   separately with Route B at 4-bit.
4. Save each checkpoint under `/workspace/ckpt/<model>-<method>-w<bits>g128` (on the network volume).

## Route B (for real-speed measurements): llm-compressor W4A16

`vllm-project/llm-compressor` writes compressed checkpoints that vLLM serves with real low-bit
kernels. Low-bit kernels are reliably available at 4 bits; 3- and 2-bit kernel support must be
checked before relying on it. Use this route for the wall-clock experiment in week 3.

## Before running the evaluation grid

- [ ] Each checkpoint loads in vLLM and answers 5 MATH-500 problems sensibly.
- [ ] WikiText-2 perplexity of each checkpoint is in the expected range (3-bit worse than 4-bit).
- [ ] Record: tool and version, calibration data and size, bits, group size, seed.
