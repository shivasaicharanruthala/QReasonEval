# Results snapshot (pod 5g8beno70p3agx, 2026-12-18)

All `*.summary.json` files (one per run: accuracy, tokens, cap/loop rates) and the analysis JSONs, copied
from `/workspace/wsp-audit/results` before the pod was deleted. The full per-problem traces (`*.jsonl`,
~770 MB) stay on a private Runpod network volume at `/workspace/wsp-audit/results`.

Analysis files: `stop_signal*_{awq3,bf16}traces.json` (stop / re-check probability on identical text),
`loop_calibration.json`, `answer_repeat_sim.json`, `token_location.json`, `ppl_wikitext2*.json`,
`lambda_choice.json`, `cmp_*.json` (paired comparisons on MATH-500).

## Headline numbers

MATH-500, R1-Distill-Qwen-1.5B (accuracy / mean tokens): AWQ-3 no fix 27.8% / 23.9k; 8k budget 66.0% / 7.2k;
edit 64.8% / 7.4k; edit + 8k 67.0% / 3.2k; penalty λ=3 53.4%; RATIO-lite 43.2%; probe stop 57.8%;
loop-stop 54.6% (naive) / 41.0% (calibrated); loop-triggered edit 25.8%. BF16 85.2% / 5.6k.

AIME 24+25 (60 problems x 4 samples): BF16 none 28.3%, 8k 22.5%, 16k 24.6%; AWQ-3 none 3.8%, 8k 10.0%,
16k 5.4%, penalty 5.0%, edit+8k 5.0%; GPTQ-3 none 10.0%, 8k 13.8%; loop-stop BF16 8.8% / 12.9% (calibrated).

GSM8K (1,319): AWQ-3 none 43.1% / 17.1k (43% capped), edit 72.9% / 1.7k; GPTQ-3 77.6% -> 77.3% (edit);
BF16 85.1% -> 84.5% (edit).

R1-Distill-Qwen-7B, first 100 MATH-500 problems: BF16 92% / 3.6k; AWQ-3 90% / 4.6k (4% capped);
AWQ-3 + 8k 87%; BF16 + 8k 93%; AWQ-2 0% (degenerate output: one word repeated to the cap).
