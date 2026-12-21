# Results snapshot (pod kky61tf47qa3sk, 2026-12-19)

All `*.summary.json` files (123 runs) and analysis JSONs from `/workspace/wsp-audit/results`. Full per-problem
traces stay on a private Runpod network volume. Supersedes `pod_snapshot_2026-12-18/`.
Model: R1-Distill-Qwen-1.5B unless noted; temperature 0.6, top-p 0.95, 32k thinking cap.

## Multiple samples (MATH-500, 3 per problem: seed-0 run + seed-1 k=2 run), 95% bootstrap CI

| Cell | Accuracy | Mean tokens | vs reference (sign-flip test) |
|---|---|---|---|
| AWQ-3 no fix | 28.9% [26.0, 31.9] | 23.6k (63% capped) | |
| AWQ-3 8k budget | 65.4% [62.1, 68.9] | 7.1k | +36.5 vs no fix, p=0.0002 |
| AWQ-3 edit | 64.1% [60.4, 67.9] | 7.1k | -1.3 vs budget, p=0.39 |
| AWQ-3 edit + 8k | 64.9% [61.3, 68.8] | 3.3k | -0.5 vs budget, p=0.75 |
| AWQ-3 penalty (lambda=3) | 55.2% | 12.5k | -10.2 vs budget, p=0.0002 |
| BF16 no fix | 83.8% [80.9, 86.6] | 5.8k | |
| BF16 8k budget | 82.8% | 4.0k | -1.0 vs no fix, p=0.25 |
| BF16 edit | 80.7% | 3.5k | -3.1 vs no fix, p=0.003 |

## Budget curve (MATH-500, one sample): accuracy / mean tokens

| Budget | 2k | 4k | 6k | 8k | 12k | 16k | none |
|---|---|---|---|---|---|---|---|
| AWQ-3 | 63.8 / 2.6k | 65.0 / 4.3k | 64.8 / 5.8k | 66.0 / 7.2k | 53.2 / 10.0k | 39.0 / 13.0k | 27.8 / 23.9k |
| BF16 | 72.4 / 2.1k | 78.8 / 3.0k | 83.6 / 3.5k | 83.8 / 3.9k | 84.6 / 4.5k | 85.0 / 4.9k | 85.2 / 5.6k |

## AWQ-3 calibration draws (first 100 MATH-500 problems; CALIB_SEED in the qrm clone, 42 = original)

| Draw | No fix | 8k budget | Edit | Penalty |
|---|---|---|---|---|
| 42 | 32% / 22.5k | 70% / 7.0k | 69% / 6.6k | 55% / 12.9k |
| 1 | 30% / 21.9k | 69% / 7.8k | 70% / 5.6k | 60% / 10.5k |
| 2 | 55% / 15.0k | 69% / 6.4k | 68% / 5.1k | 64% / 9.5k |

Lotfi et al. (2606.00206) report 47.0% for AWQ-3 1.5B with the same settings, inside this range.

## Lenient re-grade (`regrade_lenient.json`)

Grading the last `\boxed{}` anywhere (including unfinished thinking) changes AWQ-3 no fix only from 27.8% to 28.6%;
other runs move by at most 0.8 points. Grading does not explain the gap to Lotfi et al.

## GSM8K (1,319): no fix / 8k budget / edit

AWQ-3 43.1 / 68.5 / 72.9 (edit vs budget +4.5, McNemar p=0.0005); GPTQ-3 77.6 / 78.1 / 77.3 (-0.8, p=0.54);
BF16 85.1 / 86.4 / 84.5 (-2.0, p=0.038).

## R1-Distill-Qwen-7B (first 100 MATH-500 problems)

BF16 92% / 3.6k; AWQ-3 90% / 4.6k (4% capped); AWQ-3 + 8k 87%; BF16 + 8k 93%; AWQ-2 0% (degenerate output).
