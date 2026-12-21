# Holm-Bonferroni correction over the main comparisons (34 tests, alpha = 0.05)

| Benchmark | Model | Comparison | Diff (pts) | p | p (Holm) | Holm sig. | Test |
|---|---|---|---|---|---|---|---|
| MATH-500 | AWQ-3 | penalty vs no fix | +25.6 | <1e-6 | <2.5e-4 | yes | McNemar |
| MATH-500 | AWQ-3 | edit vs no fix | +37.0 | <1e-6 | <2.5e-4 | yes | McNemar |
| MATH-500 | AWQ-3 | penalty vs edit | -11.4 | <1e-6 | <2.5e-4 | yes | McNemar |
| MATH-500 | AWQ-3 | NoThinking vs edit | -10.8 | <2.5e-4 | <2.5e-4 | yes | McNemar |
| MATH-500 | AWQ-3 | 3k budget vs edit | -1.0 | 0.6879 | 1.0000 | no | McNemar |
| MATH-500 | AWQ-3 | edit vs 8k budget | -1.2 | 0.6338 | 1.0000 | no | McNemar |
| MATH-500 | AWQ-3 | 8k budget vs edit + 8k | -1.0 | 0.6937 | 1.0000 | no | McNemar |
| MATH-500 | AWQ-3 | gated edit vs 8k budget | -23.2 | <1e-6 | <2.5e-4 | yes | McNemar |
| MATH-500 | BF16 | edit vs no fix | -4.0 | 0.0135 | 0.3372 | lost | McNemar |
| MATH-500 | GPTQ-3 | penalty vs no fix | -3.8 | 0.0422 | 0.8433 | lost | McNemar |
| MATH-500 | GPTQ-3 | edit vs no fix | -3.4 | 0.0857 | 1.0000 | no | McNemar |
| MATH-500 | AWQ-4 | edit vs no fix | -1.6 | 0.4397 | 1.0000 | no | McNemar |
| MATH-500 | AWQ-4 | penalty vs no fix | +1.4 | 0.4638 | 1.0000 | no | McNemar |
| MATH-500 | GPTQ-4 | edit vs no fix | -3.2 | 0.0929 | 1.0000 | no | McNemar |
| MATH-500 | GPTQ-4 | penalty vs no fix | -1.2 | 0.5190 | 1.0000 | no | McNemar |
| MATH-500 (3 samples) | AWQ-3 | 8k budget vs no fix | +36.5 | <2.5e-4 | 0.0072 | yes | perm |
| MATH-500 (3 samples) | AWQ-3 | edit vs 8k budget | -1.3 | 0.3897 | 1.0000 | no | perm |
| MATH-500 (3 samples) | AWQ-3 | edit + 8k vs 8k budget | -0.5 | 0.7506 | 1.0000 | no | perm |
| MATH-500 (3 samples) | AWQ-3 | penalty vs 8k budget | -10.2 | <2.5e-4 | 0.0072 | yes | perm |
| MATH-500 (3 samples) | BF16 | 8k budget vs no fix | -1.0 | 0.2512 | 1.0000 | no | perm |
| MATH-500 (3 samples) | BF16 | edit vs no fix | -3.1 | 0.0032 | 0.0832 | lost | perm |
| MATH-500 (3 samples) | BF16 | edit vs 8k budget | -2.1 | 0.0377 | 0.8294 | lost | perm |
| AIME (4 samples) | AWQ-3 | 8k budget vs no fix | +6.2 | 0.0176 | 0.4224 | lost | perm |
| AIME (4 samples) | GPTQ-3 | 8k budget vs no fix | +3.7 | 0.4273 | 1.0000 | no | perm |
| AIME (4 samples) | BF16 | 8k budget vs no fix | -5.8 | 0.1896 | 1.0000 | no | perm |
| AIME (4 samples) | BF16 | 16k budget vs no fix | -3.8 | 0.4140 | 1.0000 | no | perm |
| AIME (4 samples) | AWQ-3 | 16k budget vs 8k budget | -4.6 | 0.1950 | 1.0000 | no | perm |
| AIME (4 samples) | AWQ-3 | penalty vs 8k budget | -5.0 | 0.3370 | 1.0000 | no | perm |
| AIME (4 samples) | AWQ-3 | edit + 8k vs 8k budget | -5.0 | 0.3000 | 1.0000 | no | perm |
| AIME (4 samples) | BF16 | calibrated loop-stop vs 8k budget | -9.6 | 0.0460 | 0.8740 | lost | perm |
| AIME (4 samples) | AWQ-3 | calibrated loop-stop vs 8k budget | -8.3 | 0.0180 | 0.4224 | lost | perm |
| GSM8K | AWQ-3 | edit vs 8k budget | +4.5 | 0.0005 | 0.0135 | yes | McNemar |
| GSM8K | GPTQ-3 | edit vs 8k budget | -0.8 | 0.5385 | 1.0000 | no | McNemar |
| GSM8K | BF16 | edit vs 8k budget | -2.0 | 0.0382 | 0.8294 | lost | McNemar |

Significant before correction: 16; after Holm: 8. "lost" = significant at 0.05 only before correction.
Permutation p-values are floored at ~2.5e-4 by the number of permutations.
