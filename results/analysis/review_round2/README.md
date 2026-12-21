# Review round 2: checks on saved per-problem data (2026-12-20)

## Cap counts (R1-Distill-1.5B AWQ-3, MATH-500, seed 0)
No intervention: 317/500 hit the 32,768-token cap; 361 errors, 330 never closed thinking
(= 317 capped - 8 capped-but-closed answer loops + 21 stopped at 14.8k-32.6k tokens without closing thinking).
8k budget: 48 answers hit the 2,048-token answer allowance: 20 correct, 26 forced answer cut-offs (Table 2), 2 self-closed answer loops.

## Sampling vs intervention disagreement (3-sample runs, 500 problems)
**Correction (2026-12-20):** these pairwise figures include same-seed pairs, which are often identical
(multi-sample runs reuse one vLLM seed). Using cross-seed pairs only: within budget 23.5%, within edit+budget 21.2%,
across 23.4%, excess 1.0 pt [-1.0, 3.0]; the paper reports these. See scripts/reproduce_stats.py.
Pairwise single-sample disagreement: within 8k budget 19.7%, within edit+8k 17.5%, across 22.3%.
budget s0 vs budget s1 transitions 58/61 (119 problems); budget s0 vs edit+budget s0 54/49 (103).
=> the 47/58 majority-solve churn is mostly sampling variation, not an intervention-specific effect.

## History-repair subgroups
BF16 3-sample accuracy: 89.2% on the 93 problems whose BF16 reference terminates before 8k; 45.7% on the 27 long-BF16 problems.

## Perplexity vs accuracy on a common first-200 set (9 checkpoints)
Spearman(acc, WikiText-2 PPL) = -0.42 (exact permutation p = 0.27); Spearman(acc, reasoning-trace PPL) = -0.87 (p = 0.005).

## Compute
Runpod pod billing, December 2026: 7 pods, US$135.68 total; every GPU pod billed at $0.89 or $1.78 per hour (1 or 2 RTX 4090-priced GPUs).
