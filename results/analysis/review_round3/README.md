# Review round 3: checks on saved per-problem data (2026-12-20)

## Restoration canonical source (first 200 MATH-500 problems)
Canonical: independent 200-problem restoration runs (Figure 6). L14-26 = 68.0%, L1-13 = 52.5%.
randA 78.0 vs L14-26 200-run 68.0: 33/13 discordant, exact McNemar p = 0.0045.
randA vs first-200 of the 500-problem L14-26 run (72.5%): 26/15, p = 0.117 => "random set beats 14-26" not robust; claim dropped.
Spearman unchanged with either source: WikiText -0.417 (exact p 0.270), reasoning PPL -0.867 (p 0.0045).
Excluding the 3 unrestored draws (n=6): WikiText +0.086 (p 0.92), reasoning PPL -0.543 (p 0.30).

## Disagreement excess
Single-sample disagreement: within budget 19.7%, within edit+budget 17.5%, across 22.3%; excess 3.7 pts, 95% bootstrap CI [2.1, 5.4].

## History-repair subgroup interaction (early-terminating 93 vs long-BF16 27, gain over random control)
repeats +19.9 [7.1, 32.3] perm p 0.019; hedging +20.3 [6.5, 34.2] p 0.043; results-only +13.0 [0.7, 25.1] p 0.14.
Subgroup defined by the BF16 seed-0 trace (27/27 match). BF16 accuracy on seed-1 samples only: 86.6% (93) vs 44.4% (27).

## Taxonomy
"Reference stated" = \boxed{} or "answer is ..." candidate graded equivalent by the final-answer checker (token_location.first_correct_pos); bare numbers do not count.
Unclosed errors: 330 / 361 = 91.4%.
