# Review round 1: analyses on saved per-problem data (2026-12-20)

Source: per-problem records of every run on the volume (slimmed to correct / tokens / cap / pred), CPU pod, no new generation.

## History repair (BF16 continues 8k AWQ-3 histories, 120 problems x 4 seeds)
- Tokens kept (chars kept): repeats removed 81.0% (81.6%) vs repeat-matched random 81.4% (81.4%);
  hedging removed 51.0% (46.9%) vs hedging-matched random 45.6% (45.9%); results only 43.7% (35.8%).
  Character matching holds in tokens within a few points; where not, the targeted edit keeps MORE text.
- Split by whether BF16's own trace is still thinking at 8k:
  - 93 problems where BF16 finishes early: targeted minus random = repeats +19.9 [12.1, 28.2], hedging +17.5 [7.8, 27.2], results-only +16.7 [8.3, 25.0].
  - 27 problems where BF16 is still thinking at 8k: 0.0 [-9.3, 10.2], -2.8 [-13.0, 7.4], +3.7 [-4.6, 13.0].
- Matched-problem source comparison (27 problems, 4 seeds each): benefit on AWQ-3 histories +4.6 / +1.9 / +8.3,
  on BF16 histories -0.9 / +1.9 / 0.0; excess +5.6 [-8.3, 19.4], 0.0 [-15.7, 14.8], +8.3 [-2.8, 20.4].
  => the earlier "specific to quantized histories" claim (unmatched comparison) is withdrawn.

## Main 3-sample table (500 problems)
- R / S with 95% bootstrap CI: see main_RS_ci.csv. edit+8k uses 53.3% fewer tokens than the 8k budget, 86% fewer than no fix.
- Transitions (majority of 3 correct): none->8k 199 gained / 2 lost; 8k->edit+8k 47 gained / 58 lost.
- short-1@3 (simulated): AWQ-3 none 47.4%, 8k 67.4%, edit 71.6%, edit+8k 69.4%, BF16 87.4%.

## AIME (60 problems x 4 samples; earlier text said 30 x 4)
Problem-level sign-flip: 8k (2k answer) vs none +6.2 p=0.016; edit+8k vs 8k at 4k answer +5.4 p=0.13 (8/60 problems differ);
BF16 4k vs 2k answer +7.1 p=0.18; AWQ-3 4k vs 2k -5.4 p=0.26. The earlier p=0.004 treated samples as independent: withdrawn.

## Calibration ranking
Kendall tau-a over the 4 interventions (no-fix excluded), all 10 draw pairs, ties scored 0: mean 0.23 (range -0.50..0.83); tau-b 0.25; including no-fix 0.54.
