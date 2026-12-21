# Stage G results (Dec 19, 2026), pod zgab76kte99kqt

Counts from `scripts/stageG_collect.py` on the pod; statistics (bootstrap 5000 over problems, exact McNemar) computed
from those counts. R1-Distill-Qwen-1.5B unless noted; temperature 0.6, top-p 0.95, 32k cap.

## 1. Cross-precision prefix switching (150 MATH-500 problems, stratified by level; continuation seed 1)

AWQ-3 trace cut at t tokens, finished by BF16 (Q->F) or by AWQ-3 again (Q->Q). F0 = BF16 from scratch on the same
problems. R(t) = (Q->F - Q->Q) / (F0 - Q->Q), 95% bootstrap CI.

| t | n | Q->F | Q->Q | F0 | R(t) | Q->F capped | Q->F vs F0 (lost/gained, p) |
|---|---|---|---|---|---|---|---|
| 256 | 150 | 83.3% | 25.3% | 87.3% | 0.94 [0.85, 1.02] | 2.7% | -11/+5, p=0.21 |
| 1024 | 148 | 79.1% | 28.4% | 87.2% | 0.86 [0.77, 0.97] | 5.4% | -17/+5, p=0.017 |
| 2048 | 138 | 75.4% | 21.0% | 86.2% | 0.83 [0.73, 0.93] | 8.0% | -20/+5, p=0.004 |
| 4096 | 130 | 63.8% | 14.6% | 85.4% | 0.70 [0.59, 0.80] | 17.7% | -31/+3, p=8e-7 |
| 8192 | 120 | 30.8% | 3.3% | 84.2% | 0.34 [0.24, 0.44] | 42.5% | -64/+0, p=1e-19 |

BF16 trace cut at t, finished by AWQ-3 (F->Q):

| t | n | F->F | F->Q | AWQ-3 from scratch | F->Q vs AWQ-3 scratch |
|---|---|---|---|---|---|
| 256 | 150 | 84.7% | 24.7% | 24.7% | +22/-22, p=1 |
| 1024 | 133 | 82.7% | 43.6% | 22.6% | +38/-10, p=6e-5 |

Reading: a clean 256-token start does not help AWQ-3 at all (the runaway comes from the weights); a clean 1k start
helps partly (43.6% vs 22.6%, far below BF16's 82.7%). In the other direction, BF16 recovers almost fully from a
short AWQ-3 history, but recovery falls steadily with the length of AWQ-3 history (R 0.94 -> 0.34) and BF16 itself gets
stuck (capped 2.7% -> 42.5%): the looping history becomes a trap. Decision rule (significant decline with t) passed.

## 2. 7B on the full MATH-500

| Cell | Accuracy | Mean tokens | Hit cap |
|---|---|---|---|
| BF16 | 94.0% | 3.85k | 0.6% |
| AWQ-3 | 89.0% | 4.69k | 2.0% |
| AWQ-3 + 8k | 86.4% | 3.68k | 5.0% (answer cut) |
| BF16 + 8k | 91.4% | 3.43k | 2.6% (answer cut) |

AWQ-3 vs BF16 -5.0 (8/33, p=1e-4); AWQ-3+8k vs AWQ-3 -2.6 (p=0.066); BF16+8k vs BF16 -2.6 (p=0.035).
(First 100 problems had shown 90 vs 92.)

## 3. AIME (30 problems x 4 samples), 8k budget, answer allowance 2048 vs 4096 tokens

| Cell | 2k answer | 4k answer | 4k vs 2k |
|---|---|---|---|
| AWQ-3 | 10.0% | 4.6% | -13 net, p=0.035 |
| BF16 | 22.5% | 29.6% | +17 net, p=0.008 |
| AWQ-3 + edit | 5.0% | 10.0% | +12 net, p=0.036 |
| GPTQ-3 | 13.8% | 15.8% | p=0.5 |

No fix: AWQ-3 3.8%, BF16 28.3%. With 4k: AWQ-3+8k vs AWQ-3 none p=0.82; edit+8k vs 8k +13 net, p=0.004.

## 4. Qwen3-1.7B (second family), MATH-500, same AWQ settings (qrm patched copy, transformers 4.51.3)

| Cell | Accuracy | Mean tokens | Hit cap |
|---|---|---|---|
| BF16 | 91.4% | 5.6k | 0.4% |
| AWQ-3 | 44.8% | 14.6k | 27.6% |
| AWQ-3 + 8k | 47.8% | 7.0k | 15.2% (answer cut) |

AWQ-3 vs BF16 p=5e-66. Overthinking reproduces (capped 27.6% >= 20%: decision rule passed). But the 8k budget
recovers only 6% of the gap (p=0.12), against 67% for R1-Distill-1.5B: on Qwen3 most of the AWQ-3 loss is not
overthinking that a budget can cut. Not yet run on Qwen3: error taxonomy, edit, penalty, 4k answer allowance.
A first Qwen3 run got empty prompts (template bug, fixed in build_prompt); its files are in
results/_bad_qwen3_emptyprompt on the volume and are not used.

## 5. Layer restoration: INVALID, do not use

Restoring BF16 o_proj/down_proj in layers 14-26 (18.5%) or 1-13 (17.0%) made the AWQ-3 model worse than not
restoring (30.0% on the same 200 problems). Cause: AWQ folds its per-channel scales into neighbouring weights
(layer-norm weights differ from BF16 by factors 0.23-4.4; up_proj rows rescaled 1.1-3.3), so replacing only
o_proj/down_proj breaks the pairing. A valid version restores whole decoder layers (all weights incl. norms).

# Stage H (Dec 19, pod aaqg0vjjf2gs2g): reviewer checks and history repair

Stats: `results/pod_snapshot_2026-12-19c/stageH_stats.json` (exact McNemar; bootstrap 5000 over problems).

## H1. Whole-layer restoration (all weights of a layer incl. norms, so AWQ scales stay consistent), all 500

| Model | Acc. | Capped | Tokens | Share of gap recovered |
|---|---|---|---|---|
| AWQ-3 | 27.8% | 63.4% | 23.9k | - |
| restore 14-26 | 72.2% | 17.4% | 10.7k | 0.77 [0.71, 0.84] |
| restore 1-13 | 49.0% | 43.6% | 17.7k | 0.37 [0.30, 0.44] |
| BF16 | 85.2% | 2.4% | 5.6k | - |

14-26 vs 1-13: +23.2 [18.2, 28.2], p=4e-18. Each restores 34% of the weights.

Random-layer controls (first 200; random.Random(0/1).sample(range(28), 13)):
14-26 68.0% (0.67), 1-13 52.5% (0.40), randA {1,6,8,9,11,12,13,15,16,20,24,26,27} 78.0% (0.85),
randB {2,3,4,6,8,12,14,15,18,20,21,24,25} 59.0% (0.51). 14-26 vs randA -10.0 (p=0.005); vs randB +9.0 (p=0.02).
**Decision: the "later layers 14-26" location claim is NOT supported**: a random 13-layer set beats it. Restoration
shows the damage is weight-level and uneven across layers (1-13 recovers least), not localized to the edit's layers.
Possible lead (unverified): randA alone includes the last layer (27).

## H2. Perplexity vs reasoning damage

WikiText-2: BF16 40.9, AWQ-3 77.1 (cs1 69.6, cs2 71.9), GPTQ-3 92.9, restore 14-26 63.0, 1-13 54.4, randA 63.8, randB 58.2.
BF16 reasoning-trace perplexity: BF16 1.534, AWQ-3 1.711 (cs1 1.702, cs2 1.700), GPTQ-3 1.617, restores 1.615-1.624.
General perplexity does not predict overthinking damage: GPTQ-3 has the worst WikiText perplexity but 74.8% accuracy;
restore 1-13 has the best WikiText perplexity of the restores but the lowest accuracy. Reasoning-text perplexity
separates AWQ-3 (1.70-1.71) from the rest but not the restores from each other.

## H3. Calibration draws (AWQ-3, all 500)

| Draw | No fix | 8k budget |
|---|---|---|
| seed 42 | 27.8% | 66.0% |
| seed 1 | 29.0% | 63.2% |
| seed 2 | 45.6% | 68.4% |

No fix: range 27.8-45.6, SD 10.0 (seed 2 vs 42 +17.8, p=3e-11). 8k budget: range 63.2-68.4, SD 2.6.
**Decision: confirmed on 500**: the calibration draw alone moves no-fix accuracy by 18 points; the budget removes most
of that spread.

## H4. Qwen3-1.7B fixes (MATH-500)

| Cell | Acc. | Capped | Tokens |
|---|---|---|---|
| BF16 | 91.4% | 0.4% | 5.6k |
| AWQ-3 | 44.8% | 27.6% | 14.6k |
| + 8k budget | 47.8% | 15.2% | 7.0k |
| + 8k budget, 4k answer | 47.6% | 11.0% | 7.2k |
| + marker penalty | 42.6% | 26.2% | 12.7k |
| + edit (direction from 100 Qwen3 traces, layers 14-26, alpha 0.5) | 27.6% | 46.6% | 15.8k |

Edit vs none -17.2 (p=1e-13); penalty vs none -2.2 (p=0.32); 4k vs 2k answer -0.2 (p=1).
**Decision: no tested fix recovers Qwen3**; the edit recipe tuned on R1-Distill backfires when transferred as is.
Report as a negative generalization result (fixes are model-specific), not as evidence the edit works.

## H5. Counterfactual history repair (BF16 continues edited AWQ-3 histories, 16k continuation budget)

| Variant (chars kept) | t=4096 (n=130) | t=8192 (n=120) |
|---|---|---|
| original | 65.4% | 29.2% |
| repeats removed (0.94 / 0.82) | 63.1% | **50.0%** (+20.8, p=2e-4) |
| random, same length as repeats | 62.3% | 30.8% (+1.7, p=0.82) |
| hedging/re-checking removed (0.61 / 0.47) | 70.8% | **58.3%** (+29.2, p=2e-6) |
| random, same length as hedging | 64.6% | 44.2% (+15.0, p=0.002) |
| results only (0.33 / 0.36) | 71.5% | **57.5%** (+28.3, p=6e-7) |
| BF16 prefix (n=42 / 27) | 66.7% | 40.7% |

Targeted vs length-matched random at 8k: repeats +19.2 (p=4e-4); hedging +14.2 (p=0.014); results-only vs random
+13.3 (p=0.011). At 4k nothing differs significantly.
**Decision: passes; main causal result.** Once the history is long, repeated text and hedging/re-checking content
(not length alone) keep BF16 from recovering; removing them recovers 21-29 points. Length matters partly (random
removal of half the text gains 15 points). Suggests a practical history-repair intervention (Paper 2 candidate).

## H6. Earlier-listed checks
Loop copy: BF16 loops on new text (only ~25% mostly copied); 82% of trapping prefixes were already looping.
Qwen3 errors: AWQ-3 46% runaway / 47% wrong path; with budget 69% wrong path / 24% answer cut.
Recoverability sensitivity: equal 16k budget and same 120 problems at every t give the same curve (0.92-0.94 -> 0.32-0.34).

# Stage I (Dec 20, pod gbrb12um55823k): final round

Stats: `results/pod_snapshot_2026-12-20/stageI_stats.json`. Multi-seed comparisons per problem (mean over seeds),
problem-level bootstrap and sign-flip permutation test.

## I1. History repair is robust across 4 continuation seeds (AWQ-3 histories at 8k, BF16 continues, n=120)

| Variant | Acc. | Capped | vs original | vs matched random |
|---|---|---|---|---|
| original | 30.8% | 49.0% | - | - |
| repeats removed | 50.0% | 27.5% | +19.2 [12.5, 26.2], p=1e-4 | +15.4 [8.7, 22.5], p=2e-4 |
| random (repeat-matched) | 34.6% | 44.2% | +3.8 [0.2, 7.5], p=0.06 | |
| hedging removed | 56.7% | 27.5% | +25.8 [17.5, 34.0], p=1e-4 | +12.9 [5.2, 20.8], p=0.002 |
| random (hedging-matched) | 43.8% | 37.5% | +12.9 [7.5, 18.8], p=2e-4 | |
| results only | 57.5% | 22.3% | +26.7 [19.8, 34.0], p=1e-4 | +13.8 vs hedging-matched random, p=1e-4 |

Problems solved in at least one of 4 seeds: 47% original, 70-73% after targeted repair.

## I2. The repair benefit is specific to quantization-generated histories (BF16 continues both)

At 8k: BF16 histories (n=27, 4 seeds) gain nothing from repair (repeats -0.9, hedging +1.9, results-only 0.0);
AWQ-3 histories gain 19-27 points. Excess (AWQ minus BF16): repeats +20.1 [9.1, 31.6], hedging +24.0 [12.1, 35.3],
results-only +26.7 [15.7, 38.0]. At 4k neither source benefits. Caveat: only 27 BF16 traces still think at 8k.
**Decision: passes.** Quantization-generated long histories are disproportionately harmed by repeated and hedging content.

## I3. AWQ-3 continuing its own repaired history (8k, seed 1, n=120)

Original 5.8% (91% capped); repeats removed 6.7% (no gain); hedging removed **25.8%** (+20.0, p=2e-5; capped 63%);
results-only 16.7% (+10.8, p=0.004); random controls no gain. BF16 continuing the same: 29-58%.
**Reading:** removing repeats alone doesn't help the quantized model (its weights re-enter loops), but removing hedging
content does, partially, without any full-precision model: a lead for an inference-time intervention (Paper 2).

## I4. Calibration-dependent method rankings (5 draws, first 200)

| Draw | No fix | 8k budget | Penalty | Edit | Edit + 8k |
|---|---|---|---|---|---|
| 42 | 30.0 | 65.5 | 56.5 | 67.0 | 68.5 |
| 1 | 30.5 | 65.5 | 57.0 | 63.5 | 65.5 |
| 2 | 45.0 | 68.5 | 63.5 | 63.5 | 63.0 |
| 3 | 22.5 | 63.0 | 48.5 | 61.0 | 61.5 |
| 4 | 55.5 | 72.5 | 65.0 | 66.5 | 64.0 |

SD across draws: none 13.3, budget 3.6, penalty 6.6, edit 2.5, edit+budget 2.7. Best fix: edit+budget on draw 42
(the draw the edit was developed on), budget on the other four. Kendall tau between draws over the four fixes: mean
0.23 (range -0.5 to 0.83). Penalty worse than budget on every draw (significant on 4/5). Edit and edit+budget vs
budget: not significant on 4/5 draws; edit+budget worse on draw 4 (-8.5, p=0.014).
**Decision:** the coarse picture is stable (penalty < budget ~ edit ~ edit+budget), but the fine ranking is not, and the
one draw where our edit looked best was the draw it was developed on: a concrete development-draw selection effect.

## I5. Last layer (first 200; AWQ-3 30.0%, BF16 86.5%)

| Restored (whole layers) | Acc. | Share of gap |
|---|---|---|
| layer 27 only | 55.5% | 0.45 [0.33, 0.56] |
| layer 26 only | 38.5% | 0.15 [0.03, 0.27] |
| layers 26-27 | 55.5% | 0.45 [0.34, 0.56] |
| random 13 with 27 (3 sets) | 73.5 / 75.5 / 78.0 | 0.77-0.85 |
| random 13 without 27 (3 sets) | 59.0 / 62.5 / 72.5 | 0.51-0.75 |
| layers 14-26 / 1-13 (no 27) | 68.0 / 52.5 | 0.67 / 0.40 |

**Decision: passes.** The final block alone (1 of 28 layers) recovers 45% of the gap; random sets that include it
average 75.7% vs 64.7% without. Sets without it can still do well (72.5%), so it is disproportionate, not sole.

## I6. Recovery vs token saving (full runs)

R1-1.5B: budget 0.67 / 70%; edit 0.65 / 69%; edit+budget 0.68 / 87%; penalty 0.45 / 46%; restore 14-26 0.77 / 55%.
Qwen3-1.7B: budget 0.06 / 52%; penalty -0.05 / 13%; edit -0.37 / -9%. R1-7B: budget -0.52 / 22% (shortening that costs accuracy).
