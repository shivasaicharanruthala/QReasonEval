# Paper 1: fixing quantization-induced overthinking — results (Dec 15–16, 2026)

Model: DeepSeek-R1-Distill-Qwen-1.5B. Weight-only fake quantization, group size 128: AWQ (Pile calibration)
and GPTQ (256 self-generated NuminaMath-1.5 traces). vLLM 0.35, temperature 0.6, top-p 0.95, one sample per
problem (seed 0), 32,768-token limit unless stated. MATH-500 has 500 problems; "dev" is MATH train problems
100–199, held out from everything that chose a direction or a penalty (those used problems 0–99).
Raw summaries, paired comparisons (`cmp_*.json`) and per-problem outputs are on the Runpod volume at
`/workspace/wsp-audit/results`; job lists are in `scripts/overnight/jobs*.tsv`.

## Headline

A fixed **8k-token thinking budget** is the best single fix: it rescues the model that overthinks (AWQ 3-bit,
27.8% → 66.0%) and is nearly free on healthy models (BF16 −1.4, GPTQ 3-bit +1.0). Meta's marker penalty,
RATIO-lite, naive probe stopping and our rank-1 weight edit do no better on accuracy. The edit's value is
token efficiency: **edit + 8k budget reaches 67.0% at 3.2k tokens**, the 8k budget's accuracy at 45% of its
tokens. The edit's direction is specific (random and balanced shuffled-label directions do nothing) and can
be taken from the BF16 model alone.

## 1. MATH-500, all fixes (accuracy / mean tokens per answer)

| Fix | AWQ 3-bit | GPTQ 3-bit | BF16 |
|---|---|---|---|
| No fix | 27.8% / 23.9k | 74.8% / 6.7k | 85.2% / 5.6k |
| Meta marker penalty λ=3 | 53.4% / 13.0k | 71.0% / 6.0k | — |
| Meta penalty λ=6 / λ=10 | 53.6% / 13.0k, 53.0% / 13.3k | — | — |
| RATIO-lite (token-specific penalties) | 43.2% / 18.1k | 74.0% / 6.6k | 82.4% / 5.7k |
| NoThinking prompt | 54.0% / 4.0k | — | — |
| Probe stopping (agreement every 1,024 tokens) | 57.8% / 2.8k | 55.8% / 2.3k | 58.6% / 2.2k |
| Budget forcing, 3,000 tokens | 63.8% / 3.4k | 70.4% / 2.7k | 75.0% / 2.6k |
| **Budget forcing, 8,192 tokens** | **66.0% / 7.2k** | **75.8% / 4.2k** | **83.8% / 3.9k** |
| Rank-1 edit (always on) | 64.8% / 7.4k | 71.4% / 4.3k | 81.2% / 3.3k |
| Gated edit (on after 8,192 tokens) | 42.8% / 17.8k | (skipped) | 84.0% / 5.2k |
| **Edit + budget 8,192** | **67.0% / 3.2k** | — | — |

4-bit, plain edit vs no fix: AWQ 4-bit 80.6% → 79.0% (penalty λ=1: 82.0%); GPTQ 4-bit 82.6% → 79.4% (penalty 81.4%).

Paired tests on AWQ 3-bit (exact McNemar; 95% bootstrap CI of the difference):
- edit vs no fix +37.0 (p<0.001); edit vs penalty +11.4 (p<0.001); edit vs NoThinking +10.8 (p<0.001)
- edit vs budget 3k +1.0 (p=0.69); edit vs budget 8k −1.2 (p=0.63): **tied at matched tokens**
- edit + budget 8k vs budget 3k +3.2 [−0.8, +7.0] (p=0.13); vs budget 8k +1.0 (p=0.69) with 55% fewer tokens
- level 5 (hardest): none 10.4%, penalty 35.8%, budget 3k 36.6%, edit 41.0%, budget 8k 41.0%, edit + budget 8k 43.3%

BF16 plain edit vs no fix: −4.0 (p=0.013).

## 2. Dev set: edit settings, controls, ablations (AWQ 3-bit, 100 held-out problems)

| Run | Accuracy | Mean tokens |
|---|---|---|
| No fix | 47% | 18.4k |
| Meta penalty λ=3 | 66% | 10.3k |
| **Edit, layers 14–26, α=0.5 (chosen)** | **87%** | **2.8k** |
| Edit, layers 9–18, α=1 / α=0.5 | 81% / 68% | 5.5k / 10.5k |
| Edit, layers 14–26, α=1 | 77% | 3.3k |
| Edit, all layers, α=0.5 / α=1 | 68% / 33% | 8.3k / 16.0k |
| Control: random direction | 41% | 19.9k |
| Control: shuffled labels, balanced per trace | 48% | 17.6k |
| (Flawed first shuffled control: unbalanced counts, cos 0.6–0.7 with the real direction) | (89%) | (3.6k) |
| Ablation: attention (o_proj) only | 79% | 7.3k |
| Ablation: MLP (down_proj) only | 83% | 4.2k |
| Ablation: direction from BF16 traces | 84% | 3.2k |

The dev set is much easier than MATH-500 (e.g. edit 87% dev vs 64.8% test), so it is good for ranking settings,
not for absolute numbers. λ for the penalty was chosen on MATH train 0–99 (AWQ 3-bit: λ=3; AWQ 4-bit: λ=1).

## 3. Side effects and serving check

- WikiText-2 perplexity, without → with the edit: BF16 40.9 → 43.4 (+6.3%), AWQ 4-bit 46.5 → 49.4, AWQ 3-bit
  77.1 → 81.3 (+5.4%), GPTQ 4-bit 51.5 → 54.8, GPTQ 3-bit 92.9 → 99.6 (+7.2%). StratEdit reported +16.1%.
- vLLM serves the edit correctly as a rank-1 LoRA: teacher-forced log-prob shifts from vLLM-LoRA vs the same edit
  merged into the weights correlate at 0.97 over 4,079 tokens (mean |shift| 0.067 vs 0.067).
- Perplexity of the checkpoints themselves (no edit): BF16 40.9, AWQ 4-bit 46.5, AWQ 3-bit 77.1, AWQ 2-bit 1.4M
  (unusable), GPTQ 4-bit 51.5, GPTQ 3-bit 92.9. GPTQ 3-bit has worse perplexity than AWQ 3-bit yet overthinks far
  less: perplexity does not predict the reasoning damage.

## 4. Method notes

- **Edit.** Direction per layer = mean residual state at positions whose next token is one of Meta's 50 markers
  (49 single tokens; " recheck" splits) minus the mean at other thinking positions, from AWQ 3-bit traces on MATH
  train 0–99 (5,000 marker positions, 6,400 others; separation ≈2 std in middle/late layers). Removed from the
  writes of o_proj and down_proj in layers 14–26: W ← (I − α uuᵀ)W, α=0.5, served as a rank-1 LoRA per module
  (B = −αu, A = uᵀW) on the untouched quantized weights. Each checkpoint's adapter uses its own weights.
- **Budget forcing.** Think for at most N tokens; if thinking has not ended, append "Okay, I think I have finished
  thinking. </think>" and give the model up to 2,048 tokens to answer.
- **Gated edit.** No edit for the first 8,192 tokens; traces still thinking continue with the LoRA on.
- **RATIO-lite.** RATIO's penalty step (TSPD) reproduced from its code: teacher-forced BF16 traces through BF16,
  AWQ-3 and GPTQ-3; temperature-0.6 top-p-0.95 nuclei; exact logit correction where the quantized model
  over-prefers a token; median per quantizer, minimum of the two, normalized to median 1. Token *selection* is
  approximated (RATIO's 63-family lexicon + over-preferred by both quantizers + support ≥20 trajectories) instead
  of RATIO's rollout evidence and manual review. 24 tokens selected (" thinking", " might", "Thus", " Now",
  " Wait", " result", " thought", " Maybe", " ensure", " Then", " back", " seems", " then", " correct",
  " reasoning", " Thus", "Then", " But", " whether", " final", " perhaps", " think", " check", " but"), penalties
  0.66–1.49. " final", " correct" and " result" are borderline but kept. Our weak result is likely partly the
  approximation and should not be read as a refutation of RATIO.
- **Probe stopping.** Every 1,024 thinking tokens, a side branch closes the thinking and greedily asks for the boxed
  answer (≤48 tokens); stop when two consecutive probes agree. Probe tokens are counted. It stops on agreeing
  wrong answers (GPTQ 3-bit −19, BF16 −26.6): the answer-loss risk that risk-adaptive probe scheduling models.

## 5. Conclusions

1. Quantization-induced overthinking is mainly a **length problem**: a fixed 8k budget recovers 66% of the gap
   between AWQ 3-bit and BF16, with almost no cost on checkpoints that don't overthink.
2. **Lexical penalties saturate**: Meta's penalty plateaus at ~53% and ~13k tokens for λ=3–10; the model routes
   around the banned tokens. RATIO-lite (in our reproduction) does not beat it.
3. **The rank-1 edit acts on a real, specific direction** (random and balanced-shuffle controls are null; a
   direction from BF16 traces works almost as well; MLP writes matter more than attention writes), but at matched
   tokens it is no more accurate than a budget, and on healthy models it costs 2–4 points.
4. **Edit + budget is the most token-efficient fix**: 67.0% at 3.2k tokens vs 66.0% at 7.2k for the budget alone.
5. **Gating the edit fails**: once a quantized model loops, switching the edit on can't pull it out; a forced stop can.
6. **Naive answer-agreement stopping is unsafe**, especially on healthy models.

Suggested paper framing: a matched-budget comparison of fixes for quantization-induced overthinking (penalties,
token-specific penalties, weight edit, budgets, probe stopping), across overthinking and healthy checkpoints, with
the edit as the representation/mechanism analysis and edit + budget as the token-efficiency result.

## 6. Caveats

- One model (1.5B), one benchmark for the full grid (MATH-500), one sample per problem. Differences under ~4 points
  are within noise (±2.2-point standard error per run at n=500).
- Fake quantization: no wall-clock measurements; token counts stand in for cost.
- The overthinking-error share uses a heuristic (a correct intermediate answer, wrong final), not Meta's LLM judge.
- RATIO-lite approximates RATIO's selection; ConciseQuant has no public code and is compared in text only.

## 7. Related work to position against

- Lotfi et al. (Meta), *Quantized Reasoning Models Think They Need to Think Longer, but They Do Not* (2606.00206): marker logit penalty.
- Bao et al., *RATIO* (2609.39801): token-specific penalties with full-precision guidance.
- Shi, *ConciseQuant* (2612.24291): reflection direction + rank-one residual correction inside PTQ (closest to our edit).
- Fan et al., *Think-Budget + No-Rep* (2612.12635): thinking budgets for quantized models (speedup dilution).
- *How Compression Breaks Long Chain-of-Thought* (2612.11997): collapse / dilation / non-termination; late forcing recovers little.
- *Quantization Inflates Reasoning* (2606.25519): token inflation (CTIR); Math-CoT calibration helps.
- Liu et al., *Quantization Hurts Reasoning?* (2504.04823): first systematic study.
- *QWER* (2612.01177): 3-bit GPTQ with self-calibration loses accuracy without longer outputs.
- *Shortening Reasoning Traces in Quantized Models via Risk-Adaptive Probe Scheduling* (2612.12491).
- Yuan et al., *Graph-Based CoT Pruning* (2604.05643, ACL Findings 2026): indiscriminate vs repetitive reflection (training-based).
- QAT for reasoning: Lv et al. (2601.14888); Okoshi et al. (ICLR 2026); quantization and RL (2511.15694).

## 8. Open items

- Token-location analysis (thinking before vs after the first correct intermediate answer): `scripts/token_location.py`,
  output `results/token_location.json` on the volume (added below once it finishes).
- More seeds, AIME/GPQA/GSM8K, a second model (e.g. 7B), real-kernel speed, MMLU side effects: not run (credit).
