# Overnight results: quantization-induced overthinking (Paper 1 anchor)

Model: DeepSeek-R1-Distill-Qwen-1.5B. One RTX 4090 (Runpod, US-IL-1), Dec 15 2026. vLLM 0.35, temperature 0.6, top-p 0.95, one sample per problem (seed 0), 32,768-token limit. Weight-only fake quantization, group size 128 (AWQ: Pile calibration, 128×512; GPTQ: 256 self-generated NuminaMath-1.5 reasoning traces, 128×2048, act-order, clipping). Penalty = Meta's logit penalty (arXiv 2606.00206) on their 50 markers (49 usable; " recheck" is two tokens in this tokenizer).

## Full MATH-500 (500 problems)

| Setting | Accuracy | Mean tokens | Median tokens | Hit 32k cap | Loops | Overthinking share of errors |
|---|---|---|---|---|---|---|
| BF16 | 85.2% | 5.6k | 2.7k | 2.4% | 2.0% | 8.1% |
| AWQ 4-bit | 80.6% | 6.7k | 3.1k | 6.2% | 5.8% | 9.3% |
| AWQ 4-bit + penalty λ=1 | 82.0% | 5.7k | 2.6k | 2.6% | 2.6% | 5.6% |
| AWQ 3-bit | 27.8% | 23.9k | 32.8k | 63.4% | 63.4% | 20.8% |
| AWQ 3-bit + penalty λ=3 | 53.4% | 13.0k | 4.8k | 28.0% | 27.8% | 11.2% |
| GPTQ 4-bit | 82.6% | 6.2k | 2.9k | 5.6% | 4.2% | 4.6% |
| GPTQ 4-bit + penalty λ=1 | 81.4% | 5.4k | 2.4k | 4.6% | 3.4% | 8.6% |
| GPTQ 3-bit | 74.8% | 6.7k | 3.0k | 6.2% | 6.0% | 5.6% |
| GPTQ 3-bit + penalty λ=3 | 71.0% | 6.0k | 2.5k | 4.8% | 4.8% | 2.8% |

Meta's 3-bit AWQ number for comparison: 47.0% at 23.4k tokens without the penalty, 61.2% at 12.9k with it.

## Penalty sweep (100 MATH train problems, AWQ)

| λ | AWQ 3-bit acc | AWQ 3-bit mean tokens | AWQ 4-bit acc | AWQ 4-bit mean tokens |
|---|---|---|---|---|
| 0 | 41% | 20.3k | 94% | 3.0k |
| 0.5 | 66% | 12.6k | 93% | 2.9k |
| 1 | 72% | 10.6k | 97% | 2.5k |
| 2 | 79% | 8.2k | 93% | 3.0k |
| 3 | 86% | 5.8k | 95% | 2.8k |
| 4 | 80% | 8.0k | 93% | 2.6k |

Chosen (rule fixed in advance: highest accuracy among λ>0, ties → fewer tokens): AWQ 4-bit λ=1, AWQ 3-bit λ=3. GPTQ reuses the AWQ choice for the same bit-width.

## WikiText-2 perplexity (test, 2048-token windows)

| Checkpoint | Perplexity |
|---|---|
| bf16 | 40.9 |
| awq4 | 46.5 |
| awq3 | 77.1 |
| awq2 | 1,415,262.2 |
| gptq4 | 51.5 |
| gptq3 | 92.9 |

## Findings

1. **AWQ 3-bit collapses into overthinking, and the penalty recovers about half the loss.** 85.2% (BF16) → 27.8% (AWQ 3-bit, 63% of answers hit the 32k cap) → 53.4% with λ=3, with 46% fewer tokens. That's the same direction as Meta (47.0% → 61.2%), but our AWQ 3-bit baseline is much weaker and the gain larger (+25.6 vs +14.2 points).
2. **GPTQ calibrated on reasoning traces barely overthinks at 3 bits** (74.8%, 6% hit cap), even though its WikiText perplexity is worse than AWQ's (92.9 vs 77.1). Perplexity does not predict reasoning damage here.
3. **The penalty hurts when there is little overthinking to remove**: GPTQ 3-bit 74.8% → 71.0% and GPTQ 4-bit 82.6% → 81.4%, though tokens drop 10–14%. AWQ 4-bit gains a little (80.6% → 82.0%). A fixed decoding-time penalty is not a free lunch; when to apply it matters. That motivates a targeted fix (Paper 1's weight edit).
4. **2-bit AWQ is unusable** (perplexity 1.4M; gibberish). Dropped.

## Caveats

- One sample per problem: the ±2.2-point standard error at n=500 (≈ sqrt(0.5·0.5/500)) matters for the small 4-bit differences, not for the 3-bit AWQ effect.
- The sweep's 100 training problems are much easier than MATH-500 (AWQ 3-bit λ=3: 86% train vs 53.4% test), so λ choice from it is coarse.
- The loop detector counts capped, repetitive traces; it misses gibberish (2-bit) and long non-repetitive wandering.
- Overthinking share uses our heuristic (correct answer appears mid-trace but the final answer is wrong), not Meta's GPT-5 judge; numbers aren't comparable to their 26%/52%.

## How it ran (lessons)

- Two vLLM jobs sharing one 24 GB GPU (0.44 memory each) left ~2 GB of KV cache per job; 3-bit runs with many 32k-token answers crawled (~350 tok/s). Long-trace jobs should run alone (0.88): ~1,400–2,700 tok/s.
- Failures and fixes: engine start-up race (rerun), GPTQ calibration file must be a JSON array, WikiText id is now `Salesforce/wikitext`. Job lists: `scripts/overnight/jobs.tsv`, `jobs2.tsv`, `jobs3.tsv`; status logs in `results/overnight_logs/`.
- Pod time ≈ 12 h on an RTX 4090 at $0.89/hr ≈ $10.70 (06:26–~18:35 UTC).
