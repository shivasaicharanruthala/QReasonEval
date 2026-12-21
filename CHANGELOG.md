# Changelog

## v1.0.0 (2026-12-20)

First public release, accompanying the arXiv preprint "Stopping Is Not Repairing: Diagnosing
Quantization-Induced Overthinking in Small Reasoning Models".

- Evaluation, intervention, edit, prefix-switching, history-repair, restoration and perplexity code as used for the paper.
- Per-problem results for every run (`data/per_problem.jsonl.gz`), run summaries and analysis outputs.
- `scripts/reproduce_stats.py` and `scripts/make_figures.py` for the paper's statistics and figures.
- Known behavior: `--samples k` reuses one sampling seed for all k copies of a prompt (see README).
