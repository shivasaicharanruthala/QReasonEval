# Reproducing the paper's tables and figures

Numbers refer to the preprint's LaTeX numbering. "Runs" are produced by `scripts/run_eval.py` from the job
lists in `scripts/overnight/`; every run's per-problem records are in `data/per_problem.jsonl.gz` (field `run`).

| Item | Produced by | Inputs / outputs |
|---|---|---|
| Table 4 (no-fix accuracy and length) | `scripts/run_eval.py`, `scripts/analyze.py` | `*_noedit_plain_s0` runs |
| Table 5 (error types) | `scripts/error_analysis.py` | `results/analysis/error_taxonomy.json` |
| Table 6 (main comparison), R and S | `scripts/holm_main_table.py`; notebook | `results/analysis/review_round1/main_RS_ci.csv` |
| Table 7 (equivalence margins) | notebook (TOST cells) | `results/analysis/tost.json` |
| Table 8 (other interventions) | `scripts/calibrate_loop.py`, `scripts/ratio_lite.py`, `scripts/sim_answer_repeat.py` | `jobs_baselines.tsv` and related job lists |
| Table 9 (Qwen3) | `scripts/run_eval.py`, `scripts/overnight/patch_qrm_qwen3.py` | `jobs_stageG1*.tsv`, `jobs_stageH*.tsv` (search for `qwen3`) |
| Table 10 (history repair) | `scripts/history_repair.py`; notebook | `results/analysis/review_round1/history_matched.csv`, `history_token_retention.csv` |
| Table 11 (calibration draws) | `scripts/stageG_collect.py`; notebook | calibration-draw job lists (search for the draw tags) |
| Table 12 (perplexity) | `scripts/ppl.py`, `scripts/restore_layers.py` | `jobs_stageH*.tsv`, `jobs_stageI*.tsv` |
| Table 13 (Holm family) | `scripts/holm_main_table.py` | `results/analysis/holm_main_table.json` (4,000 permutations) |
| Figures 1–6 | `analysis/paper_analysis.ipynb` | `paper/figures/` |
| Marker direction, logit lens | `scripts/direction_analysis.py` | `results/analysis/direction_analysis.json` |
| Penalty strength λ | `scripts/select_lambda.py` | `results/lambda_choice.json` |

The notebook cells were run in an analysis sandbox that loaded optional figure-styling helpers; where those are
absent the cells fall back to plain matplotlib.
