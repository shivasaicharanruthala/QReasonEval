# Where each component lives

The Python package is still named `wspaudit` (the project's working name). It was not renamed or reorganized
into new folders for the release, so that the code in this repository is the code that produced the paper's
runs. This page maps the paper's components to files.

| Component (paper section) | Code |
|---|---|
| Evaluation loop, decoding, budget forcing, answer allowance (3.2, 3.3) | `scripts/run_eval.py`, `src/wspaudit/eval/backends.py` |
| Benchmarks: MATH-500, GSM8K, AIME 2024/2025, MATH train splits | `src/wspaudit/eval/data.py` |
| Strict grading, answer extraction | `src/wspaudit/eval/grading.py` |
| Marker penalty (3.3) | `src/wspaudit/eval/penalties.py` (`meta_marker_token_ids`, `build_logit_bias`); λ choice in `scripts/select_lambda.py` |
| Rank-1 directional attenuation edit (3.3, Algorithm 1) | `src/wspaudit/edits/directions.py` (directions), `src/wspaudit/edits/lora.py` (W' = (I − αuuᵀ)W as a rank-1 LoRA), `scripts/build_edit.py` |
| Loop detection, overthinking metrics, loop-stop variants | `src/wspaudit/loops/metrics.py`, `scripts/calibrate_loop.py` |
| Other baselines: RATIO-lite, simulated answer-repeat | `scripts/ratio_lite.py`, `scripts/sim_answer_repeat.py` |
| Error taxonomy (4.1) | `scripts/error_analysis.py` |
| Marker direction and logit lens (4.2) | `scripts/direction_analysis.py` |
| Cross-precision prefix switching (6.1, Algorithm 2) | `scripts/prefix_switch.py`; controls for R(t) in `scripts/recov_sensitivity.py` |
| Controlled history repair (6.2, Algorithm 3) | `scripts/history_repair.py` |
| Quantization and calibration draws (3.1, 7) | AWQ/GPTQ via Quantized-Reasoning-Models (`QUANTIZE.md`; the draw is the calibration shuffle seed); GPTQ self-generated calibration traces `scripts/gen_calib.py`; per-draw counts `scripts/stageG_collect.py` |
| Layer restoration and perplexity (8) | `scripts/restore_layers.py`, `scripts/ppl.py` |
| Statistics: Holm family, bootstrap, sign-flip tests, TOST, R and S | `scripts/holm_main_table.py`, `scripts/reproduce_stats.py` |
| Figures | `scripts/make_figures.py` |
| Every run, in the order it was made | `scripts/overnight/jobs*.tsv` (paths refer to the pod layout `/workspace/...`) |
