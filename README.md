# QReasonEval

Code, per-problem results and analysis for

> **Stopping Is Not Repairing: Diagnosing Quantization-Induced Overthinking in Small Reasoning Models**
> Shiva Sai Charan Ruthala. arXiv preprint, 2026. (arXiv ID: to be added on posting)

The paper asks when shortening the reasoning of a quantized model actually restores its accuracy. It compares
budget forcing, a marker-logit penalty and a rank-1 directional weight edit under one protocol on
DeepSeek-R1-Distill-Qwen-1.5B/7B and Qwen3-1.7B, and studies cross-precision prefix switching, controlled
history repair, calibration-draw stability and layer restoration.

QReasonEval is meant to be reusable beyond the paper: the same scripts evaluate any vLLM-servable reasoning
checkpoint for accuracy, generation length, cap hits, loop flags and overthinking errors, and the analysis code
computes recovery (R), token savings (S) and paired problem-level statistics.

## What is here

| Path | Contents |
|---|---|
| `src/wspaudit/` | Library: evaluation backends (vLLM, HF), benchmark loaders, strict grading, marker penalty, loop metrics, rank-1 edit construction |
| `scripts/run_eval.py` | One evaluation run (model, quantized checkpoint, decoding, intervention) to per-problem JSONL |
| `scripts/` | Interventions and experiments (edit, λ selection, loop calibration, RATIO-lite, prefix switching, history repair, layer restoration, perplexity) |
| `scripts/reproduce_stats.py` | Recomputes the paper's statistics from the released per-problem results |
| `scripts/make_figures.py` | Draws Figures 1–6 |
| `scripts/overnight/` | The job lists that produced every run in the paper, in the order they were run |
| `configs/` | Model registry and smoke-test settings |
| `data/per_problem.jsonl.gz` | One record per problem per sample for every run in the paper: correctness, token counts, cap hit, extracted answer, seed (71,724 records, no reasoning text) |
| `results/` | Run summaries and analysis outputs (Holm table, TOST, error taxonomy, prefix-switching and restoration statistics) |
| `analysis/paper_analysis.ipynb` | The original analysis cells, with their recorded outputs |
| `docs/ARCHITECTURE.md` | Which file implements each component of the paper |
| `docs/REPRODUCE.md` | Which script and file produce each table and figure |
| `paper/` | LaTeX source of the preprint |

## Install

Analysis, statistics and figures (CPU only):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps -e .
pytest -q tests
```

Or with Docker, which runs the tests, recomputes the statistics and redraws the figures into `out/`:

```bash
docker build -t qreasoneval .
docker run --rm -v "$PWD/out:/app/out" qreasoneval
```

Generation (NVIDIA GPU; the paper's first runs used one 24 GB RTX 4090):

```bash
pip install vllm          # brings a matching torch; the paper's runs used vLLM 0.35
pip install -e ".[gpu,dev]" math-verify
```

Quantized checkpoints are built with Quantized-Reasoning-Models (AWQ and GPTQ, W3/W4, group size 128) in its
own environment; see `QUANTIZE.md`. Model weights and quantized checkpoints are not redistributed.

## Reproduce the paper

```bash
python scripts/reproduce_stats.py   # statistics, from data/ and results/ (about a minute)
python scripts/make_figures.py      # Figures 1-6 into paper/figures/
```

`reproduce_stats.py` regenerates `results/analysis/review_round1/*.csv` byte for byte. Some prefix-switching and
restoration blocks start from per-cell counts copied out of the generation runs; those blocks say so.

To regenerate a run (GPU), take its line from `scripts/overnight/jobs*.tsv`; for example

```bash
python scripts/run_eval.py --model r1-distill-qwen-1.5b --model-path CKPT/r1d-1.5b-awq-w3g128 \
  --dataset math500 --tag awq3 --think-budget 8192
```

Decoding: temperature 0.6, top-p 0.95, 32,768-token thinking cap, 2,048-token answer allowance, strict grading
(thinking must close; the last `\boxed{}` after it is scored). Job lists use the pod layout (`/workspace/...`);
replace those paths with your own.

**Multi-sample runs.** `--samples k` repeats each prompt k times with the same per-request seed, so samples within
one run are not independently seeded and are often identical. The paper averages samples within a problem and
compares individual samples only across seeds. For independent samples, run separate seeds (`--seed`).

## Release

`v1.0.0` is the code and data release that accompanies the arXiv preprint; Appendix D of the paper gives its tag
and commit hash.

## Citation

See `CITATION.cff`, or

```bibtex
@article{ruthala2026stopping,
  title  = {Stopping Is Not Repairing: Diagnosing Quantization-Induced Overthinking in Small Reasoning Models},
  author = {Ruthala, Shiva Sai Charan},
  journal= {arXiv preprint},
  year   = {2026}
}
```

## License

- **Code** (`src/`, `scripts/`, `configs/`, `tests/`, Dockerfile): MIT, see `LICENSE`.
- **Data, results and figures** (`data/`, `results/`, figures, notebook outputs): CC BY 4.0, see `LICENSE-DATA`.
- **Not included:** benchmark problem texts (MATH, GSM8K, AIME) and model weights (DeepSeek-R1-Distill, MIT;
  Qwen3, Apache-2.0). The loaders download them from their sources under their own licenses.
