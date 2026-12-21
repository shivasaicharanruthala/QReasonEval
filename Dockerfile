# Analysis image: recomputes the paper's statistics and redraws its figures from the released
# per-problem results. It does not run generation (that needs a GPU and vLLM; see README).
#
#   docker build -t qreasoneval .
#   docker run --rm -v "$PWD/out:/app/out" qreasoneval
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN pip install --no-cache-dir --no-deps -e .

CMD ["sh", "-c", "pytest -q tests && python scripts/reproduce_stats.py > out_stats.txt && python scripts/make_figures.py && mkdir -p out && cp out_stats.txt paper/figures/*.png results/analysis/review_round1/*.csv out/"]
