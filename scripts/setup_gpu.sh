#!/usr/bin/env bash
# Kaggle (2x T4) or a rented NVIDIA GPU. vLLM brings its own matching torch, so install it first.
# Usage (from the repo root): bash scripts/setup_gpu.sh
set -euo pipefail
cd "$(dirname "$0")/.."

pip install -q -U pip
pip install -q -U vllm
pip install -q -e ".[dev]" math-verify

# Kaggle: log in to Hugging Face with the token from Secrets, if one is set.
# (Qwen3.5-0.8B is public, so this is optional; it avoids download rate limits.)
python - <<'EOF'
try:
    from kaggle_secrets import UserSecretsClient
    from huggingface_hub import login
    login(token=UserSecretsClient().get_secret("HF_TOKEN"))
    print("Logged in to Hugging Face from Kaggle secrets")
except Exception:
    pass
EOF

python scripts/check_env.py
echo
echo "Next (anchor smoke run): python scripts/run_eval.py --model r1-distill-qwen-1.5b --dataset math500 --n 20 --max-new-tokens 4096 --tag smoke"
echo "(T4 has no bfloat16; use float16. On an RTX 4090 or L4 you can use --dtype bfloat16.)"
