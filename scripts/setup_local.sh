#!/usr/bin/env bash
# UM870 (or any Linux box) setup: CPU PyTorch + project deps.
# Usage: bash scripts/setup_local.sh            # CPU env in .venv
#        bash scripts/setup_local.sh --rocm     # also print the steps for a separate ROCm env
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v uv >/dev/null; then
  echo "Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install -e ".[dev,eval]"

# Use all 8 physical cores of the Ryzen 7 8745H for matmuls.
grep -q OMP_NUM_THREADS .venv/bin/activate || echo 'export OMP_NUM_THREADS=8' >> .venv/bin/activate

echo
echo "Downloading Qwen3.5-0.8B (about 2 GB)..."
hf download Qwen/Qwen3.5-0.8B || huggingface-cli download Qwen/Qwen3.5-0.8B

python scripts/check_env.py
python -m pytest -q tests

if [[ "${1:-}" == "--rocm" ]]; then
  cat <<'EOF'

--- Optional: PyTorch on the Radeon 780M (gfx1103) ---
1. In BIOS, set the iGPU UMA frame buffer to 8-16 GB.
2. Create a separate env so a failure can't break the CPU one:
     uv venv --python 3.12 .venv-rocm && source .venv-rocm/bin/activate
3. Install the gfx1103 PyTorch wheel with the exact command from AMD's current docs:
     https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/inference/vllm.html
   (look for torch[device-gfx1103]; versions change every few weeks)
4. uv pip install -e ".[dev,eval]" && python scripts/check_env.py
   You want: "torch build ROCm ..." and "gpu matmul ok".
5. Then: python scripts/smoke_test.py --device cuda --n 5
EOF
fi
