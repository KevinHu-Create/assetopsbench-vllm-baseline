#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
command -v nvidia-smi >/dev/null
python3 -c 'import sys; assert (3,11) <= sys.version_info[:2] <= (3,13), "Use Python 3.11–3.13"'
if [[ ! -x .venv-v0102/bin/python ]] || ! .venv-v0102/bin/python -m pip --version >/dev/null 2>&1; then
  if ! python3 -m venv .venv-v0102; then
    python3 -m pip install virtualenv==21.15.9
    python3 -m virtualenv .venv-v0102
  fi
fi
.venv-v0102/bin/python -m pip install -r requirements-gpu-v0102.txt --index-url https://pypi.org/simple
.venv-v0102/bin/python -c 'import torch, xformers, vllm; assert torch.cuda.is_available(); assert vllm.__version__ == "0.10.2"; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0)); print(torch.ones(1, device="cuda") + 1)'
.venv-v0102/bin/python -m task2.patch_t4
.venv-v0102/bin/python -m task2.validate_t4_kernel
TASK2_PYTHON=.venv-v0102/bin/python bash scripts/prepare_original.sh
.venv-v0102/bin/python -m task2.environment --require-gpu --out outputs/environment-v0102.json
