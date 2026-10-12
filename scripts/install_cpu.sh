#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install torch==2.8.0 torchvision==0.23.0 \
  --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -e ".[inference,dev]"
printf '%s\n' 'Installed. Run: source .venv/bin/activate' \
  'Then: robotic-vision download-model'
