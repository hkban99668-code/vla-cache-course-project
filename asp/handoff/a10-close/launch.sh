#!/usr/bin/env bash
# Start from the verified A10-V5-80d195f root. Only local weights, single GPU.
set -euo pipefail
cd /workspace/A10-V5-80d195f
test -x env291/bin/python
test -d a10-close
test ! -e a10-close/A10-close-1226.zip
test ! -e /workspace/A10-close-1226.zip
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
test "$(nvidia-smi --query-gpu=name --format=csv,noheader)" = "NVIDIA A10"
test "$(df -BG --output=avail . | tail -1 | tr -dc '0-9')" -ge 5
echo '32915e2c5a01406505ec0a57a7870cf3e4cdd96f9ea77d753f01699da6912b50  a10-close/run_close.py' | sha256sum -c -
export PATH="$PWD/env291/bin:$PATH"
export PYTHONPATH="$PWD/round2/v5:$PWD/fork/src:$PWD/spatial-lib:$PWD"
export CUDA_VISIBLE_DEVICES=0 ASP_SEED=0
export CLOSE_DEADLINE=$(($(date +%s)+5400))
echo "A10_CLOSE_BEGIN $(date -u +%FT%TZ)"
exec timeout -k 15s 5410s xvfb-run -a env291/bin/python -B -u a10-close/run_close.py
