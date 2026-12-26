#!/bin/bash
set -eu
d=round2/close
exec 9>round2/card$1.lock
flock -n 9 || exit 74
test -z "$(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader)" || exit 75
uuid=$(nvidia-smi -i "$1" --query-gpu=uuid --format=csv,noheader)
[[ "$uuid" == GPU-* ]] || exit 76
export CUDA_VISIBLE_DEVICES="$uuid"
source env.sh
export XDG_CACHE_HOME="$PWD/cache_$1" PYTHONPATH="$PWD/round2/v5:$PYTHONPATH" ASP_SEED=0
for pass in 1 2 3; do
 for suite in spatial object goal 10; do
  test ! -e "$d/STOP" && test ! -e "$d/PAUSE" && test ! -e STOP_NIGHT || exit 76
  if [[ "$suite" == 10 && ! -e "$d/10.ready" ]]; then continue; fi
  count=100
  if [[ "$suite" == spatial ]]; then count=228; fi
  if [[ -d "$d/$suite" && $(find "$d/$suite" -name '*.done'|wc -l) -ge "$count" ]]; then continue; fi
  left=$((1798336600 - $(date +%s)))
  (( left > 90 )) || exit 76
  timeout -k 15s "${left}s" xvfb-run -a python -u "$d/evaluate.py" "$suite" --job asp --rank "$1" --world 4 || echo "FAIL $suite $?"
 done
done
