#!/bin/bash
set -eu
d=round2/final100
exec 9>round2/card$1.lock
flock -n 9 || exit 74
for f in STOP_NIGHT round2/STOP "$d"/{PAUSE,STOP} round2/v5/{PAUSE,STOP}; do test ! -e "$f" || exit 76; done
test -e "$d/approved" || exit 76
test -z "$(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader)" || exit 75
uuid=$(nvidia-smi -i "$1" --query-gpu=uuid --format=csv,noheader)
[[ "$uuid" == GPU-* ]] || exit 76
export CUDA_VISIBLE_DEVICES="$uuid"
source env.sh
export XDG_CACHE_HOME="$PWD/cache_$1" PYTHONPATH="$PWD/round2/v5:$PYTHONPATH" ASP_SEED=0
left=$(( $(cat "$d/deadline") - $(date +%s) - 60 ))
(( left > 180 )) || exit 76
exec timeout -k 15s "${left}s" xvfb-run -a python -u "$d"/evaluate.py spatial --job asp --rank "$1" --world 4
