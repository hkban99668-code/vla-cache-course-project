#!/bin/bash
set -eu
d=round2/final100
for i in 0 1 2 3; do
 test ! -e "$d/COMPLETE$i" || continue
 nohup setsid bash "$d/run.sh" "$i" </dev/null >>"$d/card$i.log" 2>&1 &
 echo "$!" > "$d/pid$i"
done
