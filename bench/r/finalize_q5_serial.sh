#!/bin/bash
# finalize_q5_serial.sh -- wait for run_q5_serial.sh, then redraw the figure.
set -uo pipefail
ROOT=/home/xwj/data/work/outsemble/results/2026-12-01_scale_bench
PY=/home/xwj/data/work/pyenv311/bin/python
cd /home/xwj/data/work/outsemble

while ! grep -q "driver done" "$ROOT/serial_driver.log" 2>/dev/null; do
    sleep 60
done

"$PY" bench/r/plot_q5_scaling.py \
    --serial "$ROOT"/serial_S*_b8_tree/rep*/bench_scale.json \
    --out "$ROOT/q5_scaling.png"

for S in 1000 2000 5000; do
    n=$(ls "$ROOT"/serial_S${S}_q*_b8_tree/rep*/bench_scale.json 2>/dev/null | wc -l)
    echo "S=$S reps=$n"
done
echo "finalize done $(date '+%F %T')"
