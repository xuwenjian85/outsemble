#!/bin/bash
# run_q5_serial.sh -- finish 5 serial repeats for S = 1000/2000/5000, q = S//5.
#
# Runs strictly one at a time so every rep is uncontended (the 4-way grid in
# S${S}_axo_q${q}_b8_tree/ is a separate, contended series).
# Idempotent: a rep with bench_scale.json is skipped.
#
#   nohup bash bench/r/run_q5_serial.sh > results/2026-12-01_scale_bench/serial_driver.out 2>&1 &
set -uo pipefail

PY=/home/xwj/data/work/pyenv311/bin/python
COUNTS=/home/xwj/data/work/cts_WHLBLD_s753_g8719.tsv.gz
MD5=40e76a772f91e82d090f1d584fdfc521
ROOT=/home/xwj/data/work/outsemble/results/2026-12-01_scale_bench
BENCH=/home/xwj/data/work/outsemble/bench/bench_scale.py
SIZES="${SIZES:-1000 2000 5000}"
REPS="${REPS:-5}"

export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
export NUMEXPR_NUM_THREADS=16 VECLIB_MAXIMUM_THREADS=16

run_one() {
    local S=$1 i=$2
    local q=$((S / 5))
    local out="$ROOT/serial_S${S}_q${q}_b8_tree/rep${i}"
    local log="$ROOT/logs/serial_S${S}_q${q}_rep${i}.log"
    mkdir -p "$out" "$ROOT/logs"
    if [ -f "$out/bench_scale.json" ]; then
        echo "skip  $(date '+%F %T') S=$S q=$q rep=$i (done)" >> "$ROOT/serial_driver.log"
        return 0
    fi
    echo "start $(date '+%F %T') S=$S q=$q rep=$i" >> "$ROOT/serial_driver.log"
    "$PY" "$BENCH" \
        --counts "$COUNTS" --samples "$S" --methods axo \
        --q "$q" --threads 16 --iterations 8 \
        --lof-block 8 --lof-engine tree \
        --md5 "$MD5" --seed 20261124 \
        --outdir "$out" > "$log" 2>&1
    local rc=$?
    echo "done  $(date '+%F %T') S=$S q=$q rep=$i rc=$rc" >> "$ROOT/serial_driver.log"
    return $rc
}

echo "driver start $(date '+%F %T') sizes='$SIZES' reps=$REPS (strictly serial)" >> "$ROOT/serial_driver.log"
for S in $SIZES; do
    for i in $(seq 1 "$REPS"); do
        run_one "$S" "$i"
    done
done
echo "driver done  $(date '+%F %T')" >> "$ROOT/serial_driver.log"
