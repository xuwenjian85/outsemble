#!/bin/bash
# run_q5_grid.sh -- S = 1000/2000/5000, q = S//5, tree LOF, 5 reps.
#
# New result tree: results/2026-12-01_scale_bench/ (old 2026-11-24 data is
# never touched).  Four runs at a time; each run still requests 16 threads.
#
#   nohup bash bench/r/run_q5_grid.sh > results/2026-12-01_scale_bench/driver.out 2>&1 &
#
# Idempotent: a rep with bench_scale.json is skipped, so the driver can be
# restarted after an interruption.  Override SIZES/REPS/JOBS via env if needed.
set -uo pipefail
SELF=$(readlink -f "$0")

PY=/home/xwj/data/work/pyenv311/bin/python
COUNTS=/home/xwj/data/work/cts_WHLBLD_s753_g8719.tsv.gz
MD5=40e76a772f91e82d090f1d584fdfc521
ROOT=/home/xwj/data/work/outsemble/results/2026-12-01_scale_bench
BENCH=/home/xwj/data/work/outsemble/bench/bench_scale.py
SIZES="${SIZES:-1000 2000 5000}"
REPS="${REPS:-5}"
JOBS="${JOBS:-4}"

export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
export NUMEXPR_NUM_THREADS=16 VECLIB_MAXIMUM_THREADS=16

run_one() {
    local S=$1 i=$2
    local q=$((S / 5))
    local out="$ROOT/S${S}_axo_q${q}_b8_tree/rep${i}"
    local log="$ROOT/logs/S${S}_q${q}_rep${i}.log"
    mkdir -p "$out" "$ROOT/logs"
    if [ -f "$out/bench_scale.json" ]; then
        echo "skip  $(date '+%F %T') S=$S q=$q rep=$i (done)" >> "$ROOT/driver.log"
        return 0
    fi
    echo "start $(date '+%F %T') S=$S q=$q rep=$i pid=$$" >> "$ROOT/driver.log"
    "$PY" "$BENCH" \
        --counts "$COUNTS" --samples "$S" --methods axo \
        --q "$q" --threads 16 --iterations 8 \
        --lof-block 8 --lof-engine tree \
        --md5 "$MD5" --seed 20261124 \
        --outdir "$out" > "$log" 2>&1
    local rc=$?
    echo "done  $(date '+%F %T') S=$S q=$q rep=$i rc=$rc" >> "$ROOT/driver.log"
    return $rc
}

if [ "${1:-}" = "--one" ]; then
    run_one "$2" "$3"
    exit $?
fi

mkdir -p "$ROOT"
echo "driver start $(date '+%F %T') sizes='$SIZES' reps=$REPS jobs=$JOBS" >> "$ROOT/driver.log"

# Interleave sizes within each rep so a queue of 4 workers does not put four
# 5k jobs on the machine at the same time.
TASKS=""
for i in $(seq 1 "$REPS"); do
    for S in $SIZES; do
        TASKS="$TASKS$S $i\n"
    done
done

printf "%b" "$TASKS" | xargs -r -P "$JOBS" -n 2 bash "$SELF" --one

echo "driver done  $(date '+%F %T')" >> "$ROOT/driver.log"
