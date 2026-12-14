#!/bin/bash
# run_r_grid.sh -- the same scale grid as outsemble's reps5, but running the
# ORIGINAL R OUTRIDER package (no outsemble code).
#
#   bash run_r_grid.sh                  # full grid: 4 sizes x 5 reps
#   SIZES=753,1000 REPS=1 bash run_r_grid.sh
#   Q=0 bash run_r_grid.sh              # OUTRIDER's own estimateBestQ
#   ITER=4 CONV=1e-5 bash run_r_grid.sh  # the axolotl pipeline setting (stock early stop)
#
# Defaults mirror yesterday's outsemble grid: 16 threads, 8 iterations, q=42,
# 5 repetitions, sizes 753 / 1000 / 2000 / 5000.
#
# Output per run:
#   $ROOT/S<S>_r_outrider_b<Q>/rep<i>/
#       r_outrider.log   raw R log + /usr/bin/time -v
#       meta.txt         host, R/OUTRIDER versions, matrix size, exit code
#       summary.md       extract_reps5_table.py compatible table
#       bench_r.json     parsed numbers + per-iteration timeline
#
# Afterwards:
#   find $ROOT -name summary.md > r_paths.txt
#   python results/extract_reps5_table.py --list r_paths.txt
#
# Runtime on meidong (16 threads, q=auto, 4 iterations, measured 11-25/26):
#   S=753  19 min | S=5000  3 h 44 min (30.3 GiB peak)
# So a full 5-rep grid is roughly 25-30 h; with Q=42 it is faster (no
# estimateBestQ step and a much smaller q).
set -uo pipefail

SIZES=${SIZES:-753,1000,2000,5000}
REPS=${REPS:-5}
THREADS=${THREADS:-16}
ITER=${ITER:-8}
Q=${Q:-42}                      # 0 = OUTRIDER auto (estimateBestQ)
CONV=${CONV:-0}                 # 0 = run exactly ITER iterations; 1e-5 = stock early stop
WRITE_RESULTS=${WRITE_RESULTS:-1}
KEEP_OUTPUT=${KEEP_OUTPUT:-0}   # 1 = keep norm_counts.txt / results.txt
SEED=${SEED:-20261124}

BASE=/home/xwj/data/work/outsemble
BENCH=$BASE/bench/r
DATA=${DATA:-/home/xwj/data/work/scale_data}
ROOT=${ROOT:-$BASE/results/2026-11-24_scale_bench/r_reps5}
BASE_CTS=${BASE_CTS:-/home/xwj/data/work/cts_WHLBLD_s753_g8719.tsv.gz}
PY=/home/xwj/data/work/pyenv311/bin/python
RS=/home/xwj/micromamba/envs/r4_outrider/bin/Rscript

mkdir -p "$ROOT"
echo "start $(date '+%F %T') host=$(hostname) sizes=$SIZES reps=$REPS threads=$THREADS iter=$ITER q=$Q" \
    >> "$ROOT/driver.log"

# 1. matrices (idempotent, verifies the md5 of S=5000)
$PY "$BENCH/prepare_matrices.py" --sizes "$SIZES" --seed "$SEED" \
    --base "$BASE_CTS" --outdir "$DATA" || exit 1

export OMP_NUM_THREADS=$THREADS
export OPENBLAS_NUM_THREADS=$THREADS
export MKL_NUM_THREADS=$THREADS
export NUMEXPR_NUM_THREADS=$THREADS
export VECLIB_MAXIMUM_THREADS=$THREADS

for S in ${SIZES//,/ }; do
  CTS=$DATA/cts_WHLBLD_s${S}_g8719.tsv
  [ -f "$CTS" ] || { echo "missing $CTS" >&2; exit 1; }
  for i in $(seq 1 "$REPS"); do
    OUT=$ROOT/S${S}_r_outrider_b${Q}/rep${i}
    if [ -f "$OUT/summary.md" ]; then
      echo "skip $OUT (already done)" >> "$ROOT/driver.log"
      continue
    fi
    mkdir -p "$OUT"
    echo "=== $(date '+%F %T') start S=$S rep=$i threads=$THREADS iter=$ITER q=$Q conv=$CONV" \
        >> "$ROOT/driver.log"
    (
      cd "$OUT" || exit 1
      {
        echo "# $(date '+%F %T') host=$(hostname) threads=$THREADS iter=$ITER q=$Q conv=$CONV"
        $RS -e 'cat(R.version.string, "OUTRIDER", as.character(packageVersion("OUTRIDER")), "\n")'
        echo "# counts=$CTS size=$(stat -c%s "$CTS")"
      } > meta.txt 2>&1
      /usr/bin/time -v $RS "$BENCH/outrider_bench.R" "$CTS" norm_counts.txt \
          results.txt "$ITER" "$Q" "$WRITE_RESULTS" "$CONV" > r_outrider.log 2>&1
      rc=$?
      echo "# exit=$rc at $(date '+%F %T')" >> meta.txt
      if [ $rc -eq 0 ]; then
        $PY "$BENCH/make_r_summary.py" --dir "$OUT" --S "$S" --genes 8719 \
            --threads "$THREADS" --iter "$ITER" --q "$Q" --conv "$CONV" >> "$ROOT/driver.log" 2>&1
        if [ "$KEEP_OUTPUT" != "1" ]; then
          rm -f norm_counts.txt results.txt
        fi
      fi
    )
    echo "=== $(date '+%F %T') done rc=$? S=$S rep=$i" >> "$ROOT/driver.log"
  done
done

{
  echo "grid done $(date '+%F %T')"
  find "$ROOT" -name summary.md | sort > "$ROOT/r_paths.txt"
  echo "summary files: $(wc -l < "$ROOT/r_paths.txt")"
} >> "$ROOT/driver.log"

echo "ALL DONE $(date '+%F %T')" >> "$ROOT/driver.log"
tail -5 "$ROOT/driver.log"
echo "next:"
echo "  $PY $BASE/results/extract_reps5_table.py --list $ROOT/r_paths.txt"
