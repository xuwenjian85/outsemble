#!/bin/bash
# run_orig_python.sh -- benchmark the ORIGINAL python implementations of
# OUTSINGLE and AXOLOTL from /home/xwj/data/work/axolotl on the same
# GTEx Whole Blood matrices used by reps5.
#
# Pipeline (same scripts and arguments as axolotl/outsingle.sh, axo.sh and
# parse_axo_directly.py):
#
#   R OUTRIDER  (r4_outrider, q=42, 8 iterations)   once per size
#     -> prep_outrider_wide.py                      (padj / normcounts / zScore)
#   per rep:
#     outsingle_stage.py  = outsingle.py's 4 steps  (py3.12)
#     run_mymethod.py     = original AXOLOTL        (py3.12)
#
# The R stage is deterministic and only produces the input of the two python
# stages, so it runs once per size (5 reps reuse identical inputs); the two
# python stages run 5 independent times each.  This is stated in the summary.
#
#   bash run_orig_python.sh                  # full grid, ~? h
#   SIZES=753 REPS=1 bash run_orig_python.sh # smoke
#   SIZES=111 REPS=1 Q=22 ITER=8 \
#     COUNTS=/path/cts.tsv.gz GCTS_OVERRIDE=/path/cts.gene.tsv \
#     ROOT=/path/out KEEP_OUTPUT=1 bash run_orig_python.sh
set -uo pipefail

SIZES=${SIZES:-753,1000,2000,5000}
REPS=${REPS:-5}
THREADS=${THREADS:-16}
Q=${Q:-42}
ITER=${ITER:-8}
# Optional single-matrix override (e.g. a non-WHLBLD dataset); when set,
# SIZES is only used as the output label.
COUNTS=${COUNTS:-}
GCTS_OVERRIDE=${GCTS_OVERRIDE:-}

BASE=/home/xwj/data/work/outsemble
DATA=${DATA:-/home/xwj/data/work/scale_data}
AXO=/home/xwj/data/work/axolotl
ROOT=${ROOT:-$BASE/results/2026-11-24_scale_bench/orig_py}
PY312=/home/xwj/micromamba/envs/py3.12/bin/python
RSCRIPT=/home/xwj/micromamba/envs/r4_outrider/bin/Rscript
BENCH=$BASE/bench/r

mkdir -p "$ROOT"
echo "start $(date '+%F %T') host=$(hostname) sizes=$SIZES reps=$REPS threads=$THREADS q=$Q iter=$ITER" \
    >> "$ROOT/driver.log"

# thread caps: the python stages are mostly single-threaded, the R stage is not
export OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS
export MKL_NUM_THREADS=$THREADS NUMEXPR_NUM_THREADS=$THREADS

for S in ${SIZES//,/ }; do
  if [ -n "$COUNTS" ]; then
    CTS=$COUNTS
    GCTS=${GCTS_OVERRIDE:-${COUNTS%.gz}.gene.tsv}
  else
    CTS=$DATA/cts_WHLBLD_s${S}_g8719.tsv
    GCTS=$DATA/cts_WHLBLD_s${S}_g8719.gene.tsv
  fi
  [ -f "$CTS" ] || { echo "missing $CTS" >&2; exit 1; }
  # postprocess() reads the counts with index_col='Gene'
  if [ ! -s "$GCTS" ]; then
    if [ "${CTS##*.}" = "gz" ]; then
      zcat "$CTS" | awk 'BEGIN{FS=OFS="\t"} NR==1{sub(/^\t/,"Gene\t")}1' > "$GCTS"
    else
      awk 'BEGIN{FS=OFS="\t"} NR==1{sub(/^\t/,"Gene\t")}1' "$CTS" > "$GCTS"
    fi
    echo "$(date '+%F %T') gene-headed copy $GCTS" >> "$ROOT/driver.log"
  fi
  echo "$(date '+%F %T') S=$S counts=$CTS gene_tsv=$GCTS q=$Q iter=$ITER" \
      >> "$ROOT/driver.log"

  RO=$ROOT/outrider/S$S
  mkdir -p "$RO"
  if [ ! -s "$RO/res.txt_normcounts.gz" ]; then
    echo "=== $(date '+%F %T') R OUTRIDER S=$S" >> "$ROOT/driver.log"
    /usr/bin/time -v $RSCRIPT "$BENCH/outrider_bench.R" "$GCTS" \
        "$RO/norm.txt" "$RO/res.txt" "$ITER" "$Q" 1 0 > "$RO/r.log" 2>&1
    rc=$?
    echo "# R exit=$rc at $(date '+%F %T')" >> "$RO/meta.txt"
    [ $rc -eq 0 ] || { echo "R failed S=$S" >> "$ROOT/driver.log"; exit 1; }
    echo "=== $(date '+%F %T') prep wide S=$S" >> "$ROOT/driver.log"
    $PY312 "$BENCH/prep_outrider_wide.py" "$RO/res.txt" "$GCTS" \
        > "$RO/prep.log" 2>&1 || { echo "prep failed S=$S" >> "$ROOT/driver.log"; exit 1; }
    # keep the raw long table for checks (5k: ~5 GB) -- drop it afterwards
    rm -f "$RO/res.txt_rawlong" "$RO/norm.txt"
  fi

  for i in $(seq 1 "$REPS"); do
    O=$ROOT/outsingle/S$S/rep$i
    mkdir -p "$O"
    if [ ! -s "$O/summary.md" ]; then
      echo "=== $(date '+%F %T') OUTSINGLE S=$S rep=$i" >> "$ROOT/driver.log"
      $PY312 "$BENCH/outsingle_stage.py" --cts "$GCTS" \
          --out "$O/outsingle.txt" --logdir "$O" --json "$O/stage.json" \
          > "$O/wrapper.log" 2>&1
      rc=$?
      if [ $rc -ne 0 ]; then
        echo "outsingle failed S=$S rep=$i" >> "$ROOT/driver.log"
        continue
      fi
      $PY312 "$BENCH/make_orig_summary.py" --kind r_outsingle --dir "$O" \
          --S "$S" --threads "$THREADS" --iter "$ITER" --q "$Q" \
          --json "$O/stage.json" >> "$ROOT/driver.log" 2>&1
    fi

    A=$ROOT/axolotl/S$S/rep$i
    mkdir -p "$A"
    if [ ! -s "$A/summary.md" ]; then
      echo "=== $(date '+%F %T') AXOLOTL S=$S rep=$i" >> "$ROOT/driver.log"
      /usr/bin/time -v $PY312 "$AXO/run_mymethod.py" "$O/outsingle.txt" \
          "$RO/res.txt" "$A/axo.txt.gz" > "$A/run.log" 2>&1
      rc=$?
      if [ $rc -ne 0 ]; then
        echo "axolotl failed S=$S rep=$i (rc=$rc)" >> "$ROOT/driver.log"
        continue
      fi
      $PY312 "$BENCH/make_orig_summary.py" --kind orig_axolotl --dir "$A" \
          --S "$S" --threads "$THREADS" --iter "$ITER" --q "$Q" \
          --log "$A/run.log" >> "$ROOT/driver.log" 2>&1
      [ "${KEEP_OUTPUT:-0}" = "1" ] || rm -f "$A/axo.txt.gz"
    fi
  done
  # outsingle outputs are per rep; free them once the AXO run consumed them
  [ "${KEEP_OUTPUT:-0}" = "1" ] || rm -f "$ROOT"/outsingle/S$S/rep*/outsingle.txt
done

{
  echo "grid done $(date '+%F %T')"
  find "$ROOT" -name summary.md | sort > "$ROOT/orig_paths.txt"
  echo "summary files: $(wc -l < "$ROOT/orig_paths.txt")"
} >> "$ROOT/driver.log"
echo "ALL DONE $(date '+%F %T')" >> "$ROOT/driver.log"
tail -3 "$ROOT/driver.log"
