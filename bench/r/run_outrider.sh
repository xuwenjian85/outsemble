#!/bin/bash
# Run the original R OUTRIDER pipeline on a counts TSV with a hard thread cap.
#   bash run_outrider.sh <counts.tsv> <outdir> [threads]
set -uo pipefail
COUNTS=$1
OUTDIR=$2
THREADS=${3:-16}
RS=/home/xwj/micromamba/envs/r4_outrider/bin/Rscript
SCRIPT=/home/xwj/data/work/outsemble/bench/r/outrider_pred.R

mkdir -p "$OUTDIR"
export OMP_NUM_THREADS=$THREADS
export OPENBLAS_NUM_THREADS=$THREADS
export MKL_NUM_THREADS=$THREADS
export NUMEXPR_NUM_THREADS=$THREADS
export VECLIB_MAXIMUM_THREADS=$THREADS

{
  echo "# $(date '+%F %T') host=$(hostname) threads=$THREADS"
  $RS -e 'cat(R.version.string, "OUTRIDER", as.character(packageVersion("OUTRIDER")), "\n")'
  echo "# counts=$(basename $COUNTS) size=$(stat -c%s $COUNTS)"
} > "$OUTDIR/meta.txt" 2>&1

cd "$OUTDIR" || exit 1
/usr/bin/time -v $RS "$SCRIPT" "$COUNTS" norm_counts.txt results.txt > r_outrider.log 2>&1
rc=$?
echo "# exit=$rc at $(date '+%F %T')" >> meta.txt
exit $rc
