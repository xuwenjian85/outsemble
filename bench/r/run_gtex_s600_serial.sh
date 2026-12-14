#!/bin/bash
# run_gtex_s600_serial.sh -- full OUTRIDER/OUTSINGLE/AXO analysis for the
# GTEx cohorts with S > 600, at q = S//5, strictly one dataset at a time.
#
#   nohup bash bench/r/run_gtex_s600_serial.sh \
#       > results/2026-12-03_gtex_s600/driver.out 2>&1 &
#
# Idempotent: a cohort whose <prefix>_axo.tsv.gz already exists is skipped.
# Each successful run also (re)builds the event-level HTML report with the
# standalone outsemble_report_fixed.py (global + within-sample ranks).
set -uo pipefail

PY=/home/xwj/data/work/pyenv311/bin/python
CTS=/home/xwj/data/work/outsemble/cts_copy/gtex_processed
ROOT=/home/xwj/data/work/outsemble/results/2026-12-03_gtex_s600
REPORT=/home/xwj/data/work/outsemble/results/2026-10-27_axo_bench/outsemble_report_fixed.py
BUILD=/home/xwj/data/work/outsemble/bench/r/build_cohort_report.py

export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
export NUMEXPR_NUM_THREADS=16 VECLIB_MAXIMUM_THREADS=16

mkdir -p "$ROOT/logs"
META="$ROOT/run_meta.tsv"
if [ ! -f "$META" ]; then
    printf 'cohort\tS\tq\tstart\tend\tseconds\trc\tprefix\n' > "$META"
fi

run_one() {
    local name="$1" genes="$2" S="$3"
    local lower q prefix out log counts start end t0 t1 rc rrc
    lower=$(printf '%s' "$name" | tr '[:upper:]' '[:lower:]')
    q=$((S / 5))
    prefix="${lower}_q${q}"
    out="$ROOT/$name"
    log="$ROOT/logs/${prefix}.log"
    counts="$CTS/cts_${name}_s${S}_g${genes}.tsv.gz"
    mkdir -p "$out"

    if [ -f "$out/${prefix}_axo.tsv.gz" ]; then
        echo "skip  $(date '+%F %T') $name S=$S q=$q (done)" \
            | tee -a "$ROOT/driver.log"
    else
        start=$(date '+%F %T'); t0=$(date +%s)
        echo "start $(date '+%F %T') $name S=$S q=$q prefix=$prefix" \
            | tee -a "$ROOT/driver.log"
        "$PY" -m outsemble axo "$counts" "$out" -q "$q" -t 16 \
            --prefix "$prefix" --top 0 > "$log" 2>&1
        rc=$?
        t1=$(date +%s); end=$(date '+%F %T')
        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
            "$name" "$S" "$q" "$start" "$end" "$((t1 - t0))" "$rc" "$prefix" \
            >> "$META"
        echo "done  $(date '+%F %T') $name rc=$rc wall=$((t1 - t0))s" \
            | tee -a "$ROOT/driver.log"
        if [ "$rc" -ne 0 ]; then
            echo "ERROR $name rc=$rc; see $log" | tee -a "$ROOT/driver.log"
            return "$rc"
        fi
    fi

    # Regenerate every time so an updated report script can be applied.
    "$PY" "$BUILD" --outdir "$out" \
        --output "$out/${prefix}_report.html" \
        --title "$name (S=$S, q=$q) — OUTRIDER / OUTSINGLE / AXO" \
        --report-script "$REPORT" >> "$ROOT/driver.log" 2>&1
    rrc=$?
    echo "report $(date '+%F %T') $name rc=$rrc" | tee -a "$ROOT/driver.log"
    return 0
}

echo "driver start $(date '+%F %T') (strictly serial)" | tee -a "$ROOT/driver.log"
run_one ADPSBQ 13675 648; r1=$?
run_one ARTTBL 12768 653; r2=$?
run_one MSCLSK 11831 802; r3=$?
run_one SKINS  13963 695; r4=$?
echo "driver done  $(date '+%F %T') rcs=$r1,$r2,$r3,$r4" \
    | tee -a "$ROOT/driver.log"
[ $((r1 + r2 + r3 + r4)) -eq 0 ]
