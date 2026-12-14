#!/bin/bash
# run_q5_formal_whlbld.sh -- formal q = S//5 benchmark for the six-method
# scaling figure (GTEx Whole Blood, 8,719 genes).
#
# Reuses the uncontended q=S//5 outsemble runs already on disk:
#   results/2026-12-03_scale_bench_WHLBLD/serial_S{1000,2000,5000}_q*/b8_tree
# and only computes what is missing:
#   * outsemble S=753, q=150, tree LOF, 5 reps
#   * R OUTRIDER at q=S//5 for S=753/1000/2000/5000 (1 rep by default;
#     REPS_R=3 gives error bars but costs about 2.3 days at 5k)
#   * original OutSingle and AXOLOTL at q=S//5, 5 reps each
#
# Everything is strictly serial: one 16-thread job at a time.  The script is
# idempotent and can be restarted after an interruption.
#
#   nohup bash bench/r/run_q5_formal_whlbld.sh \
#       > results/2026-12-09_scale_bench_q5_formal/driver.out 2>&1 &
#
# Useful overrides:
#   REPS_R=3              # R wall-clock error bars (about 2.3 days at 5k)
#   REPS_OS=1 REPS_R=1 REPS_ORIG=1 SIZES=753   # quick smoke of the new code
#   LEGACY_AXO=1          # use axolotl/run_mymethod.py (legacy 10% padj)
#                         # default uses axolotl_script/run_mymethod.py
#                         # (corrected 0.1% pValue semantics)
#   FORCE_OS=1            # also rerun S>=1000 outsemble instead of reusing
#   FINALIZE=0            # skip the summary + figure at the end
#
# Estimated serial runtime with the defaults (REPS_R=1):
#   outsemble S=753  ~15 min
#   R q=S//5          ~16-18 h  (5k dominates)
#   OutSingle+AXOLOTL ~1.5 h
#   total             ~18-20 h
set -uo pipefail

BASE=/home/xwj/data/work/outsemble
ROOT=${ROOT:-$BASE/results/2026-12-09_scale_bench_q5_formal}
DATA=${DATA:-/home/xwj/data/work/scale_data}
BASE_CTS=${BASE_CTS:-/home/xwj/data/work/cts_WHLBLD_s753_g8719.tsv.gz}
MD5=${MD5:-40e76a772f91e82d090f1d584fdfc521}
GENES=${GENES:-8719}

PY=/home/xwj/data/work/pyenv311/bin/python
PY312=/home/xwj/micromamba/envs/py3.12/bin/python
RS=/home/xwj/micromamba/envs/r4_outrider/bin/Rscript
BENCH=$BASE/bench/r
AXO_SCRIPT=${AXO_SCRIPT:-$BASE/axolotl_script/run_mymethod.py}
if [ "${LEGACY_AXO:-0}" = "1" ]; then
    AXO_SCRIPT=/home/xwj/data/work/axolotl/run_mymethod.py
fi

SIZES=${SIZES:-753,1000,2000,5000}
REPS_OS=${REPS_OS:-5}
REPS_R=${REPS_R:-1}
REPS_ORIG=${REPS_ORIG:-5}
THREADS=${THREADS:-16}
ITER=${ITER:-8}
CONV=${CONV:-0}
SEED=${SEED:-20261124}
FORCE_OS=${FORCE_OS:-0}
FINALIZE=${FINALIZE:-1}

mkdir -p "$ROOT/logs" "$ROOT/outsemble" "$ROOT/r" \
         "$ROOT/orig/outsingle" "$ROOT/orig/axolotl"

log() {
    echo "$(date '+%F %T') $*" | tee -a "$ROOT/driver.log"
}

export PYTHONPATH="$BASE:${PYTHONPATH:-}"
export OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS
export MKL_NUM_THREADS=$THREADS NUMEXPR_NUM_THREADS=$THREADS
export VECLIB_MAXIMUM_THREADS=$THREADS

log "start host=$(hostname) sizes=$SIZES reps_os=$REPS_OS reps_r=$REPS_R reps_orig=$REPS_ORIG iter=$ITER axo=$AXO_SCRIPT"

# 1. Matrices: S=753 is the real matrix, S>=1000 is the shared bootstrap +
#    Poisson resample (seed 20261124), byte-identical to the outsemble batch.
$PY "$BENCH/prepare_matrices.py" --sizes "$SIZES" --base "$BASE_CTS" \
    --outdir "$DATA" --seed "$SEED" >> "$ROOT/driver.log" 2>&1 \
    || { log "prepare_matrices failed"; exit 1; }

for S in ${SIZES//,/ }; do
    q=$((S / 5))
    CTS=$DATA/cts_WHLBLD_s${S}_g${GENES}.tsv
    GCTS=$DATA/cts_WHLBLD_s${S}_g${GENES}.gene.tsv
    [ -f "$CTS" ] || { log "missing $CTS"; exit 1; }
    if [ ! -s "$GCTS" ]; then
        awk 'BEGIN{FS=OFS="\t"} NR==1{sub(/^\t/,"Gene\t")}1' \
            "$CTS" > "$GCTS"
        log "gene-headed copy $GCTS"
    fi

    # 2. outsemble: only S=753 is missing from the q5 batch.
    if [ "$S" -eq 753 ] || [ "$FORCE_OS" = "1" ]; then
        OROOT=$ROOT/outsemble/S${S}_axo_q${q}_b8_tree
        for i in $(seq 1 "$REPS_OS"); do
            OUT=$OROOT/rep$i
            mkdir -p "$OUT"
            if [ -f "$OUT/bench_scale.json" ]; then
                log "skip outsemble S=$S q=$q rep=$i"
                continue
            fi
            log "outsemble S=$S q=$q rep=$i start"
            "$PY" "$BASE/bench/bench_scale.py" \
                --counts "$BASE_CTS" --samples "$S" --methods axo \
                --q "$q" --threads "$THREADS" --iterations "$ITER" \
                --lof-block 8 --lof-engine tree \
                --md5 "$MD5" --seed "$SEED" --outdir "$OUT" \
                > "$ROOT/logs/outsemble_S${S}_q${q}_rep${i}.log" 2>&1
            log "outsemble S=$S q=$q rep=$i rc=$?"
        done
    fi

    # 3. R OUTRIDER at q=S//5.  Rep 1 also feeds the two Python stages.
    RROOT=$ROOT/r/S${S}_r_outrider_q${q}
    for i in $(seq 1 "$REPS_R"); do
        D=$RROOT/rep$i
        mkdir -p "$D"
        if [ -f "$D/bench_r.json" ]; then
            log "skip R S=$S q=$q rep=$i"
            continue
        fi
        log "R S=$S q=$q rep=$i start"
        (
            cd "$D" || exit 1
            {
                echo "# $(date '+%F %T') host=$(hostname) threads=$THREADS iter=$ITER q=$q conv=$CONV"
                $RS -e 'cat(R.version.string, "OUTRIDER", as.character(packageVersion("OUTRIDER")), "\n")'
                echo "# counts=$CTS size=$(stat -c%s "$CTS")"
            } > meta.txt 2>&1
            /usr/bin/time -v $RS "$BENCH/outrider_bench.R" "$CTS" \
                norm_counts.txt results.txt "$ITER" "$q" 1 "$CONV" \
                > r_outrider.log 2>&1
            rc=$?
            echo "# exit=$rc at $(date '+%F %T')" >> meta.txt
            if [ $rc -eq 0 ]; then
                "$PY" "$BENCH/make_r_summary.py" --dir "$D" --S "$S" \
                    --genes "$GENES" --threads "$THREADS" --iter "$ITER" \
                    --q "$q" --conv "$CONV" >> "$ROOT/driver.log" 2>&1
                if [ "$i" -eq 1 ]; then
                    "$PY312" "$BENCH/prep_outrider_wide.py" \
                        "$D/results.txt" "$GCTS" > "$D/prep.log" 2>&1
                    echo "# prep exit=$? at $(date '+%F %T')" >> meta.txt
                else
                    rm -f results.txt
                fi
                rm -f norm_counts.txt
            fi
            exit $rc
        )
        log "R S=$S q=$q rep=$i rc=$?"
    done

    # 4. Original Python stages, all reading the identical R rep-1 output.
    RO=$RROOT/rep1/results.txt
    if [ ! -s "$RO" ]; then
        log "missing R output $RO; skipping OutSingle/AXOLOTL S=$S"
        continue
    fi
    # Recover an interrupted prep step: results.txt is still the long table
    # when it starts with geneID, so the wide matrices can be rebuilt without
    # rerunning R.  If it is already wide, R has to be rerun.
    if [ ! -s "${RO}_pValue.gz" ]; then
        if head -1 "$RO" | grep -q "geneID"; then
            log "recover prep S=$S q=$q"
            "$PY312" "$BENCH/prep_outrider_wide.py" "$RO" "$GCTS" \
                > "$RROOT/rep1/prep.log" 2>&1
            log "recover prep S=$S rc=$?"
        else
            log "WARNING: $RO is wide but has no _pValue.gz; rerun R S=$S"
            continue
        fi
    fi
    for i in $(seq 1 "$REPS_ORIG"); do
        O=$ROOT/orig/outsingle/S$S/rep$i
        mkdir -p "$O"
        if [ ! -s "$O/stage.json" ]; then
            log "OutSingle S=$S q=$q rep=$i start"
            "$PY312" "$BENCH/outsingle_stage.py" --cts "$GCTS" \
                --out "$O/outsingle.txt" --logdir "$O" \
                --json "$O/stage.json" > "$O/wrapper.log" 2>&1
            rc=$?
            if [ $rc -ne 0 ]; then
                log "OutSingle S=$S rep=$i failed rc=$rc"
                continue
            fi
            "$PY312" "$BENCH/make_orig_summary.py" --kind r_outsingle \
                --dir "$O" --S "$S" --threads "$THREADS" --iter "$ITER" \
                --q "$q" --json "$O/stage.json" >> "$ROOT/driver.log" 2>&1
        fi

        A=$ROOT/orig/axolotl/S$S/rep$i
        mkdir -p "$A"
        if [ ! -s "$A/summary.md" ]; then
            log "AXOLOTL S=$S q=$q rep=$i start"
            /usr/bin/time -v "$PY312" "$AXO_SCRIPT" "$O/outsingle.txt" \
                "$RO" "$A/axo.txt.gz" > "$A/run.log" 2>&1
            rc=$?
            if [ $rc -ne 0 ]; then
                log "AXOLOTL S=$S rep=$i failed rc=$rc"
                continue
            fi
            "$PY312" "$BENCH/make_orig_summary.py" --kind orig_axolotl \
                --dir "$A" --S "$S" --threads "$THREADS" --iter "$ITER" \
                --q "$q" --log "$A/run.log" >> "$ROOT/driver.log" 2>&1
            [ "${KEEP_OUTPUT:-0}" = "1" ] || rm -f "$A/axo.txt.gz"
        fi
    done
    [ "${KEEP_OUTPUT:-0}" = "1" ] || rm -f "$ROOT"/orig/outsingle/S$S/rep*/outsingle.txt
done

if [ "$FINALIZE" = "1" ]; then
    log "finalize: summary + figure"
    "$PY" "$BENCH/make_q5_formal_summary.py" \
        --root "$ROOT" \
        --outsemble-root "$ROOT/outsemble" \
        --reuse-root "$BASE/results/2026-12-03_scale_bench_WHLBLD" \
        --r-root "$ROOT/r" --orig-root "$ROOT/orig" \
        --out-prefix "$ROOT/outsemble_methods_q5" \
        >> "$ROOT/driver.log" 2>&1
    rc=$?
    log "summary rc=$rc"
    if [ $rc -eq 0 ]; then
        "$PY" "$BENCH/plot_method_curves.py" \
            --summary "$ROOT/outsemble_methods_q5_summary.csv" \
            --out "$ROOT/outsemble_methods_curves.png" \
            --q-label "q=S/5" >> "$ROOT/driver.log" 2>&1
        log "figure rc=$?"
    fi
fi

echo "ALL DONE $(date '+%F %T')" | tee -a "$ROOT/driver.log"
touch "$ROOT/DONE"
tail -5 "$ROOT/driver.log"
