#!/bin/bash
# ly111 parity, with the serial driver's verified output as the reference.
#
# bench/run_cohorts_serial.sh is the authoritative configuration (q = S//5 =
# 22, 16 threads, window 0.1%, pValue inputs).  Comparing against its saved
# matrices shows whether check_parity.py really reproduces that run.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-/home/xwj/data/work/pyenv311/bin/python}
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
export NUMEXPR_NUM_THREADS=16 VECLIB_MAXIMUM_THREADS=16

outdir=tests/test_output/ly111_q22
counts=cts_copy/ly_111/cts_B_s111_g11310.tsv.gz
mkdir -p "$outdir"

# 1) Reproduce the verified serial-driver output (q=22, divisor 5).
"${PY}" tests/check_parity.py \
    --counts "${counts}" \
    --ref-dir results/2026-12-04_cohorts/ly111 \
    --prefix ly111_q22 --q 22 \
    --gen-stage-refs \
    --work "${outdir}/work_driver" \
    --cohort-label "ly111 q22 vs verified driver" \
    --json "${outdir}/parity_ly111.json" \
    --log  "${outdir}/run.log"

# 2) The original axolotl archive: only the same-input AXO rewrite is a
#    meaningful check.  Its stored e2e OUTRIDER fit comes from an older
#    Windows/R build and its archived AXO predates the pValue + 0.1% fix, so
#    e2e is skipped and the AXO reference is regenerated from its matrices.
"${PY}" tests/check_parity.py \
    --counts "${counts}" \
    --ref-dir results/2026-12-03_ly111/oldresult \
    --prefix 000 --q 22 \
    --gen-stage-refs \
    --work "${outdir}/work_axolotl" \
    --axo-script axolotl_script/run_mymethod.py \
    --skip-e2e \
    --cohort-label "ly111 q22 vs axolotl inputs" \
    --json "${outdir}/parity_ly111_axolotl.json" \
    --log  "${outdir}/run_axolotl.log"

# 3) Single and combined panels.
"${PY}" tests/plot_parity_panel_b.py \
    --json "${outdir}/parity_ly111.json" \
    --keys outsingle_z,outsingle_p,outrider_padj,axo \
    -o "${outdir}/panel_multi.png"

# The default four-row layout picks the AXO flavour available for each case:
# e2e axo for the driver reference, same-input axo for the axolotl archive.
"${PY}" tests/plot_parity_panel_b.py \
    --json "${outdir}/parity_ly111.json" "${outdir}/parity_ly111_axolotl.json" \
    -o "${outdir}/panel_combined.png"
