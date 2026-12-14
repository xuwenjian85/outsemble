#!/bin/bash
# Toy parity: unrounded OUTSINGLE (stage-1 z, stage-2 p) and the same-input
# AXO rewrite check.
#
# The OUTRIDER fit must see the same BLAS/OpenMP thread caps as
# bench/run_cohorts_serial.sh; check_parity.py now sets these itself (16 by
# default, or --threads N), but exporting them here keeps the shell recipe
# explicit and reproducible.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-/home/xwj/data/work/pyenv311/bin/python}
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
export NUMEXPR_NUM_THREADS=16 VECLIB_MAXIMUM_THREADS=16

outdir=tests/test_output/parity_toy
mkdir -p "$outdir"

# axolotl_script/run_mymethod.py is the original pValue + 0.1% implementation.
# Using it regenerates the same-input AXO reference instead of reading the
# stale toy_small_axo.txt.gz archive (which predates the semantic fix).
"${PY}" tests/check_parity.py --case toy \
    --axo-script axolotl_script/run_mymethod.py \
    --work "${outdir}/work" \
    --json "${outdir}/summary.json" \
    --log  "${outdir}/run.log"

# Default four-row view: both OUTSINGLE stages, the e2e OUTRIDER row (grey
# informational bar; the archive comes from an older R build) and the
# same-input AXO rewrite check (the plotter substitutes axo_ref_inputs).
"${PY}" tests/plot_parity_panel_b.py \
    --json "${outdir}/summary.json" \
    -o "${outdir}/panel.png"

# Full four-bar view, including the informational e2e OUTRIDER/AXO rows.
"${PY}" tests/plot_parity_panel_b.py \
    --json "${outdir}/summary.json" \
    --keys outsingle_z,outsingle_p,outrider_padj,axo \
    -o "${outdir}/panel_e2e.png"
