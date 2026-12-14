# Development notes (not published)

Detailed parity measurements, timings, test recipes and provenance kept out
of README.md, which is the PyPI project description. Nothing in this file is
included in the sdist or wheel.

On the lab server:

```bash
export OPENBLAS_NUM_THREADS=16 OMP_NUM_THREADS=16
OUTSEMBLE_PYENV=/home/xwj/data/work/pyenv311 \
  /home/xwj/data/work/pyenv311/bin/python -m pip install \
  --no-build-isolation /home/xwj/data/work/outsemble
outsemble info
```
## Parity with axolotl

> **Note (2026-12-04)**: AXO now follows the original `run_mymethod.py`
> semantics: OUTRIDER **p-value** input and a **0.1%** `devi` window. The AXO
> rows below were measured with the earlier GitHub semantics (`padj` + 10%);
> they are kept as historical numbers. The corrected implementation matches
> the original algorithm cell-for-cell on the same inputs (ly111:
> 0 / 1,255,410 cells differ), see
> `results/2026-12-03_ly111/AXO_FIX.md`.

Measured on the server (`pyenv311`, numpy 2.4, scipy 1.17, 16 BLAS threads).
The big reference is 20,000 × 128; the toy reference is the bundled
`toy_small.tsv` (1,000 × 128).

| Check (big) | Result |
|---|---|
| OUTSINGLE stage-1 z vs original, unrounded | max abs `2.66e-15` |
| OUTSINGLE stage-2 p vs original, unrounded | max abs `1.36e-13` |
| AXO, same rounded inputs as the reference | **0 / 2,560,000 cells differ** |
| End-to-end OUTRIDER padj | max abs `8.27e-07` (5 / 2,560,000 cells) |
| End-to-end OUTSINGLE p | max abs `1.36e-13` |
| End-to-end AXO (rounded to 2 dp) | **1 / 2,560,000 cells differ by 0.01** |

The single AXO cell is a downstream effect of the benchmark's synthetic
`normcounts` file: the big reference generator wrote `counts / sizeFactors`,
while real OUTRIDER writes `counts(ods, normalized = TRUE)` (see below). With
the reference inputs, AXO is exact. The padj residual is toolchain-level: the
reference was produced with the prebuilt `outrider_lite` extension, while this
package rebuilds the same kernels during installation; 5 of 2.56M p-values
move by <1e-6, which is far below the 3-decimal precision of the output files
and leaves AXO unchanged.

Toy (`toy_small`) results:

| Check | Result |
|---|---|
| OUTSINGLE stage-1 z | max abs `1.73e-14` |
| OUTSINGLE stage-2 p | max abs `6.03e-14` |
| AXO with the reference's rounded inputs | 38 / 128,000 cells differ, max `0.06` |
| End-to-end | 12 iterations vs 15 in R; padj 150 / 128,000 cells differ, AXO rho `0.9976` |

The toy end-to-end difference is the **fit**, not the rewrites: OUTRIDER's
iteration count on that small matrix depends on convergence details, and a
12-vs-15-iteration fit changes low-count p-values and consequently AXO. On the
big cohort the fit converges to the same solution (15 iterations, padj
bit-identical). The 38-cell AXO component difference comes from LOF
tie-breaking on the reference's 3-decimal-quantized inputs; continuous big
inputs match exactly.

## Timing (20k × 128, 16 threads, writes included)

| Command | Stage computation | Wall incl. writes | Peak RSS | R / original |
|---|---|---|---|---|
| `outsemble outsingle` | 0.38 s | **7.3 s** (6.8 s write) | 0.33 GB | ~80 s |
| `outsemble outrider` | 27.7 s | **39.8 s** (12.0 s write) | 0.82 GB | ~464 s |
| `outsemble axo` | 29.0 + 0.43 + 20.8 s | **68.0 s** (17.6 s write) | 0.82 GB | ~656 s |

Run-to-run variation on the shared server is about ±6 s for the full pipeline
(earlier runs took 57–62 s; the write step varies with load). The original AXO
alone needed ~7.1 GB for its 20k × 20k correlation matrix; `outsemble axo`
peaks at 0.82 GB. The write step uses gzip level 1 (level 9 took 54 s and saved
only ~10% of the file size).

## Differences from the axolotl shell pipeline

These are intentional and documented so that numbers can be interpreted:

1. **No `filterExpression`.** axolotl filters genes with low counts before the
   OUTRIDER fit; `outsemble` fits all input genes. Filter upstream if you need
   the exact axolotl gene set.
2. **`normcounts` follows the R accessor**, not `counts / sizeFactors`:
   `K / pmax(normF, 0.5) * exp(mean(log(pmax(normF, 0.5))))`
   (`OUTRIDER:::counts.OutriderDataSet`). This is what `run_mymethod.py`
   consumes in the real pipeline. The big benchmark reference was generated
   with `K / sf` for convenience, which is why its `normcounts` column differs
   (rho 0.91, max 149) while AXO still agrees to one cell.
3. **OUTSINGLE's transpose pass is skipped** by default. The original writes
   `-t-zs` matrices that `outsingle.py` never reads; pass `transpose=True` to
   `outsingle_z`, or `--transpose` / `outsingle.transpose: true`, to compute
   and write `<prefix>_outsingle_t_z.tsv.gz` (samples × genes).
4. **OPTHT rank is clamped to ≥ 1.** The original raises
   `zero-size array to reduction` when no singular value exceeds the cutoff
   (this happens on the big matrix).
5. **`full_matrices=False`** for both SVDs, avoiding 2 × 3.2 GB of unused
   `U`/`VT` storage. All per-row loops are vectorised, and the size-factor
   geometric mean uses `exp(mean(log()))` instead of an mpmath loop
   (relative difference ~1e-15).
6. **AXO exact-zero correlations** are replaced with seeded `U(0, 1e-3)`
   samples, mirroring `np.random.uniform` in the original. Values are rounded
   to 2 decimals only when written, matching axolotl.
7. **Output formatting:** matrices use `%.6g`; AXO uses `%.2f`. gzip defaults
   to level 1 for speed.

## Tests and benchmarks

```bash
# CLI method/output-contract checks on the toy set
... tests/check_cli_methods.py

# YAML config + report checks (no native extension required)
... tests/check_config_report.py

# parity against the toy and/or big references
... tests/check_parity.py --case all

# 20k x 128 benchmark per method, writes + peak RSS
... bench/bench_big.py --counts /tmp/axo_bench/big.tsv \
    --outdir /tmp/outsemble_bench --method axo \
    --json /tmp/outsemble_bench/bench.json
```

The parity/benchmark scripts use the server's reference paths by default;
`OUTSEMBLE_TOY` (toy counts) and `OUTSEMBLE_REF_PY` (interpreter for the
original OUTSINGLE reference scripts) override them.

### Parity checks on an arbitrary dataset

`tests/check_parity.py` accepts any dataset that has an axolotl reference
directory.  It auto-detects the usual names for `--prefix P`::

    P_outrider.txt.gz                  padj
    P_outrider.txt.gz_pValue.gz        OUTRIDER pValue (required by AXO)
    P_outrider.txt.gz_normcounts.gz    counts(normalized = TRUE)
    P_outrider.txt.gz_zScore.gz        OUTRIDER z-score
    P_outsingle.txt.gz                 OUTSINGLE p-values
    P_axo.txt.gz                       AXO reference

Outsemble's own `*_outrider_pvalue.tsv.gz`/`*_outsingle_p.tsv.gz` names and
the older `P*mymethod*res*.txt[.gz]` layout are also discovered.

```bash
# arbitrary dataset, same-input AXO check only
python tests/check_parity.py \
    --counts cts_copy/ly_111/cts_B_s111_g11310.tsv.gz \
    --ref-dir results/2026-12-03_ly111/oldresult \
    --prefix 000 \
    --axo-script axolotl_script/run_mymethod.py \
    --skip-e2e

# full pipeline against the verified serial-driver output (recommended)
python tests/check_parity.py \
    --counts cts_copy/ly_111/cts_B_s111_g11310.tsv.gz \
    --ref-dir results/2026-12-04_cohorts/ly111 \
    --prefix ly111_q22 --q 22

# only print the resolved reference paths
python tests/check_parity.py --counts ... --ref-dir ... --prefix 000 --list-refs

# machine-readable summary + Figure 1B style panel
python tests/check_parity.py --case toy --json parity_toy.json
python tests/plot_parity_panel_b.py --json parity_toy.json -o parity_toy.png

# stack several datasets into one figure; --keys selects the entries
python tests/plot_parity_panel_b.py \
    --json parity_toy.json parity_ly111.json \
    --keys outsingle_z,outsingle_p,axo_ref_inputs,outrider_padj,axo \
    -o parity_panel_multi.png
```

The ready-made recipes are `tests/check_parity_toy.sh` and
`tests/check_parity_example.sh`; both run from any directory and write into
`tests/test_output/`.

**Thread caps matter.**  The OUTRIDER autoencoder is sensitive to the
BLAS/OpenMP thread count: on ly111 q22 the same code fits in 12 iterations
with 16 threads (matching `bench/run_cohorts_serial.sh`) but 14 iterations and
a visibly different matrix when the caps are unset.  `check_parity.py` now
exports `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`,
`NUMEXPR_NUM_THREADS` and `VECLIB_MAXIMUM_THREADS` from `--threads` (default
16) *before* importing numpy; the shell recipes also export them explicitly.

Reference files can be overridden individually with `--padj-ref`,
`--pvalue-ref`, `--normcounts-ref`, `--zscore-ref`, `--outsingle-ref` and
`--axo-ref`.  `--stage1/--stage2` add the unrounded OUTSINGLE check, and
`--gen-stage-refs` runs the original OUTSINGLE scripts to create them (toy
does this automatically).

**Stored `*_axo.txt.gz` files can be stale** — they may not correspond to the
pValue/normcounts matrices sitting next to them, and the toy/ly111 files
predate the pValue + 0.1% semantic fix.  The toy preset therefore regenerates
the reference by default with `axolotl_script/run_mymethod.py`; for any other
dataset pass `--axo-script axolotl_script/run_mymethod.py`.  This is the only
meaningful test of the AXO rewrite.  With a fresh reference both toy and
ly111 match exactly (0 rounded cells differ; 128,000 and 1,255,410 cells
respectively).

**End-to-end vs same-input.**  `axo_ref_inputs` feeds the original AXO
algorithm the bit-identical reference matrices and isolates the rewrite; the
`axo` entry runs the whole outsemble pipeline and also reflects OUTRIDER fit
differences.  Old axolotl archives can differ in the last autoencoder
iteration even when the same-input AXO and the unrounded OUTSINGLE stages
match to machine precision.  For a reproducible end-to-end check, compare
against the serial driver's own output
(`results/2026-12-04_cohorts/...`), as `check_parity_example.sh` does.  With
that reference the only differences are the TSV files' 6-significant-digit
rounding (e2e padj/pValue/OUTSINGLE `5e-7`, AXO `0`).

`--strict` exits 1 on hard failures (unrounded OUTSINGLE or same-input AXO);
`--tol` (default `1e-8`) and `--axo-cells` (default `0`) set the allowances.
The `--case big` preset still points at `/tmp/axo_bench`, which may be cleaned
up; override it with `OUTSEMBLE_BIG_COUNTS`/`OUTSEMBLE_BIG_REF` or plain
`--counts/--ref-dir`.

Big-cohort provenance and the original-vs-optimised analysis live in
`results/2026-10-27_axo_bench/`.
