# outsemble

`outsemble` runs the axolotl outlier pipeline — **OUTRIDER → OUTSINGLE → AXO** —
in a single Python package, without R, conda environments or intermediate CSV
round-trips. One executable, `outsemble`, can run any one method on its own or
all three together.

The OUTRIDER core is bundled as `outsemble._outrider` (formerly the separate
`outrider_lite` package), so a single install provides all three methods.

## Methods

| Method | What runs | Implementation |
|---|---|---|
| `outrider` | OUTRIDER only | bundled `outsemble._outrider` (C++/pybind11) |
| `outsingle` | OUTSINGLE only | `outsemble.outsingle` (vectorised numpy/scipy) |
| `axo` | OUTRIDER + OUTSINGLE + AXO | both of the above + `outsemble.axo` |

AXO needs both other methods, so `axo` runs all three; there is no AXO-only
mode. Everything stays in memory: OUTRIDER's `padj`, the normalized counts,
the OUTSINGLE p-values and the AXO scores are `numpy` arrays handed from one
stage to the next.

## Install

Prebuilt wheels are published for CPython 3.10–3.13 on Linux
(`manylinux2014_x86_64`, glibc ≥ 2.17). They are self-contained: OpenBLAS is
bundled and the extension uses a relative RPATH, so no compiler, OpenBLAS or
Armadillo is needed on the target machine.

```bash
pip install outsemble
```

From a source tree, the native extension is compiled during installation and
needs a C/C++ compiler, OpenMP, OpenBLAS and the Armadillo headers:

```bash
pip install .
```

If those libraries live in a conda/micromamba prefix instead of the active
interpreter, point at it:

```bash
OUTSEMBLE_PYENV=/path/to/prefix pip install --no-build-isolation .
```

Runtime requirements: Python ≥ 3.10, `numpy`, `scipy`, `pandas`, `pyyaml`.

## Usage

### CLI

```bash
# OUTRIDER only -> padj/pvalue/zscore/normcounts
outsemble outrider counts.tsv results/

# OUTSINGLE only -> z-score/p-value (add --transpose for the t-pass matrix)
outsemble outsingle counts.tsv results/

# all three -> every outrider/outsingle file plus the AXO score
outsemble axo counts.tsv results/

# same with an explicit method flag
outsemble run counts.tsv results/ -m axo

# legacy shorthand, equivalent to `outsemble axo`
outsemble counts.tsv results/

# environment/extension check
outsemble info

# build an interactive HTML report from existing outputs
outsemble report results/ -o results/report.html
```

Options:

```text
-c/--config YAML  run configuration (paths + per-method parameters)
-q/--q            OUTRIDER encoding dimension (default: n_samples // 3)
-t/--threads      OUTRIDER threads (default: 16)
--transpose       also write the OUTSINGLE transpose pass (samples × genes)
--percent         top correlated-gene window for AXO devi, in percent
                  (default: 0.1 = 0.1%, matching original AXOLOTL)
--neighbors       LOF neighbours (default: 20)
--seed            AXO tie-breaking seed (default: 0)
--top N           show the N most outlying AXO cells (default: 5, 0=off)
--html            write an interactive report after the run
--html-output F   report path (default: <outdir>/<prefix>_report.html)
--report-top N    event rows initially rendered in the report (default: 200)
--prefix          output basename (default: input basename)
--quiet           less logging
```

`outdir` is required; every run writes its result files.

### YAML configuration

`--config` accepts a YAML file with global defaults and per-method sections:

```yaml
counts: counts.tsv        # aliases: input, counts_path
outdir: results           # aliases: output_dir
method: axo               # used by `run` / the bare shorthand
prefix: big               # optional; default = input basename
threads: 16               # default OUTRIDER thread count

outrider:
  q: 42
  threads: 16
outsingle:
  transpose: false
axo:
  percent: 0.1
  n_neighbors: 20
  seed: 0
  block: 32
  lof_block: 256
  replace_zeros: true

html: true
report:
  output: results/report.html
  top: 200
  title: big cohort
```

Relative `counts`, `outdir` and `report.output` paths are resolved relative to
the YAML file. Unknown keys, wrong types and out-of-range values are rejected
rather than ignored. Use it with any method subcommand:

```bash
outsemble run --config run.yaml
outsemble outsingle --config run.yaml       # force OUTSINGLE
outsemble --config run.yaml counts.tsv out/ # CLI paths win
```

To sweep parameters in one invocation, add per-run overrides; `name` becomes
the output prefix:

```yaml
counts: counts.tsv
outdir: results
method: axo
html: true
outrider: {threads: 16}
axo: {percent: 0.1, n_neighbors: 20}
runs:
  - name: q21
    outrider: {q: 21}
  - name: q42
    outrider: {q: 42}
```

Precedence is **CLI flags > run entry > top-level config > built-in defaults**.
`--prefix` is rejected for multi-run configs; set `prefix`/`name` per run.

### Interactive HTML report

`outsemble report` scans one or more directories (recursively) or individual
result files and writes a self-contained HTML page — no server, network or
external JavaScript.

For every run it uses the primary ranking file: OUTRIDER `padj`, OUTSINGLE
`p`, AXO score. The table is **event based**: each row is one
`(sample, gene)` pair that at least one method calls significant, and each
run/method is a column. Every column contributes its score for the same pair,
with rank 1 = strongest outlier, so a row can be read across methods. The
`consensus` column counts how many methods flag the pair and shows their mean
rank. Ties share an average rank. A pair missing from a run stays empty.

The page supports text search, sorting by any column, column visibility,
top-N display, row details and CSV export. Use `--max-events N` to cap the
rows written, or override a significance threshold per method:

```bash
outsemble report results/ -o results/report.html \
    -T outrider=0.01 -T outsingle=0.005 -T axo=-3
```

Add `--html` to a run to generate the report automatically, or set `html: true`
and `report.output` in YAML. Without `report.output`, a single run writes
`<outdir>/<prefix>_report.html` and a multi-run sweep writes
`<outdir>/outsemble_report.html`.

### Output files

Gzip, tab-separated, genes × samples:

| Method | Files |
|---|---|
| `outrider` | `<prefix>_outrider_padj.tsv.gz`, `_pvalue`, `_zscore`, `_normcounts` |
| `outsingle` | `<prefix>_outsingle_z.tsv.gz`, `<prefix>_outsingle_p.tsv.gz`; `--transpose` adds `<prefix>_outsingle_t_z.tsv.gz` (samples × genes) |
| `axo` | all of the above + `<prefix>_axo.tsv.gz` (rounded to 2 decimals) |

An `axo` run ends with a summary of the three results and their shapes, the
`padj<0.05`, `p<0.01` and AXO outlier counts, and the strongest AXO cells.

### Python

```python
from outsemble import run_outrider, run_outsingle, run_axo, run_pipeline

res = run_outrider("counts.tsv", outdir="results", q=42, threads=16)
res = run_outsingle("counts.tsv", outdir="results")
res = run_axo("counts.tsv", outdir="results", q=42, threads=16)

# or one entry point with a method argument
res = run_pipeline("counts.tsv", outdir="results", method="outsingle")

res["padj"]             # None unless OUTRIDER/AXO ran
res["outsingle_z"]
res["outsingle_p"]
res["normcounts"]
res["axo"]              # genes x samples, unrounded
res["outputs"]          # {"axo": {"path": ..., "shape": (20000, 128)}, ...}
res["timings"]          # read / outrider / outsingle / axo / write / total
```

Lower-level pieces are exported too:

```python
from outsemble import (axo_scores, build_report, load_config,
                       outsingle_pvalues)

cfg = load_config("run.yaml")
info = build_report(["results"], "results/report.html", top=200)
```

## Accuracy

Validated against the original axolotl implementation on a 20,000 × 128
cohort: with identical inputs, AXO reproduces the reference cell for cell
(0 differing cells); OUTSINGLE z-scores and p-values agree to ~1e-13; the
end-to-end OUTRIDER `padj` differs by <1e-6 in 5 of 2.56M cells, because the
extension is rebuilt from the same kernels during installation. Full parity
tables and benchmark timings are kept in the development notes, which are not
part of the distribution.

## Differences from the axolotl shell pipeline

1. **No `filterExpression`.** `outsemble` fits all input genes; filter
   upstream if you need the exact axolotl gene set.
2. **`normcounts` follows the R accessor**, `counts(ods, normalized = TRUE)`,
   not `counts / sizeFactors`.
3. **The OUTSINGLE transpose pass is opt-in.** Pass `transpose=True`,
   `--transpose` or `outsingle.transpose: true` to write
   `<prefix>_outsingle_t_z.tsv.gz`.
4. **SVD work is trimmed.** OPTHT rank is clamped to ≥ 1 and both SVDs use
   `full_matrices=False`, avoiding unused multi-GB matrices.
5. **Formatting matches axolotl.** Matrices use `%.6g`, AXO `%.2f`, gzip
   level 1; AXO's exact-zero correlations get seeded `U(0, 1e-3)` values.

## License

`outsemble` is distributed under **GPL-2.0-or-later**. It contains the
OUTRIDER C++/pybind11 core formerly distributed as `outrider_lite`, plus
L-BFGS-B, Brent and LINPACK-derived code; see `LICENSE` and
`outsemble/_outrider/NOTICE` for the full attribution.
