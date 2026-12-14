#!/usr/bin/env python
"""Parity checks for outsemble against the original axolotl outputs.

Three levels are checked; every level is optional depending on which
reference files exist:

``outsingle``
    our vectorised OUTSINGLE p-values vs the *unrounded* stage files written
    by the original ``fast_zscore_estimation.py`` + ``optht_svd_zs.py``.

``axo``
    our AXO scores vs ``run_mymethod.py``/axolotl, using the exact same
    (rounded) input matrices that the reference consumed.  This isolates the
    AXO rewrite.

``e2e``
    the full ``run_pipeline`` (bundled OUTRIDER core + our OUTSINGLE + our
    AXO) vs the end-to-end axolotl reference.

Reference layout
----------------
For ``--prefix P`` inside ``--ref-dir DIR`` the script auto-detects the
axolotl file names, so any dataset that went through the original pipeline
can be checked without renaming anything::

    P_outrider.txt.gz                 (padj)
    P_outrider.txt.gz_pValue.gz       (p-value, required by AXO)
    P_outrider.txt.gz_normcounts.gz   (counts(normalized=TRUE))
    P_outsingle.txt.gz                (OUTSINGLE p-values)
    P_axo.txt.gz                      (AXO reference)

``P*_outrider_padj.tsv.gz``/``..._pvalue.tsv.gz`` etc. (outsemble's own
names) are accepted as fallbacks, and ``P*mymethod*res*.txt[.gz]`` covers the
older ``000_mymethod.txt.gz_res_f0.1L20.txt.gz`` layout.  Stage-1/stage-2
files can be passed explicitly with ``--stage1/--stage2`` or produced on the
fly with ``--gen-stage-refs`` (toy does this automatically).

Usage
-----
On the server, with the pyenv311 interpreter::

    /home/xwj/data/work/pyenv311/bin/python tests/check_parity.py --case toy

The script now exports the same OMP/OpenBLAS/MKL/NUMEXPR/VECLIB thread caps
as ``bench/run_cohorts_serial.sh`` (16 by default, or ``--threads N``) before
numpy is imported; this is required for a reproducible OUTRIDER fit.

    ... --case big
    ... --case all

    # arbitrary dataset, axolotl output layout
    ... tests/check_parity.py \
        --counts cts_copy/ly_111/cts_B_s111_g11310.tsv.gz \
        --ref-dir results/2026-12-03_ly111/oldresult \
        --prefix 000 \
        --axo-ref 000_mymethod.txt.gz_res_f0.1L20.txt.gz \
        --skip-e2e

    # same, but run the full pipeline and compare end to end
    ... tests/check_parity.py --counts my/counts.tsv.gz \
        --ref-dir my/axolotl_out --prefix myrun

    # regenerate the AXO reference with the original run_mymethod.py
    # (stored *_axo files may predate the pValue/0.1% fix; the toy preset
    #  does this automatically with axolotl_script/run_mymethod.py)
    ... tests/check_parity.py --counts ... --ref-dir ... --prefix ... \
        --axo-script axolotl_script/run_mymethod.py

    # compare against the verified serial-driver output instead of the old
    # axolotl archive (the recommended end-to-end check)
    ... tests/check_parity.py --counts cts_copy/ly_111/cts_B_s111_g11310.tsv.gz \
        --ref-dir results/2026-12-04_cohorts/ly111 --prefix ly111_q22 --q 22

    # only show the resolved reference paths
    ... tests/check_parity.py --counts ... --ref-dir ... --prefix ... --list-refs

    # machine-readable summary for tests/plot_parity_panel_b.py
    ... tests/check_parity.py --case toy --json parity_toy.json
    ... tests/plot_parity_panel_b.py --json parity_toy.json -o panel_toy.png

Notes
-----
* AXO needs the OUTRIDER **p-value** file.  Without it the check is skipped;
  ``--allow-padj`` reproduces the old (wrong) padj semantics only for
  historical debugging.
* The end-to-end OUTRIDER comparison depends on the R/BLAS version that made
  the archive.  Old axolotl archives can differ in the last iteration even
  though the same-input AXO and the unrounded OUTSINGLE stages match exactly.
  Compare e2e against the verified ``bench/run_cohorts_serial.py`` output
  when you need a reproducible reference.
* ``--strict`` returns exit status 1 only for hard failures (unrounded
  OUTSINGLE or same-input AXO); end-to-end numbers are informational.
* ``--json FILE`` writes the per-stage maxima; with one successful case the
  payload is flat (Figure 1B schema), with several it is ``{"cases": [...]}``.
  ``tests/plot_parity_panel_b.py`` accepts both and can stack datasets.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

# --------------------------------------------------------------------------
# Thread determinism.  The OUTRIDER autoencoder and the BLAS reductions are
# sensitive to the BLAS/OpenMP thread count: on ly111 q22 the same code gives
# 12 iterations with 16 threads (matching bench/run_cohorts_serial.sh) but 14
# iterations and a different fit when the thread caps are unset.  Set the
# same five variables as the serial driver *before* numpy is imported so the
# reference comparison is reproducible no matter how the script is launched.
# The fit thread count is ``--threads`` (default 16).
# --------------------------------------------------------------------------
def _preparse_threads(argv):
    for i, tok in enumerate(argv):
        if tok == "--threads" and i + 1 < len(argv):
            return argv[i + 1]
        if tok.startswith("--threads="):
            return tok.split("=", 1)[1]
    return None


_THREADS = (_preparse_threads(sys.argv) or os.environ.get("OUTSEMBLE_THREADS")
            or "16")
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_var] = str(_THREADS)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from outsemble.axo import axo_scores
from outsemble.outsingle import (pvalues_from_z, size_factors, zscore_counts,
                                 svd_denoise)
from outsemble.pipeline import default_prefix, run_pipeline

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF_PY = os.environ.get(
    "OUTSEMBLE_REF_PY", "/home/xwj/micromamba/envs/py3.12/bin/python")
STAGE_SCRIPTS = os.environ.get(
    "OUTSEMBLE_STAGE_SCRIPTS", "/home/xwj/data/work/axolotl/outsingle")

# The archived toy AXO file predates the pValue + 0.1 % semantics.  The copy
# under axolotl_script/ is the original AXOLOTL implementation, so it is used
# by default to regenerate a matched same-input reference.
DEFAULT_AXO_SCRIPT = os.environ.get(
    "OUTSEMBLE_AXO_SCRIPT",
    os.path.join(REPO, "axolotl_script", "run_mymethod.py"))

TOY = {
    "case": "toy",
    "counts": os.environ.get(
        "OUTSEMBLE_TOY", "/home/xwj/data/work/axolotl/testdata/toy_small.tsv"),
    "ref_dir": os.environ.get(
        "OUTSEMBLE_TOY_REF", "/home/xwj/data/work/axolotl/output"),
    "prefix": "toy_small",
    "outsingle_ref": None,
    "axo_ref": None,
    "axo_script": DEFAULT_AXO_SCRIPT,
    "stage1": None,
    "stage2": None,
    "work": "/tmp/outsemble_parity/toy",
}

BIG = {
    "case": "big",
    "counts": os.environ.get("OUTSEMBLE_BIG_COUNTS", "/tmp/axo_bench/big.tsv"),
    "ref_dir": os.environ.get("OUTSEMBLE_BIG_REF", "/tmp/axo_bench"),
    "prefix": "big",
    "outsingle_ref": None,
    "axo_ref": None,
    "stage1": os.environ.get(
        "OUTSEMBLE_BIG_STAGE1", "/tmp/axo_bench/big_norowname-fzse-zs.csv"),
    "stage2": os.environ.get(
        "OUTSEMBLE_BIG_STAGE2",
        "/tmp/axo_bench/big_norowname-fzse-zs-svd-optht-zs-pv.csv"),
    "work": "/tmp/outsemble_parity/big",
}

RESULTS = []
LOG_FH = None

CASE_STATE = None
CASES = []
PANEL_ORDER = ["outsingle_z", "outsingle_p", "outrider_padj", "axo"]
PRECISION_LINES = [
    {"value": 1e-6, "color": "#e05252",
     "label": "matrix output precision (%.6g)"},
    {"value": 1e-2, "color": "#a06fd0",
     "label": "AXO output precision (%.2f)"},
]


def log(msg=""):
    print(msg, flush=True)
    if LOG_FH is not None:
        LOG_FH.write(msg + "\n")


def record(section, metric, status, detail, hard=False):
    RESULTS.append({
        "section": section,
        "metric": metric,
        "status": status,
        "detail": detail,
        "hard": bool(hard),
    })


def add_entry(key, label, max_abs, n_differ, n_total, source=None):
    """Add one bar to the machine-readable panel-B summary."""
    if CASE_STATE is None:
        return
    entry = {
        "label": label,
        "max_abs": float(max_abs),
        "n_differ": int(n_differ),
        "n_total": int(n_total),
    }
    if source:
        entry["source"] = source
    CASE_STATE["entries"][key] = entry


def read_df(path):
    return pd.read_csv(path, sep="\t", index_col=0)


def diff_stats(a, b, sample=200_000):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("shape mismatch: %s vs %s" % (a.shape, b.shape))
    finite = np.isfinite(a) & np.isfinite(b)
    d = np.abs(a[finite] - b[finite])
    rel = d / np.maximum(np.abs(b[finite]), 1e-300)
    out = {
        "n": int(finite.sum()),
        "max_abs": float(d.max()) if d.size else 0.0,
        "p99_abs": float(np.quantile(d, 0.99)) if d.size else 0.0,
        "max_rel": float(rel.max()) if rel.size else 0.0,
        "n_gt_1e-9": int((d > 1e-9).sum()),
    }
    if a.size:
        rng = np.random.default_rng(0)
        n = min(sample, a.size)
        idx = rng.choice(a.size, n, replace=False)
        out["spearman"] = float(spearmanr(a.ravel()[idx], b.ravel()[idx]).statistic)
    return out


def fmt_stats(name, st):
    log("  %-26s n=%d  max_abs=%.3g  p99_abs=%.3g  max_rel=%.3g  "
        "n>1e-9=%d  rho=%.10f"
        % (name, st["n"], st["max_abs"], st["p99_abs"], st["max_rel"],
           st["n_gt_1e-9"], st.get("spearman", float("nan"))))


def _is_ours(path):
    """True when a file name looks like an outsemble (not axolotl) output."""
    base = os.path.basename(path or "")
    return (base.endswith(("_axo.tsv.gz", "_outsingle_p.tsv.gz",
                           "_outrider_pvalue.tsv.gz",
                           "_outrider_normcounts.tsv.gz",
                           "_outrider_padj.tsv.gz")))


def _resolve_path(ref_dir, name):
    if name is None:
        return None
    if os.path.isabs(name):
        return name
    candidate = os.path.join(ref_dir, name)
    if os.path.isfile(candidate):
        return candidate
    if os.path.isfile(name):
        return os.path.abspath(name)
    return candidate


def _discover(ref_dir, names):
    for name in names:
        path = os.path.join(ref_dir, name)
        if os.path.isfile(path):
            return path
    return None


def resolve_refs(cfg, args):
    """Locate the internal matrices for one dataset.

    Explicit ``--*-ref`` options win over ``cfg`` entries, which win over
    automatic discovery inside ``ref_dir``.
    """
    ref_dir = cfg["ref_dir"]
    p = cfg["prefix"]
    candidates = {
        "padj": ["%s_outrider.txt.gz" % p,
                 "%s_outrider_padj.tsv.gz" % p,
                 "%s_outrider_padj.tsv" % p],
        "pvalue": ["%s_outrider.txt.gz_pValue.gz" % p,
                   "%s_outrider_pvalue.tsv.gz" % p,
                   "%s_outrider_pvalue.tsv" % p],
        "normcounts": ["%s_outrider.txt.gz_normcounts.gz" % p,
                       "%s_outrider_normcounts.tsv.gz" % p,
                       "%s_outrider_normcounts.tsv" % p],
        "outsingle": ["%s_outsingle.txt.gz" % p,
                      "%s_outsingle.txt" % p,
                      "%s_outsingle_p.tsv.gz" % p],
        "axo": ["%s_axo.txt.gz" % p,
                "%s_axo.tsv.gz" % p],
        "zscore": ["%s_outrider.txt.gz_zScore.gz" % p,
                   "%s_outrider_zscore.tsv.gz" % p],
    }
    explicit = {
        "padj": args.padj_ref,
        "pvalue": args.pvalue_ref,
        "normcounts": args.normcounts_ref,
        "outsingle": args.outsingle_ref or cfg.get("outsingle_ref"),
        "axo": args.axo_ref or cfg.get("axo_ref"),
        "zscore": args.zscore_ref,
    }
    refs = {}
    for key, names in candidates.items():
        if explicit[key]:
            refs[key] = _resolve_path(ref_dir, explicit[key])
        else:
            refs[key] = _discover(ref_dir, names)
        if refs[key] is None and key == "axo":
            # old axolotl layout: 000_mymethod.txt.gz_res_f0.1L20.txt[.gz]
            hits = (glob.glob(os.path.join(ref_dir, p + "*mymethod*res*.txt.gz"))
                    or glob.glob(os.path.join(ref_dir, p + "*mymethod*res*.txt"))
                    or glob.glob(os.path.join(ref_dir, p + "*res_f*.txt.gz")))
            if hits:
                refs[key] = sorted(hits)[0]
    return refs


def log_refs(cfg, refs):
    log("  counts     %s" % cfg["counts"])
    log("  ref_dir    %s" % cfg["ref_dir"])
    log("  prefix     %s" % cfg["prefix"])
    for key in ("padj", "pvalue", "normcounts", "outsingle", "axo",
                "zscore"):
        path = refs.get(key)
        missing = "  MISSING" if path is None or not os.path.isfile(path) else ""
        log("  %-10s %s%s" % (key, path or "-", missing))
        if path and _is_ours(path):
            log("             WARNING: this looks like an outsemble output, "
                "not an axolotl reference")


def _stage2_name(stage1):
    return os.path.splitext(stage1)[0] + "-svd-optht-zs-pv.csv"


def _stage_gz(src, dst):
    """Copy ``src`` to ``dst`` as gzip, whatever the source compression is."""
    with open(src, "rb") as fh:
        magic = fh.read(2)
    if magic == b"\x1f\x8b":
        shutil.copyfile(src, dst)
    else:
        with open(src, "rb") as fi, gzip.open(
                dst, "wb", compresslevel=1) as fo:
            shutil.copyfileobj(fi, fo)


def _write_zero_zscore(norm_path, dst):
    """Stub zScore matrix; run_mymethod reads it but does not use it for the
    outsingleP + devi feature combination."""
    cols = list(pd.read_csv(norm_path, sep="\t", nrows=0).columns[1:])
    index = pd.read_csv(norm_path, sep="\t", usecols=[0]).iloc[:, 0]
    df = pd.DataFrame(np.zeros((len(index), len(cols))),
                      index=index.to_numpy(), columns=cols)
    df.to_csv(dst, sep="\t",
              compression={"method": "gzip", "compresslevel": 1})


def generate_reference_axo(cfg, refs, args):
    """Run the original ``run_mymethod.py`` on the reference matrices.

    Stored ``*_axo.txt.gz`` files are often older than the matrices next to
    them.  Re-running the original algorithm makes the AXO check a true
    rewrite comparison.
    """
    script = os.path.abspath(args.axo_script)
    if not os.path.isfile(script):
        log("  cannot regenerate AXO reference: missing %s" % script)
        return None
    if abs(args.percent - 0.1) > 1e-12:
        log("  run_mymethod.py hardcodes percent=0.1; cannot regenerate "
            "the reference for percent=%.6g" % args.percent)
        return None
    need = ("padj", "pvalue", "normcounts", "outsingle")
    missing = [k for k in need
               if not refs.get(k) or not os.path.isfile(refs[k])]
    if missing:
        log("  cannot regenerate AXO reference: missing %s"
            % ", ".join(missing))
        return None

    work = os.path.abspath(os.path.join(cfg["work"], "ref_axo"))
    os.makedirs(work, exist_ok=True)
    base = os.path.join(work, "ref.txt.gz")
    log("  regenerating AXO reference with %s ..." % script)
    t = time.perf_counter()
    _stage_gz(refs["padj"], base)
    _stage_gz(refs["pvalue"], base + "_pValue.gz")
    _stage_gz(refs["normcounts"], base + "_normcounts.gz")
    _stage_gz(refs["outsingle"], os.path.join(work, "outsingle.txt.gz"))
    if refs.get("zscore") and os.path.isfile(refs["zscore"]):
        _stage_gz(refs["zscore"], base + "_zScore.gz")
    else:
        _write_zero_zscore(refs["normcounts"], base + "_zScore.gz")
        log("  note: no zScore reference; staged zeros (unused by the "
            "reference's outsingleP+devi feature set)")

    out = os.path.join(work, "mymethod.txt.gz")
    expected = out + "_res_f0.1L20.txt.gz"
    manifest_path = os.path.join(work, "manifest.json")
    manifest = {
        "script": [os.path.abspath(script),
                   hashlib.md5(open(script, "rb").read()).hexdigest()],
        "percent": float(args.percent),
        "inputs": {},
    }
    for key in need + ("zscore",):
        path = refs.get(key)
        if path and os.path.isfile(path):
            st = os.stat(path)
            manifest["inputs"][key] = [os.path.abspath(path), st.st_size,
                                       int(st.st_mtime)]
    reuse = False
    if os.path.isfile(expected) and os.path.isfile(manifest_path):
        try:
            with open(manifest_path) as fh:
                reuse = json.load(fh) == manifest
        except (OSError, ValueError):
            reuse = False
    if reuse:
        log("  using cached AXO reference: %s" % expected)
        return expected
    if os.path.isfile(expected):
        os.remove(expected)
    subprocess.run([REF_PY, script,
                    os.path.join(work, "outsingle.txt.gz"), base, out],
                   cwd=work, check=True, stdout=subprocess.DEVNULL)
    if not os.path.isfile(expected):
        log("  error: original script did not write %s" % expected)
        return None
    with open(manifest_path, "w") as fh:
        json.dump(manifest, fh, indent=1)
        fh.write("\n")
    log("  reference AXO: %.1f s -> %s"
        % (time.perf_counter() - t, expected))
    return expected


def maybe_generate_stage_refs(cfg, args):
    """Build the unrounded OUTSINGLE references with the original scripts."""
    if cfg.get("stage1") and cfg.get("stage2") \
            and os.path.isfile(cfg["stage1"]) and os.path.isfile(cfg["stage2"]):
        return
    want = args.gen_stage_refs
    if want is None:
        want = cfg["case"] == "toy"
    if not want:
        return

    fast = os.path.join(STAGE_SCRIPTS, "fast_zscore_estimation.py")
    svd = os.path.join(STAGE_SCRIPTS, "optht_svd_zs.py")
    for path in (fast, svd, REF_PY):
        if not os.path.isfile(path):
            log("  cannot generate stage references: missing %s" % path)
            return

    work = os.path.abspath(cfg["work"])
    os.makedirs(work, exist_ok=True)
    prefix = os.path.basename(cfg["prefix"]) or "counts"
    counts_copy = os.path.join(work, prefix + ".tsv")
    if not os.path.isfile(counts_copy):
        df = pd.read_csv(cfg["counts"], sep="\t", index_col=0)
        df.index.name = None
        df.to_csv(counts_copy, sep="\t")
    stage1 = os.path.splitext(counts_copy)[0] + "-fzse-zs.csv"
    stage2 = _stage2_name(stage1)

    if not os.path.isfile(stage1):
        log("  generating original stage-1 z reference ...")
        subprocess.run([REF_PY, fast, counts_copy], check=True,
                       stdout=subprocess.DEVNULL)
    if not os.path.isfile(stage2):
        log("  generating original stage-2 p reference ...")
        subprocess.run([REF_PY, svd, stage1], check=True,
                       stdout=subprocess.DEVNULL)
    cfg["stage1"] = stage1 if os.path.isfile(stage1) else None
    cfg["stage2"] = stage2 if os.path.isfile(stage2) else None


def check_outsingle(cfg, args, _refs):
    log("[outsingle] %s" % cfg["prefix"])
    counts = read_df(cfg["counts"])
    if CASE_STATE is not None:
        CASE_STATE["n_genes"] = int(counts.shape[0])
        CASE_STATE["n_samples"] = int(counts.shape[1])
        CASE_STATE["cohort"] = "%s \u00d7 %s (%s)" % (
            format(counts.shape[0], ","), counts.shape[1], cfg["prefix"])
    t = time.perf_counter()
    K = counts.values
    sf = size_factors(K)
    z1 = zscore_counts(K / sf[None, :])
    z2, rank = svd_denoise(z1)
    p = pvalues_from_z(z2)
    log("  outsemble: %.2f s, optht rank=%d" % (time.perf_counter() - t, rank))

    stage1 = cfg.get("stage1")
    stage2 = cfg.get("stage2")
    if not stage1 and not stage2:
        log("  no stage reference; skipping the unrounded OUTSINGLE check "
            "(use --stage1/--stage2 or --gen-stage-refs)")
        record("outsingle", "stage files", "SKIP", "no reference")
        return p

    if stage1 and os.path.isfile(stage1):
        ref_z = read_df(stage1)
        genes = [g for g in counts.index if g in ref_z.index]
        samples = [s for s in counts.columns if s in ref_z.columns]
        z1_df = pd.DataFrame(z1, index=counts.index,
                             columns=counts.columns).loc[genes, samples]
        st = diff_stats(z1_df.values, ref_z.loc[genes, samples].values)
        fmt_stats("stage1 z", st)
        record("outsingle", "stage1 z", _float_status(st, args),
               "max_abs=%.3g" % st["max_abs"], hard=True)
        add_entry("outsingle_z", "OUTSINGLE z-score", st["max_abs"],
                  st["n_gt_1e-9"], st["n"])

    if stage2 and os.path.isfile(stage2):
        ref_p = read_df(stage2)
        genes = [g for g in counts.index if g in ref_p.index]
        samples = [s for s in counts.columns if s in ref_p.columns]
        p_df = pd.DataFrame(p, index=counts.index,
                            columns=counts.columns).loc[genes, samples]
        st = diff_stats(p_df.values, ref_p.loc[genes, samples].values)
        fmt_stats("stage2 p", st)
        record("outsingle", "stage2 p", _float_status(st, args),
               "max_abs=%.3g" % st["max_abs"], hard=True)
        add_entry("outsingle_p", "OUTSINGLE p-value", st["max_abs"],
                  st["n_gt_1e-9"], st["n"])
    return p


def _float_status(st, args):
    return "OK" if st["max_abs"] <= args.tol else "DIFF"


def check_axo(cfg, args, refs):
    log("[axo] %s (reference inputs)" % cfg["prefix"])
    if not refs.get("axo"):
        log("  no AXO reference found; skipping")
        record("axo", "reference inputs", "SKIP", "no AXO reference")
        return None
    if not refs.get("normcounts") or not refs.get("outsingle"):
        log("  missing normcounts/outsingle reference; skipping AXO check")
        record("axo", "reference inputs", "SKIP", "missing inputs")
        return None

    pval_path = refs.get("pvalue")
    if not pval_path or not os.path.isfile(pval_path):
        if args.allow_padj and refs.get("padj"):
            log("  WARNING: --allow-padj uses padj (old semantics, not the "
                "original pValue algorithm)")
            pval_path = refs["padj"]
        else:
            log("  no OUTRIDER pValue reference; skipping AXO check "
                "(the original algorithm needs pValue, not padj).")
            record("axo", "reference inputs", "SKIP", "no pValue reference")
            return None

    # A serial-driver reference is itself an outsemble run written with 6
    # significant digits.  Recomputing AXO from those truncated files can
    # flip a few LOF ties (548/1.25M on ly111 q22) even though the e2e AXO
    # matrices agree exactly.  Keep the hard same-input check for original
    # axolotl archives; for outsemble references the e2e AXO row is the
    # meaningful one.
    ours_inputs = [refs.get(k) for k in
                   ("pvalue", "normcounts", "outsingle")]
    if _is_ours(refs.get("axo")) or all(_is_ours(p) for p in ours_inputs):
        log("  reference inputs look like outsemble outputs (6-digit TSV); "
            "skipping the same-input AXO recomputation "
            "(e2e AXO is the exact check for a driver reference)")
        record("axo", "reference inputs", "SKIP",
               "outsemble reference; e2e AXO is exact")
        return None

    pval = read_df(pval_path)
    norm = read_df(refs["normcounts"])
    p_os = read_df(refs["outsingle"])
    ref = read_df(refs["axo"])

    gene_sets = [set(ref.index), set(pval.index), set(norm.index),
                 set(p_os.index)]
    sample_sets = [set(ref.columns), set(pval.columns), set(norm.columns),
                   set(p_os.columns)]
    genes = [g for g in ref.index if all(g in s for s in gene_sets[1:])]
    samples = [s for s in ref.columns if all(s in s2 for s2 in sample_sets[1:])]
    if not genes or not samples:
        log("  no common genes/samples between the reference matrices; "
            "skipping")
        record("axo", "reference inputs", "SKIP", "no common genes/samples")
        return None
    if len(genes) != ref.shape[0] or len(samples) != ref.shape[1]:
        log("  warning: using %d/%d genes and %d/%d samples common to all "
            "reference matrices"
            % (len(genes), ref.shape[0], len(samples), ref.shape[1]))

    pval = pval.loc[genes, samples]
    norm = norm.loc[genes, samples]
    p_os = p_os.loc[genes, samples]

    t = time.perf_counter()
    ours = axo_scores(pval.values, norm.values, p_os.values,
                      window_percent=args.percent,
                      n_neighbors=args.neighbors, seed=args.seed)
    log("  outsemble: %.2f s" % (time.perf_counter() - t))

    ours_r = np.round(ours, 2)
    ref_v = ref.loc[genes, samples].values
    ref_r = np.round(ref_v, 2)
    d = np.abs(ours_r - ref_r)
    n_differ = int((d != 0).sum())
    log("  rounded vs reference: max_abs=%.3g  n_differ=%d / %d"
        % (d.max(), n_differ, d.size))
    fmt_stats("AXO (continuous)", diff_stats(ours, ref_v))
    add_entry("axo_ref_inputs", "AXO (reference inputs)", float(d.max()),
              n_differ, int(d.size), source="reference inputs")
    status = "OK" if n_differ <= args.axo_cells else "DIFF"
    detail = "%d/%d cells differ (allow %d)" % (n_differ, d.size,
                                                args.axo_cells)
    record("axo", "rounded", status, detail, hard=True)
    if status != "OK" and not args.axo_script:
        log("  hint: stored *_axo files can predate the pValue/0.1%% fix. "
            "Regenerate the reference with "
            "--axo-script <path/to/run_mymethod.py>.")
    return ours


def check_e2e(cfg, args, refs):
    log("[e2e] %s" % cfg["prefix"])
    log("  note: the full OUTRIDER fit is compared here; an archive made by "
        "a different R/BLAS build can differ in the last autoencoder "
        "iteration even when the same-input checks match.")
    t = time.perf_counter()
    res = run_pipeline(cfg["counts"], outdir=None, q=args.q,
                       threads=args.threads, write=False, verbose=True,
                       percent=args.percent, n_neighbors=args.neighbors,
                       axo_seed=args.seed,
                       outsingle_transpose=args.transpose)
    log("  outsemble total: %.2f s" % (time.perf_counter() - t))

    def aligned(ref):
        genes = [g for g in ref.index if g in res["genes"]]
        samples = [s for s in ref.columns if s in res["samples"]]
        gi = [res["genes"].index(g) for g in genes]
        si = [res["samples"].index(s) for s in samples]
        return genes, samples, np.ix_(gi, si)

    def compare(key, label, result_key):
        path = refs.get(key)
        if not path or not os.path.isfile(path):
            return None
        ref = read_df(path)
        genes, samples, ix = aligned(ref)
        st = diff_stats(res[result_key][ix], ref.loc[genes, samples].values)
        fmt_stats(label, st)
        record("e2e", label, "INFO", "max_abs=%.3g" % st["max_abs"])
        if key == "padj":
            add_entry("outrider_padj", "OUTRIDER padj", st["max_abs"],
                      st["n_gt_1e-9"], st["n"], source="e2e")
        return ref, genes, samples, ix

    compare("padj", "e2e padj", "padj")
    compare("pvalue", "e2e pvalue", "pvalue")
    compare("normcounts", "e2e normcounts", "normcounts")
    compare("outsingle", "e2e outsingle p", "outsingle_p")

    axo_ref = refs.get("axo")
    if axo_ref and os.path.isfile(axo_ref):
        ref = read_df(axo_ref)
        genes, samples, ix = aligned(ref)
        ours = np.round(res["axo"][ix], 2)
        ref_v = np.round(ref.loc[genes, samples].values, 2)
        d = np.abs(ours - ref_v)
        n_differ = int((d != 0).sum())
        log("  AXO rounded vs reference: max_abs=%.3g  n_differ=%d / %d"
            % (d.max(), n_differ, d.size))
        record("e2e", "e2e AXO rounded", "INFO",
               "%d/%d cells differ" % (n_differ, d.size))
        add_entry("axo", "AXO score (2 d.p.)", float(d.max()),
                  n_differ, int(d.size), source="e2e")
        if n_differ:
            log("  note: the e2e AXO row also carries the OUTRIDER fit "
                "difference; use the same-input AXO check to isolate the "
                "AXO rewrite.")
    return res


def build_payload(cases, cohort_label=None):
    """Machine-readable summary consumed by ``plot_parity_panel_b.py``."""
    prepared = []
    for case in cases:
        item = dict(case)
        item.setdefault("cohort", item.get("prefix", item.get("case")))
        prepared.append(item)
    if len(prepared) == 1:
        payload = prepared[0]
    else:
        payload = {"cases": prepared}
    payload["tool"] = "tests/check_parity.py"
    payload["title"] = "Agreement with the reference pipeline"
    payload["order"] = PANEL_ORDER
    payload["precision_lines"] = PRECISION_LINES
    payload["xlim_exp"] = [-16.6, -1.5]
    if cohort_label:
        if len(prepared) != 1:
            log("  note: --cohort-label is ignored for multiple cases")
        else:
            payload["cohort"] = cohort_label
    return payload


def apply_overrides(cfg, args):
    cfg = dict(cfg)
    if args.counts:
        cfg["counts"] = args.counts
    if args.ref_dir:
        cfg["ref_dir"] = args.ref_dir
    if args.prefix:
        cfg["prefix"] = args.prefix
    if args.work:
        cfg["work"] = args.work
    return cfg


def build_cases(args):
    if args.case == "custom":
        if not args.counts:
            raise SystemExit("--case custom requires --counts")
        prefix = args.prefix or default_prefix(args.counts)
        ref_dir = args.ref_dir or os.path.dirname(
            os.path.abspath(args.counts))
        work = args.work or os.path.join(
            "/tmp/outsemble_parity",
            "%s-%s" % (prefix,
                       hashlib.md5(os.path.abspath(args.counts).encode())
                       .hexdigest()[:8]))
        cases = [{
            "case": "custom",
            "counts": args.counts,
            "ref_dir": ref_dir,
            "prefix": prefix,
            "outsingle_ref": None,
            "axo_ref": None,
            "stage1": None,
            "stage2": None,
            "work": work,
        }]
    else:
        cases = []
        if args.case in ("toy", "all"):
            cases.append(dict(TOY))
        if args.case in ("big", "all"):
            cases.append(dict(BIG))
        if args.counts or args.ref_dir or args.prefix:
            if len(cases) != 1:
                raise SystemExit("--counts/--ref-dir/--prefix can only "
                                 "override a single preset case")
            cases[0] = apply_overrides(cases[0], args)
    for cfg in cases:
        if args.work and len(cases) == 1:
            cfg["work"] = args.work
    if args.axo_script is None:
        for cfg in cases:
            if cfg.get("axo_script"):
                args.axo_script = cfg["axo_script"]
                break
    return cases


def _check_inputs(cfg):
    missing = []
    if not os.path.isfile(cfg["counts"]):
        missing.append("counts: %s" % cfg["counts"])
    if not os.path.isdir(cfg["ref_dir"]):
        missing.append("ref_dir: %s" % cfg["ref_dir"])
    return missing


def main(argv=None):
    global CASE_STATE, LOG_FH
    ap = argparse.ArgumentParser(
        description="Compare outsemble with axolotl reference outputs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--case", choices=["toy", "big", "all", "custom"],
                    default=None,
                    help="preset reference dataset (default: custom when "
                         "--counts is given, otherwise toy)")
    ap.add_argument("--counts", default=None,
                    help="genes x samples TSV[.gz] for a custom dataset")
    ap.add_argument("--ref-dir", default=None,
                    help="directory with the axolotl reference files")
    ap.add_argument("--prefix", default=None,
                    help="reference file prefix (default: counts basename)")

    ap.add_argument("--padj-ref", default=None,
                    help="explicit OUTRIDER padj reference")
    ap.add_argument("--pvalue-ref", default=None,
                    help="explicit OUTRIDER pValue reference (AXO input)")
    ap.add_argument("--normcounts-ref", default=None,
                    help="explicit OUTRIDER normcounts reference")
    ap.add_argument("--zscore-ref", default=None,
                    help="explicit OUTRIDER zScore reference "
                         "(only needed by --axo-script)")
    ap.add_argument("--outsingle-ref", default=None,
                    help="explicit OUTSINGLE p-value reference")
    ap.add_argument("--axo-ref", default=None,
                    help="explicit AXO reference")
    ap.add_argument("--axo-script", default=None, metavar="PY",
                    help="regenerate the AXO reference by running the "
                         "original run_mymethod.py on the reference inputs")
    ap.add_argument("--stage1", default=None,
                    help="unrounded OUTSINGLE stage-1 z reference")
    ap.add_argument("--stage2", default=None,
                    help="unrounded OUTSINGLE stage-2 p reference")
    ap.add_argument("--gen-stage-refs", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="run the original OUTSINGLE scripts to build "
                         "missing --stage1/--stage2 (default: on for toy)")
    ap.add_argument("--allow-padj", action="store_true",
                    help="fall back to padj when pValue is missing (old, "
                         "non-original AXO semantics)")

    ap.add_argument("--skip-outsingle", action="store_true",
                    help="skip the unrounded OUTSINGLE check")
    ap.add_argument("--skip-axo", action="store_true",
                    help="skip the same-input AXO check")
    ap.add_argument("--skip-e2e", action="store_true",
                    help="skip the end-to-end comparison")
    ap.add_argument("--only", default=None,
                    help="comma list of checks: outsingle,axo,e2e")

    ap.add_argument("--q", type=int, default=None,
                    help="OUTRIDER q for e2e (default: n_samples // 3)")
    ap.add_argument("--threads", type=int, default=16,
                    help="threads for the OUTRIDER fit")
    ap.add_argument("--percent", type=float, default=0.1,
                    help="AXO devi window in percent")
    ap.add_argument("--neighbors", type=int, default=20,
                    help="LOF neighbours")
    ap.add_argument("--seed", type=int, default=0,
                    help="AXO tie-breaking RNG seed")
    ap.add_argument("--transpose", action=argparse.BooleanOptionalAction,
                    default=False,
                    help="also run the transpose OUTSINGLE pass")
    ap.add_argument("--work", default=None,
                    help="work directory for generated stage references")

    ap.add_argument("--tol", type=float, default=1e-8,
                    help="max abs tolerance for unrounded OUTSINGLE checks")
    ap.add_argument("--axo-cells", type=int, default=0,
                    help="allowed rounded AXO cells that may differ")
    ap.add_argument("--strict", action="store_true",
                    help="exit 1 on hard failures (OUTSINGLE/AXO)")
    ap.add_argument("--list-refs", action="store_true",
                    help="only print the resolved reference paths")
    ap.add_argument("--json", dest="json_out", default=None, metavar="FILE",
                    help="write a summary for plot_parity_panel_b.py")
    ap.add_argument("--cohort-label", default=None,
                    help="override the cohort label in the JSON summary")
    ap.add_argument("--log", default=None, help="also write the log here")
    args = ap.parse_args(argv)

    if args.case is None:
        args.case = "custom" if args.counts else "toy"
    if args.axo_script:
        args.axo_script = os.path.abspath(args.axo_script)

    if args.only:
        wanted = {s.strip() for s in args.only.split(",") if s.strip()}
        unknown = wanted - {"outsingle", "axo", "e2e"}
        if unknown:
            ap.error("unknown --only values: %s" % ", ".join(sorted(unknown)))
        args.skip_outsingle = "outsingle" not in wanted
        args.skip_axo = "axo" not in wanted
        args.skip_e2e = "e2e" not in wanted

    if args.log:
        LOG_FH = open(args.log, "w")

    log("thread env  OMP=%s OPENBLAS=%s MKL=%s NUMEXPR=%s VECLIB=%s"
        % tuple(os.environ.get(v, "")
                for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                          "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                          "VECLIB_MAXIMUM_THREADS")))

    cases = build_cases(args)
    ran = 0
    for cfg in cases:
        log("=" * 72)
        log("[case] %s" % cfg["case"])
        missing = _check_inputs(cfg)
        if missing:
            for msg in missing:
                log("  ERROR missing %s" % msg)
            record(cfg["case"], "inputs", "ERROR", "; ".join(missing))
            continue
        if args.stage1:
            cfg["stage1"] = os.path.abspath(args.stage1)
        if args.stage2:
            cfg["stage2"] = os.path.abspath(args.stage2)
        refs = resolve_refs(cfg, args)
        log_refs(cfg, refs)
        if args.list_refs:
            if args.axo_script:
                log("  axo-script %s" % args.axo_script)
            continue
        ran += 1
        CASE_STATE = {
            "case": cfg["case"],
            "counts": cfg["counts"],
            "ref_dir": cfg["ref_dir"],
            "reference": cfg["ref_dir"],
            "prefix": cfg["prefix"],
            "entries": {},
        }
        if args.axo_script and not args.skip_axo:
            fresh = generate_reference_axo(cfg, refs, args)
            if fresh:
                refs["axo"] = fresh
        if not args.skip_outsingle:
            maybe_generate_stage_refs(cfg, args)
            check_outsingle(cfg, args, refs)
        if not args.skip_axo:
            check_axo(cfg, args, refs)
        if not args.skip_e2e:
            check_e2e(cfg, args, refs)
        CASES.append(CASE_STATE)

    if args.json_out and not args.list_refs:
        if CASES:
            payload = build_payload(CASES, args.cohort_label)
            with open(args.json_out, "w") as fh:
                json.dump(payload, fh, indent=2)
            log("wrote %s" % args.json_out)
        else:
            log("no successful case; not writing %s" % args.json_out)

    if not args.list_refs:
        log("")
        log("=" * 72)
        log("summary")
        if not RESULTS:
            log("  (nothing ran)")
        else:
            log("  %-9s %-22s %-5s %s"
                % ("section", "metric", "stat", "detail"))
            for r in RESULTS:
                log("  %-9s %-22s %-5s %s"
                    % (r["section"], r["metric"], r["status"], r["detail"]))
        hard = [r for r in RESULTS if r["hard"] and r["status"] != "OK"]
        if args.strict and hard:
            log("strict: %d hard failure(s)" % len(hard))
            status = 1
        else:
            log("done")
            status = 0
    else:
        status = 0

    if LOG_FH is not None:
        LOG_FH.close()
    if ran == 0 and not args.list_refs:
        return 1
    return status


if __name__ == "__main__":
    sys.exit(main())
