"""End-to-end pipeline: OUTRIDER -> OUTSINGLE -> AXO, all in memory.

Each method can be run on its own:

============  ==========================================================
``outrider``  NB autoencoder + p-values (bundled OUTRIDER core)
``outsingle`` size factors + SVD denoising (numpy only)
``axo``       all of the above, then the AXO outlier score
============  ==========================================================
"""
from __future__ import annotations

import os
import time

import numpy as np

from .axo import axo_scores
from .io import read_counts, write_matrix
from .outsingle import outsingle_z, pvalues_from_z

METHODS = ("outrider", "outsingle", "axo")
_METHOD_ALIASES = {"all": "axo", "full": "axo"}


def _outrider_core():
    """Import the OUTRIDER core that is bundled under ``outsemble._outrider``."""
    try:
        from ._outrider import outrider as od
    except ImportError as exc:  # native extension not built
        raise ImportError(
            "outsemble was installed without its OUTRIDER extension "
            "(_outrider/_ol). Reinstall from a wheel/source tree where the "
            "native extension could be built; `outsemble outsingle` still "
            "works without it."
        ) from exc
    return od


def outrider_normcounts(counts, norm_f, min_e=0.5):
    """OUTRIDER ``counts(ods, normalized=TRUE)``.

    This is **not** ``counts / sizeFactors``: ``OUTRIDER::counts`` divides the
    observed counts by the fitted normalization factors (the autoencoder's
    expected counts, ``normF``), floors them at ``minE`` and rescales each gene
    by its expected log geometric mean::

        norm = K / pmax(normF, minE) * exp(mean(log(pmax(normF, minE))))

    This is what the real axolotl ``run_mymethod.py`` AXO step consumes.
    Note that the synthetic 20k benchmark reference was generated with
    ``K / sizeFactors`` instead (see ``results/2026-10-27_axo_bench``), so its
    normcounts column differs even though the AXO scores agree to one cell.
    """
    counts = np.asarray(counts, dtype=np.float64)
    e = np.maximum(np.asarray(norm_f, dtype=np.float64), min_e)
    e_lgm = np.exp(np.mean(np.log(e), axis=1))
    return counts / e * e_lgm[:, None]


def normalize_method(method):
    method = _METHOD_ALIASES.get(str(method).lower(), str(method).lower())
    if method not in METHODS:
        raise ValueError("method must be one of %s, got %r"
                         % (", ".join(METHODS), method))
    return method


def default_prefix(counts_path):
    """Default output basename for a counts path."""
    prefix = os.path.basename(counts_path)
    for suffix in (".gz", ".tsv", ".txt", ".csv"):
        if prefix.endswith(suffix):
            prefix = prefix[: -len(suffix)]
    return prefix


def run_pipeline(counts_path, outdir=None, prefix=None, q=None, threads=16,
                 method="axo", percent=0.1, n_neighbors=20,
                 outsingle_transpose=False, axo_seed=0, axo_block=32,
                 axo_lof_block=256, axo_replace_zeros=True,
                 axo_lof_engine="brute",
                 write=True, verbose=True):
    """Run one, two or all three stages on a counts TSV.

    Parameters
    ----------
    counts_path : str
        Genes x samples TSV (optionally gzipped).
    outdir : str, optional
        Output directory; nothing is written when ``None`` or ``write=False``.
    prefix : str, optional
        Output basename (default: input basename without extension).
    q : int, optional
        OUTRIDER encoding dimension; default ``max(2, n_samples // 3)``,
        matching ``axolotl/outrider_pred_dim.R``.
    threads : int
        Threads for the OUTRIDER fit (default: 16).
    method : {"outrider", "outsingle", "axo"}
        Which stage(s) to run.  ``axo`` runs all three; the AXO score needs
        OUTRIDER **p-values** (not padj) and OUTSINGLE p-values.

    Returns
    -------
    dict with the matrices, ``timings`` and ``outputs`` (path + shape of every
    file written).  Stages that were not run are ``None``.
    """
    method = normalize_method(method)
    need_outrider = method in ("outrider", "axo")
    need_outsingle = method in ("outsingle", "axo")
    need_axo = method == "axo"

    timings = {}
    outputs = {}
    t_start = time.perf_counter()

    counts, genes, samples = read_counts(counts_path)
    n_genes, n_samples = counts.shape
    if q is None:
        q = max(2, n_samples // 3)
    timings["read"] = time.perf_counter() - t_start
    if verbose:
        print("input: %d genes x %d samples  method=%s  q=%d"
              % (n_genes, n_samples, method, q), flush=True)

    padj = pvalue = zscore = l2fc = normcounts = sf = fit = None
    if need_outrider:
        od = _outrider_core()
        t = time.perf_counter()
        fit = od.fit_outrider(counts, q=q, n_threads=threads, verbose=verbose)
        results = od.compute_results(counts, fit)
        timings["outrider"] = time.perf_counter() - t
        padj = results["padj"]
        pvalue = results["pvalue"]
        zscore = results["zscore"]
        l2fc = results["l2fc"]
        sf = np.asarray(fit["sf"], dtype=np.float64).ravel()
        normcounts = outrider_normcounts(counts, fit["normF"])
        if verbose:
            print("OUTRIDER: %.2f s (%d iterations)"
                  % (timings["outrider"], fit["iterations"]), flush=True)

    outsingle_p = outsingle_z_mat = outsingle_t_z_mat = None
    if need_outsingle:
        t = time.perf_counter()
        outsingle_res = outsingle_z(counts, transpose=outsingle_transpose)
        outsingle_z_mat = outsingle_res[0]
        if outsingle_transpose:
            outsingle_t_z_mat = outsingle_res[1]
        outsingle_p = pvalues_from_z(outsingle_z_mat)
        timings["outsingle"] = time.perf_counter() - t
        if verbose:
            print("OUTSINGLE: %.2f s" % timings["outsingle"], flush=True)

    axo = None
    if need_axo:
        t = time.perf_counter()
        axo = axo_scores(pvalue, normcounts, outsingle_p,
                         window_percent=percent, n_neighbors=n_neighbors,
                         seed=axo_seed, block=axo_block,
                         lof_block=axo_lof_block,
                         replace_zeros=axo_replace_zeros,
                         lof_engine=axo_lof_engine)
        timings["axo"] = time.perf_counter() - t
        if verbose:
            print("AXO: %.2f s" % timings["axo"], flush=True)

    if write and outdir is not None:
        os.makedirs(outdir, exist_ok=True)
        if prefix is None:
            prefix = default_prefix(counts_path)
        base = os.path.join(outdir, prefix)

        def emit(key, suffix, mat, fmt="%.6g"):
            path = base + suffix
            write_matrix(path, mat, genes, samples, fmt)
            outputs[key] = {"path": path, "shape": tuple(mat.shape)}

        t = time.perf_counter()
        if need_outrider:
            emit("outrider_padj", "_outrider_padj.tsv.gz", padj)
            emit("outrider_pvalue", "_outrider_pvalue.tsv.gz", pvalue)
            emit("outrider_zscore", "_outrider_zscore.tsv.gz", zscore)
            emit("outrider_normcounts", "_outrider_normcounts.tsv.gz",
                 normcounts)
        if need_outsingle:
            emit("outsingle_z", "_outsingle_z.tsv.gz", outsingle_z_mat)
            emit("outsingle_p", "_outsingle_p.tsv.gz", outsingle_p)
            if outsingle_t_z_mat is not None:
                # The transpose pass is samples x genes; write it with that
                # orientation so the row/column labels stay meaningful.
                path = base + "_outsingle_t_z.tsv.gz"
                write_matrix(path, outsingle_t_z_mat, samples, genes)
                outputs["outsingle_t_z"] = {
                    "path": path,
                    "shape": tuple(outsingle_t_z_mat.shape),
                }
        if need_axo:
            emit("axo", "_axo.tsv.gz", np.round(axo, 2), "%.2f")
        timings["write"] = time.perf_counter() - t
        if verbose:
            print("write: %.2f s -> %s_*" % (timings["write"], base), flush=True)

    timings["total"] = time.perf_counter() - t_start
    return {
        "method": method,
        "counts": counts,
        "genes": genes,
        "samples": samples,
        "q": q,
        "sf": sf,
        "fit": fit,
        "padj": padj,
        "pvalue": pvalue,
        "zscore": zscore,
        "l2fc": l2fc,
        "normcounts": normcounts,
        "outsingle_p": outsingle_p,
        "outsingle_z": outsingle_z_mat,
        "outsingle_t_z": outsingle_t_z_mat,
        "axo": axo,
        "timings": timings,
        "outputs": outputs,
        "params": {
            "q": q,
            "threads": threads,
            "percent": percent,
            "n_neighbors": n_neighbors,
            "outsingle_transpose": outsingle_transpose,
            "axo_seed": axo_seed,
            "axo_block": axo_block,
            "axo_lof_block": axo_lof_block,
            "axo_lof_engine": axo_lof_engine,
            "axo_replace_zeros": axo_replace_zeros,
        },
    }


def run_outrider(counts_path, **kwargs):
    """Run only OUTRIDER (see :func:`run_pipeline`)."""
    kwargs.pop("method", None)
    return run_pipeline(counts_path, method="outrider", **kwargs)


def run_outsingle(counts_path, **kwargs):
    """Run only OUTSINGLE (see :func:`run_pipeline`)."""
    kwargs.pop("method", None)
    return run_pipeline(counts_path, method="outsingle", **kwargs)


def run_axo(counts_path, **kwargs):
    """Run OUTRIDER + OUTSINGLE + AXO (see :func:`run_pipeline`)."""
    kwargs.pop("method", None)
    return run_pipeline(counts_path, method="axo", **kwargs)
