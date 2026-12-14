"""Vectorised OUTSINGLE.

Mirrors ``axolotl/outsingle`` step for step:

1. ``fast_zscore_estimation``: size factors (geometric mean per gene, median
   per sample), normalise, then a log2-ratio z-score with the finite-sample
   ``c4`` correction.
2. ``optht_svd_zs``: SVD denoising with the optimal-hard-threshold rank,
   residual scaling by the MAD-based robust sd, then row standardisation.

Differences (all numerically neutral):

* the mpmath size-factor loop is replaced by ``exp(mean(log()))`` in numpy
  (relative difference ~1e-15),
* the two SVDs use ``full_matrices=False`` (the original allocated a
  20000 x 20000 U/VT, 3.2 GB each, although only ``k`` components are used),
* the per-row Python loops are vectorised,
* the transpose pass is optional (the original computes it and writes
  ``-t-zs`` files that ``outsingle.py`` never reads),
* an all-empty optht threshold is clamped to rank 1 instead of raising.
"""
from __future__ import annotations

import math

import numpy as np
import scipy.linalg as sla
from scipy.stats import norm

from .optht import optht_rank


def size_factors(counts):
    """OUTSINGLE size factors: per-gene geometric mean, per-sample median."""
    counts = np.asarray(counts, dtype=np.float64)
    rows = counts[(counts != 0).all(axis=1)]
    if rows.size == 0:
        return np.ones(counts.shape[1])
    log_mean = np.log(rows).mean(axis=1)
    normed = rows / np.exp(log_mean)[:, None]
    return np.median(normed, axis=0)


def _c4(n):
    try:
        return (math.sqrt(2.0 / (n - 1)) * math.gamma(n / 2.0)
                / math.gamma((n - 1) / 2.0))
    except OverflowError:  # n too big
        return 1 - 1 / 4 / n - 7 / 32 / (n ** 2) - 19 / 128 / (n ** 3)


def _clean_zs(data):
    """Replace +-inf the way ``helpers.clean_zs`` does (in place)."""
    tmp = np.copy(data)
    tmp[np.isinf(tmp)] = 0
    data[np.isinf(data)] = max(7.0, np.abs(tmp).max())
    data[np.isneginf(data)] = min(-7.0, -np.abs(tmp).max())
    return data


def _robust_std_rows(data):
    """Row-wise ``1.4826 * MAD / c4`` (``helpers._std``), vectorised."""
    c4 = _c4(data.shape[1])
    med = np.median(data, axis=1, keepdims=True)
    mad = np.median(np.abs(data - med), axis=1)
    sd = 1.4826 * mad / c4
    return np.where(sd == 0, 1e-15, sd)


def _standardize_rows(data):
    """Row-wise ``(x - mean) / (std(ddof=1) / c4)`` (``helpers._standardize``)."""
    c4 = _c4(data.shape[1])
    mu = data.mean(axis=1, keepdims=True)
    sd = data.std(axis=1, ddof=1) / c4
    return (data - mu) / np.where(sd == 0, 1e-15, sd)[:, None]


def zscore_counts(data):
    """``fast_zscore_estimation.get_z_scores`` (single call; the second call
    in the original is a no-op because it re-uses the same matrix)."""
    data = np.asarray(data, dtype=np.float64)
    c4 = _c4(data.shape[1])
    mu = np.nanmean(data, axis=1, keepdims=True)
    log_ratio = np.log2((data + 1.0) / (mu + 1.0))
    mean_lr = np.nanmean(log_ratio, axis=1, keepdims=True)
    sd = np.nanstd(log_ratio, axis=1, ddof=1) / c4
    sd = np.where(sd == 0, 1e-15, sd)
    return (log_ratio - mean_lr) / sd[:, None]


def svd_denoise(z, transpose=False):
    """One (or both) ``optht_svd_zs`` passes, without intermediate CSVs."""
    data = _clean_zs(np.array(z, dtype=np.float64, copy=True))

    u, s, vt = sla.svd(data, full_matrices=False)
    rank = max(1, optht_rank(data.shape, s))
    recon = (u[:, :rank] * s[:rank]) @ vt[:rank, :]
    sd = _robust_std_rows(recon)
    out = _standardize_rows((data - recon) / sd[:, None])
    if not transpose:
        return out, rank

    dt = data.T
    u, s, vt = sla.svd(dt, full_matrices=False)
    rank_t = max(1, optht_rank(dt.shape, s))
    recon_t = (u[:, :rank_t] * s[:rank_t]) @ vt[:rank_t, :]
    sd_t = _robust_std_rows(recon_t)
    out_t = _standardize_rows((dt - recon_t) / sd_t[:, None])
    return out, out_t, rank, rank_t


def outsingle_z(counts, transpose=False):
    """Return the final OUTSINGLE z-score matrix (and optionally the t pass)."""
    counts = np.asarray(counts, dtype=np.float64)
    sf = size_factors(counts)
    z = zscore_counts(counts / sf[None, :])
    return svd_denoise(z, transpose=transpose)


def outsingle_pvalues(counts, transpose=False):
    """OUTSINGLE p-values ``2 * Phi(-|z|)`` (genes x samples)."""
    res = outsingle_z(counts, transpose=transpose)
    z = res[0]
    return pvalues_from_z(z)


def pvalues_from_z(z):
    return 2.0 * norm.cdf(-np.abs(z))
