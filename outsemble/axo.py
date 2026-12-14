"""AXO: correlation-constrained outlier score, fully vectorised.

Re-implements ``axolotl/run_mymethod.py``:

    P = -log(pvalue_outrider)          # original uses pValue, not padj
    Q = -log(p_outsingle)
    Z = rowwise zscore(normcounts)
    corr = pearson(Z), diagonal := 0  (exact zeros replaced by U(0, 1e-3))
    devi[g] = |mean(P[top 0.1% correlated genes]) - P[g]|
    score[g] = -LOF([Q[g], devi[g]], n_neighbors=20)

The 20k x 20k correlation matrix is never materialised: correlations are
computed in gene blocks and only the top-k indices are kept.  LOF is
re-implemented as a batched numpy kernel (verified to agree with
``sklearn.neighbors.LocalOutlierFactor`` to ~1e-16).
"""
from __future__ import annotations

import numpy as np

FLOOR = 1e-300  # -log(0) guard


def _zscore_rows(x):
    mu = x.mean(axis=1, keepdims=True)
    sd = x.std(axis=1, ddof=1, keepdims=True)
    sd = np.where(sd == 0, 1.0, sd)
    return (x - mu) / sd


def devi_matrix(score, z, k, block=32, seed=0, replace_zeros=True):
    """Compute the AXO devi feature without a G x G matrix."""
    g_total, n_samples = score.shape
    out = np.empty_like(score)
    zt = np.ascontiguousarray(z.T)
    rng = np.random.default_rng(seed)
    for start in range(0, g_total, block):
        stop = min(start + block, g_total)
        block_z = z[start:stop]
        corr = block_z @ zt / (n_samples - 1)
        if replace_zeros:
            zero = corr == 0
            if zero.any():
                corr[zero] = rng.uniform(0.0, 1e-3, int(zero.sum()))
        corr[np.arange(stop - start), np.arange(start, stop)] = 0.0
        top = np.argpartition(-corr, k - 1, axis=1)[:, :k]
        out[start:stop] = np.abs(
            score[top].mean(axis=1) - score[start:stop])
    return out


def lof_batch(x, n_neighbors=20):
    """Batched ``LocalOutlierFactor`` negative_outlier_factor_.

    ``x`` is (B, S, F); returns (B, S).  Uses the sklearn semantics:
    the query point is not its own neighbour, ``kdist`` is the distance to the
    ``n_neighbors``-th other point, and ``lrd = 1 / (mean(reach) + 1e-10)``.
    """
    b, n, _ = x.shape
    k = min(n_neighbors, n - 1)
    sq = (x * x).sum(-1)
    d2 = sq[:, :, None] + sq[:, None, :] - 2.0 * np.matmul(x, x.transpose(0, 2, 1))
    np.maximum(d2, 0.0, out=d2)
    d2[:, np.arange(n), np.arange(n)] = np.inf

    kth = np.partition(d2, k - 1, axis=-1)[..., k - 1]
    idx = np.argpartition(d2, k - 1, axis=-1)[..., :k]
    dist = np.sqrt(np.take_along_axis(d2, idx, axis=-1))
    kdist = np.sqrt(kth)
    kdist_nb = np.take_along_axis(
        np.broadcast_to(kdist[:, None, :], (b, n, n)), idx, axis=-1)
    reach = np.maximum(dist, kdist_nb)
    lrd = 1.0 / (reach.mean(axis=-1) + 1e-10)
    lrd_nb = np.take_along_axis(
        np.broadcast_to(lrd[:, None, :], (b, n, n)), idx, axis=-1)
    return -(lrd_nb.mean(axis=-1) / lrd)


def lof_batch_tree(x, n_neighbors=20, tie_fallback=True, stats=None):
    """Exact tree-based LOF; same numbers as :func:`lof_batch`.

    Neighbours come from an exact ``cKDTree``; distances are recomputed with
    the same expression as ``lof_batch``.  Rows where the brute-force
    formula's cancellation could change the neighbour choice (a zero
    distance, or k-th distance within 1e-12 of the (k+1)-th) are handed back
    to ``lof_batch`` for that gene, so the neighbour sets are identical to
    the brute-force kernel.  The scores are numerically equivalent but not
    bit-identical (max |Delta| ~1e-12): the 20 reachability values are summed
    in tree order instead of partition order.

    Memory is O(S*k) per gene and independent of the batch size ``b``: only
    one gene's candidate set is materialised at a time.
    """
    from scipy.spatial import cKDTree

    b, n, _ = x.shape
    k = min(n_neighbors, n - 1)
    extra = 1 if k + 1 < n else 0
    out = np.empty((b, n))
    sq = (x * x).sum(-1)
    n_fb = 0
    for g in range(b):
        xg = x[g]
        sqg = sq[g]
        nn = cKDTree(xg).query(xg, k=k + 1 + extra)[1][:, 1:]
        cand = nn[:, :k + extra]
        # same distance expression as lof_batch, evaluated on the candidates only
        d2_all = (sqg[:, None] + sqg[cand]
                  - 2.0 * np.matmul(xg[cand], xg[..., None])[..., 0])
        np.maximum(d2_all, 0.0, out=d2_all)
        d2 = d2_all[:, :k]
        kth = np.partition(d2, k - 1, axis=1)[:, k - 1]
        bad = (d2 <= 0.0).any(axis=1)
        if extra:
            # tie or cancellation at the k / k+1 boundary: brute could differ
            bad |= kth >= d2_all[:, k]
        if tie_fallback and bad.any():
            out[g] = lof_batch(xg[None], n_neighbors)[0]
            n_fb += int(bad.sum())
            continue
        d = np.sqrt(d2)
        kd = d.max(axis=1)
        reach = np.maximum(d, kd[cand[:, :k]])
        lrd = 1.0 / (reach.mean(axis=1) + 1e-10)
        out[g] = -(lrd[cand[:, :k]].mean(axis=1) / lrd)
    if stats is not None:
        stats["fallback_rows"] = stats.get("fallback_rows", 0) + n_fb
    return out


def axo_scores(outrider_p, normcounts, outsingle_p, window_percent=0.1,
               n_neighbors=20, block=32, lof_block=256, seed=0,
               replace_zeros=True, lof_engine="brute"):
    """Return the AXO score matrix (genes x samples), unrounded.

    ``outrider_p`` is the OUTRIDER **p-value** matrix (not padj).
    ``window_percent`` is in percent units: the original AXOLOTL default
    ``0.1`` selects the top 0.1% correlated genes, not 10%.
    """
    outrider_p = np.asarray(outrider_p, dtype=np.float64)
    normcounts = np.asarray(normcounts, dtype=np.float64)
    outsingle_p = np.asarray(outsingle_p, dtype=np.float64)
    if not (outrider_p.shape == normcounts.shape == outsingle_p.shape):
        raise ValueError("outrider_p / normcounts / outsingle_p shapes differ")

    score = -np.log(np.clip(outrider_p, FLOOR, 1.0))
    q = -np.log(np.clip(outsingle_p, FLOOR, 1.0))
    z = _zscore_rows(normcounts)

    g_total = score.shape[0]
    k = max(1, int(g_total * window_percent / 100.0))
    devi = devi_matrix(score, z, k, block=block, seed=seed,
                       replace_zeros=replace_zeros)

    feats = np.stack([q, devi], axis=-1)
    if lof_engine not in ("brute", "tree"):
        raise ValueError("lof_engine must be 'brute' or 'tree'")
    out = np.empty(score.shape)
    for start in range(0, g_total, lof_block):
        stop = min(start + lof_block, g_total)
        chunk = feats[start:stop]
        if lof_engine == "tree":
            out[start:stop] = lof_batch_tree(chunk, n_neighbors)
        else:
            out[start:stop] = lof_batch(chunk, n_neighbors)
    return out
