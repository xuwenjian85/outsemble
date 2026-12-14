"""Standalone OUTRIDER pipeline: pure Python glue on top of the pybind11 kernels.

Reimplements the R OUTRIDER()/fitAutoencoder() semantics bit-for-bit in intent:
  estimateSizeFactors -> (OHT q estimate) -> autoencoder fit
    (PCA init -> D/theta init -> [E -> D -> theta] x iterations)
  -> predictC -> computePvalues (two-sided nbinom) -> padj (BY, per sample)
  -> computeZscores (row-standardized log2fc)
No R runtime required; the C++/OpenMP kernels do the heavy lifting.
"""
import argparse
import csv
import gzip
import os
import sys
import time

import numpy as np

from . import _ol


# --------------------------------------------------------------------------
# helpers mirroring R semantics
# --------------------------------------------------------------------------

def _trimmed_mean(a, trim=0.125, axis=1):
    """R mean(x, trim=1/8): mean of sorted slice [floor(n*trim)+1, n-floor(n*trim)].
    R's do_mean accumulates in long double over the sorted slice, then
    divides and casts — replicated here 1:1 (np.mean's pairwise sum differs
    by ulps and propagates through the theta init into the AE fit)."""
    LD = np.longdouble
    n = a.shape[axis]
    lo = int(np.floor(n * trim)) + 1
    hi = n + 1 - lo
    cnt = hi - lo + 1
    srt = np.sort(a, axis=axis)
    sl = [slice(None)] * srt.ndim
    sl[axis] = slice(lo - 1, hi)          # R uses 1-based inclusive bounds
    sl2 = srt[tuple(sl)]                  # (G, cnt) when axis == 1
    other = 1 - axis
    out = np.empty(sl2.shape[other])
    for g in range(sl2.shape[other]):
        vals = (sl2[g, :] if axis == 1 else sl2[:, g]).tolist()
        s = LD(0)
        for v in vals:
            s += LD(v)
        out[g] = float(s / LD(cnt))
    return out


def estimate_size_factors(K):
    """DESeq2-style median-of-ratios on the log geometric gene means."""
    k = np.asarray(K, float)
    lgm = np.log(k).mean(axis=1)                       # rowMeans(log(counts))
    sf = np.empty(k.shape[1])
    for s in range(k.shape[1]):
        cnts = np.log(k[:, s])
        ok = np.isfinite(lgm) & (k[:, s] > 0)
        sf[s] = np.exp(np.median(cnts[ok] - lgm[ok]))
    return sf


def robust_mom_theta(K, min_theta=1e-2, max_theta=1e3, min_mu=0.01):
    """robustMethodOfMomentsOfTheta (DESeq2 trimmedCellVariance flavor)."""
    k = np.asarray(K, float)
    mue = np.maximum(_trimmed_mean(k, 1 / 8), min_mu)
    se = (k - mue[:, None]) ** 2
    see = _trimmed_mean(se, 1 / 8)
    ve = 1.51 * see
    theta = mue ** 2 / (ve - mue)
    theta[theta < 0] = max_theta
    return np.clip(theta, min_theta, max_theta)


def loss_ed(k, predC, theta, thetaC, n_threads):
    """lossEDFastCpp on the current fit state. k & predC: S x G."""
    theta_mat = np.ascontiguousarray(thetaC[:, None] * theta[None, :])  # S x G
    return _ol.loss_ed(np.ascontiguousarray(k), np.ascontiguousarray(predC),
                       theta_mat, n_threads)


# --------------------------------------------------------------------------
# q auto: Optimal Hard Thresholding (Gavish & Donoho 2014, via OUTRIDER)
# --------------------------------------------------------------------------

def _optimal_svht_coef(beta):
    return np.sqrt(2 * (beta + 1) + 8 * beta /
                   (beta + 1 + np.sqrt(beta * beta + 14 * beta + 1)))


def _median_marchenko_pastur(ncols, nrows):
    """Bisection on the MP-distribution CDF (quadgk equivalent, tol 0.001)."""
    beta = ncols / nrows
    bminus = (1 - np.sqrt(beta)) ** 2
    bplus = (1 + np.sqrt(beta)) ** 2

    from scipy.integrate import quad
    gamma = nrows / ncols                              # svr = ndf/pdim
    a = bminus
    b = bplus

    def dmp(x):
        if x <= a or x >= b:
            return 0.0
        return gamma / (2 * np.pi * x) * np.sqrt((x - a) * (b - x))

    def cdf(x):
        if x <= a:
            return 0.0
        if x >= b:
            return 1.0 - (1.0 - gamma if gamma < 1 else 0.0) * 0  # no atom in integrand
        return quad(dmp, a, x, limit=200)[0]

    lob = float(bminus)
    hib = float(bplus)
    while hib - lob > 1e-3:
        x = np.linspace(lob, hib, 10)
        y = np.array([cdf(v) for v in x])
        if np.any(y < 0.5):
            lob = x[y < 0.5].max()
        if np.any(y > 0.5):
            hib = x[y > 0.5].min()
    return (hib + lob) / 2.0


def estimate_best_q(K, sf, verbose=True):
    """Outrider estimateBestQ(useOHT=TRUE) on raw counts + size factors."""
    norm = np.asarray(K, float) / sf[None, :]
    lc = np.log2((norm + 1) / (norm.mean(axis=1, keepdims=True) + 1))
    z = (lc - lc.mean(axis=1, keepdims=True)) / \
        lc.std(axis=1, ddof=1, keepdims=True)

    if z.shape[1] / z.shape[0] > 1:
        z = z.T
    sv = np.linalg.svd(z, compute_uv=False)
    beta = z.shape[1] / z.shape[0]
    coef = _optimal_svht_coef(beta) / \
        np.sqrt(_median_marchenko_pastur(z.shape[1], z.shape[0]))
    cutoff = coef * np.median(sv)
    if np.any(sv > cutoff):
        q = int(np.max(np.nonzero(sv > cutoff)[0]) + 1)
    else:
        q = 2
    if verbose:
        print('Optimal encoding dimension: %d' % q)
    return max(q, 2)


# --------------------------------------------------------------------------
# core fit
# --------------------------------------------------------------------------

def _p_adjust_by(p):
    """stats::p.adjust(method='BY') exact port for a single 1-D vector."""
    p = np.asarray(p, float)
    n = p.size
    # q <- sum(1/(1L:lp)): elementwise double division, summed in long double
    terms = 1.0 / np.arange(1.0, n + 1.0)
    LD = np.longdouble
    s = LD(0)
    for t in terms.tolist():
        s += LD(t)
    q = float(s)
    o = np.argsort(-p, kind='stable')                  # order(p, decreasing=TRUE)
    i_desc = np.arange(n, 0, -1).astype(float)         # lp:1L
    adj = np.minimum.accumulate(q * n / i_desc * p[o])
    adj = np.minimum(adj, 1.0)
    out = np.empty(n)
    out[o] = adj
    return out


def p_values(K, normF, theta, thetaC, n_threads=0):
    """pValMatrix, alternative='two.sided': 2*min(0.5, P<=x, P>=x).
    Uses R's own mathlib (TOMS708 bratio via pnbinom_mu/dnbinom_mu) so the
    result is bit-identical to R's pnbinom()/dnbinom() at finite size."""
    theta_mat = np.ascontiguousarray(theta[:, None] * thetaC[None, :])
    return _ol.pval_matrix(np.ascontiguousarray(K),
                           theta_mat,
                           np.ascontiguousarray(normF))


def z_scores(K, normF):
    """R ZscoreMatrix: l2fc = log2(counts+1) - log2(normF+1) with libm log2;
    Z = (l2fc - rowMeans(l2fc)) / rowSds(l2fc) where rowMeans uses base R's
    long-double accumulation and rowSds replicates matrixStats rowVars
    (double sequential sums + refine mean correction)."""
    l2 = _ol.log2_(np.ascontiguousarray(K + 1.0)) - \
        _ol.log2_(np.ascontiguousarray(normF + 1.0))
    mean = _ol.rowmeans_ld(l2)
    sd = _ol.row_sd(l2)
    z = (l2 - mean[:, None]) / sd[:, None]
    return z, l2


def fit_outrider(K, q=None, theta_range=(1e-2, 1e3), convergence=1e-5,
                 iterations=15, n_threads=None, verbose=True):
    """Full OUTRIDER() autoencoder pipeline. K: G x S integer-ish count matrix."""
    n_threads = int(n_threads or os.environ.get('OUTRIDER_NTHREADS', 16))
    t0 = time.time()

    K = np.asarray(K, float, order='C')
    G, S = K.shape
    n_threads = min(n_threads, S)  # avoid oversubscription warnings

    # -- size factors --
    sf = np.ascontiguousarray(_ol.init_sf(K))          # glibc log/exp, bit-parity

    # -- q --
    q = int(q or estimate_best_q(K, sf, verbose))
    if verbose:
        print('Using q: %d  (G=%d S=%d threads=%d)' % (q, G, S, n_threads))

    # -- transforms: bit-exact ports of the R accessors --
    x = np.ascontiguousarray(_ol.init_x(K, sf))        # x(ods): S x G
    b0 = np.ascontiguousarray(_ol.init_b(K))           # rowMeans(log(k+1))

    # -- PCA init: bit-exact R pcaMethods::pca loadings --
    # prep(colMeans(ld) center) + La.svd dgesdd (jobz='S', query-then-real).
    # Uses the same openblas the R reference links (md5-verified); result is
    # thread-count invariant.
    V = np.ascontiguousarray(_ol.pca_loadings(x, q))   # G x q
    theta = robust_mom_theta(K, *theta_range)          # G
    thetaC = np.ones(S)

    k_t = np.ascontiguousarray(K.T)                    # S x G kernels view
    mask_t = np.ones((G, S), bool)                     # exclusion masks (G x S)
    mask_s = mask_t.T                                  # S x G

    tol_theta = float(np.finfo(float).eps ** 0.25)

    def pred_counts(E, D, b):
        # 精确复刻 R predictMatC 的 C++ 链（Arma gemm + glibc exp），使 μ
        # 与 R 逐位一致 -> θ Brent 落点一致
        return np.ascontiguousarray(_ol.predict_c(x, E, D, b, sf))   # S x G

    # initial loss
    predC = pred_counts(V, V, b0)
    lossList = [loss_ed(k_t, predC, theta, thetaC, n_threads)]
    if verbose:
        print('Initial PCA loss: %.10g' % lossList[0])

    # init D (E(ods) == D(ods) == V at this point)
    dres = _ol.fit_d_all(k_t, _ol.h_mat(x, V), V, b0, sf, mask_t, theta, thetaC,
                         -100.0, 100.0, 100, 5, 1e7, 0.0, n_threads)
    par = dres['par']
    D, b = np.ascontiguousarray(par[:, 1:]), np.ascontiguousarray(par[:, 0])
    E = V                                                # E(ods) stays V so far
    predC = pred_counts(V, D, b)
    lossList.append(loss_ed(k_t, predC, theta, thetaC, n_threads))

    # init theta
    thres = _ol.est_theta(K, predC.T, mask_t, thetaC, theta_range[0],
                          theta_range[1], tol_theta, n_threads)
    theta = thres['theta']
    predC = pred_counts(V, D, b)
    lossList.append(loss_ed(k_t, predC, theta, thetaC, n_threads))

    current_loss = lossList[-1]
    converged = False
    for it in range(1, iterations + 1):
        # E step (R updateE: starts from the CURRENT E(ods), i.e. V only at
        # iteration 1 where E(ods) == V)
        eres = _ol.est_e(E, D, k_t, b, x, sf, theta, mask_s, thetaC,
                         -100.0, 100.0, 100, 5, 1e7, 0.0, n_threads)
        E = np.ascontiguousarray(eres['E'])
        predC = pred_counts(E, D, b)
        lossList.append(loss_ed(k_t, predC, theta, thetaC, n_threads))

        # D step (R updateD: D <- D(ods); the fit starts from the CURRENT D,
        # not from E — only at init D are the two identical)
        dres = _ol.fit_d_all(k_t, _ol.h_mat(x, E), D, b, sf, mask_t, theta, thetaC,
                             -100.0, 100.0, 100, 5, 1e7, 0.0, n_threads)
        par = dres['par']
        D = np.ascontiguousarray(par[:, 1:])
        b = np.ascontiguousarray(par[:, 0])
        predC = pred_counts(E, D, b)
        lossList.append(loss_ed(k_t, predC, theta, thetaC, n_threads))

        # theta step
        thres = _ol.est_theta(K, predC.T, mask_t, thetaC, theta_range[0],
                              theta_range[1], tol_theta, n_threads)
        theta = thres['theta']
        predC = pred_counts(E, D, b)
        lossList.append(loss_ed(k_t, predC, theta, thetaC, n_threads))

        diffs = np.abs(current_loss - np.array(lossList[-4:-1]))
        if verbose:
            print('iter %2d  loss %.10g  (max recent diff %.3g, %.1fs)'
                  % (it, lossList[-1], diffs.max(), time.time() - t0))
        if np.all(diffs < convergence):
            converged = True
            break
        current_loss = lossList[-1]

    if verbose:
        print('fit %s: final loss %.10g, %d iterations, %.1fs'
              % ('converged' if converged else 'max-iters',
                 lossList[-1], it, time.time() - t0))

    # final state
    normF_T = predC                                    # S x G predicted counts
    normF = normF_T.T                                  # G x S normalizationFactors

    return {
        'q': q, 'sf': sf, 'E': E, 'D': D, 'b': b, 'theta': theta,
        'thetaC': thetaC, 'normF': normF, 'lossList': np.array(lossList),
        'converged': converged, 'iterations': it,
        'E_convergence': eres['convergence'],
        'D_fail': dres['fail'].copy(),
    }


def compute_results(K, res, method='BY'):
    """P-values, adjusted P-values (BY per sample), Z-scores."""
    K = np.asarray(K, float)
    p = p_values(K, res['normF'], res['theta'], res['thetaC'])
    padj = np.column_stack([_p_adjust_by(p[:, s]) for s in range(p.shape[1])])
    z, l2fc = z_scores(K, res['normF'])
    return {'pvalue': p, 'padj': padj, 'zscore': z, 'l2fc': l2fc}


# --------------------------------------------------------------------------
# I/O + CLI
# --------------------------------------------------------------------------

def read_counts(path):
    op = gzip.open if path.endswith('.gz') else open
    lines = []
    header = None
    gene_names = []
    with op(path, 'rt') as fh:
        first = True
        for line in fh:
            parts = line.rstrip('\n').split('\t')
            if first:
                header = parts[1:] if len(parts) > 1 else None
                first = False
                continue
            gene_names.append(parts[0])
            lines.append([0.0 if v in ('', 'NA') else v for v in parts[1:]])
    K = np.array(lines, float, order='C')
    return K, (gene_names or None), (header or None)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description='Standalone OUTRIDER (pybind11 kernels, no R)')
    ap.add_argument('counts', help='count matrix as TSV (genes x samples), first column gene ids')
    ap.add_argument('-o', '--out', default='outrider_results.csv',
                    help='output CSV (sample,gene,padj,pvalue,zscore)')
    ap.add_argument('-q', '--enc-dim', type=int, default=None,
                    help='encoding dimension q (default: OHT auto)')
    ap.add_argument('-t', '--threads', type=int, default=None)
    ap.add_argument('--save-state', default=None,
                    help='optional .npz with theta/E/D/loss for debugging')
    args = ap.parse_args(argv)

    K, genes, samples = read_counts(args.counts)
    t0 = time.time()
    res = fit_outrider(K, q=args.enc_dim, n_threads=args.threads)
    out = compute_results(K, res)
    print('total %.1fs' % (time.time() - t0))

    if samples is None:
        samples = ['sample_%d' % i for i in range(K.shape[1])]
    if genes is None:
        genes = ['gene_%d' % i for i in range(K.shape[0])]

    with open(args.out, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['sample', 'gene', 'padj', 'pvalue', 'zscore'])
        for s in range(K.shape[1]):
            w.writerows(zip([samples[s]] * K.shape[0], genes,
                            out['padj'][:, s], out['pvalue'][:, s],
                            out['zscore'][:, s]))
    print('wrote %s' % args.out)

    if args.save_state:
        np.savez_compressed(args.save_state, **{
            'q': res['q'], 'sf': res['sf'], 'E': res['E'], 'D': res['D'],
            'b': res['b'], 'theta': res['theta'], 'thetaC': res['thetaC'],
            'normF': res['normF'], 'lossList': res['lossList'],
            'iterations': res['iterations'], 'converged': res['converged'],
        })
        print('wrote %s' % args.save_state)


if __name__ == '__main__':
    main()
