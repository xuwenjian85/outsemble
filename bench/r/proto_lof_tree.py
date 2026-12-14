#!/usr/bin/env python3
"""proto_lof_tree.py -- can the LOF kernel use exact tree search and still
return the same numbers?

Compares, on the real S=753 AXO features:
  A) outsemble lof_batch      (brute force, current)
  B) cKDTree exact neighbours + cKDTree distances
  C) cKDTree exact neighbours + the SAME squared-distance expression as A
     (recomputed only for the k candidates -> bit-identical arithmetic)

Prints max|diff| / corr for B and C and the wall time of each.
"""
import time

import numpy as np
from scipy.spatial import cKDTree

from outsemble import axo as O


def lof_from_neighbors(d2_all_sq, idx, kd_all, n_neighbors=20):
    """Reuse the current formula, but only on the k candidate columns.

    ``kd_all[i]`` is the distance from point i to its own k-th neighbour;
    the reachability distance needs the k-distance of the *neighbour*.
    """
    n = d2_all_sq.shape[0]
    dist = np.sqrt(d2_all_sq[np.arange(n)[:, None], idx])
    reach = np.maximum(dist, kd_all[idx])
    lrd = 1.0 / (reach.mean(axis=1) + 1e-10)
    lrd_nb = lrd[idx]
    return -(lrd_nb.mean(axis=1) / lrd)


def sqdist_all(x):
    sq = (x * x).sum(-1)
    d2 = sq[:, None] + sq[None, :] - 2.0 * np.matmul(x, x.T)
    np.maximum(d2, 0.0, out=d2)
    return d2


def main():
    z = np.load("/tmp/pipe753.npz")
    padj, norm, osp = z["padj"], z["norm"], z["osp"]
    P = -np.log(np.clip(padj, 1e-300, 1.0))
    Q = -np.log(np.clip(osp, 1e-300, 1.0))
    Z = O._zscore_rows(norm)
    devi = O.devi_matrix(P, Z, max(1, int(P.shape[0] * 0.1)), block=32)
    feats = np.stack([Q, devi], -1)
    G, S, _ = feats.shape

    # A: current brute force
    t0 = time.perf_counter()
    a = O.lof_batch(feats, 20)
    ta = time.perf_counter() - t0
    print("A brute force: %.1f s (%.2f ms/gene)" % (ta, 1000 * ta / G))

    # B: tree neighbours, tree distances
    t0 = time.perf_counter()
    b = np.empty((G, S))
    for g in range(G):
        tr = cKDTree(feats[g])
        dist, idx = tr.query(feats[g], k=21)
        idx = idx[:, 1:]
        dist = dist[:, 1:]
        kd_all = dist[:, -1]
        reach = np.maximum(dist, kd_all[idx])
        lrd = 1.0 / (reach.mean(axis=1) + 1e-10)
        b[g] = -(lrd[idx].mean(axis=1) / lrd)
    tb = time.perf_counter() - t0
    print("B kdtree:      %.1f s (%.2f ms/gene)" % (tb, 1000 * tb / G))

    # C: tree neighbours + original distance expression on those k only
    t0 = time.perf_counter()
    c = np.empty((G, S))
    for g in range(G):
        x = feats[g]
        d2 = sqdist_all(x)
        np.fill_diagonal(d2, np.inf)
        kd_all = np.sqrt(np.partition(d2, 19, axis=1)[:, 19])
        idx = np.argpartition(d2, 19, axis=1)[:, :20]
        c[g] = lof_from_neighbors(d2, idx, kd_all, 20)
    tc = time.perf_counter() - t0
    print("C same-arith:  %.1f s (%.2f ms/gene)  [still brute d2]" % (tc, 1000 * tc / G))

    for name, m in (("B", b), ("C", c)):
        d = np.abs(m - a)
        print("%s vs A: max |diff| = %.3e  mean = %.3e  corr = %.10f"
              % (name, d.max(), d.mean(),
                 np.corrcoef(a.ravel(), m.ravel())[0, 1]))
        print("   bit-identical: %s" % np.array_equal(a, m))


if __name__ == "__main__":
    main()
