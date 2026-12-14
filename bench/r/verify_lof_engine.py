#!/usr/bin/env python3
"""verify_lof_engine.py -- bitwise comparison of lof_engine='brute' vs 'tree'
on the real S=753 AXO inputs, plus fallback statistics.

  python verify_lof_engine.py /tmp/pipe753.npz
"""
import sys
import time

import numpy as np

import outsemble.axo as A


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/pipe753.npz"
    z = np.load(path)
    op = z["pval"] if "pval" in z.files else z["padj"]
    norm, osp = z["norm"], z["osp"]

    t0 = time.perf_counter()
    a = A.axo_scores(op, norm, osp, lof_block=8, lof_engine="brute")
    ta = time.perf_counter() - t0

    stats = {"fb": 0, "rows": 0}
    orig = A.lof_batch_tree

    def wrapped(x, n_neighbors=20, tie_fallback=True, stats_=None):
        s = {}
        r = orig(x, n_neighbors, tie_fallback, s)
        stats["fb"] += s.get("fallback_rows", 0)
        stats["rows"] += x.shape[0] * x.shape[1]
        return r

    A.lof_batch_tree = wrapped
    t0 = time.perf_counter()
    b = A.axo_scores(op, norm, osp, lof_block=8, lof_engine="tree")
    tb = time.perf_counter() - t0
    A.lof_batch_tree = orig

    d = np.abs(a - b)
    print("brute  %.1f s" % ta)
    print("tree   %.1f s  (%.1fx faster)" % (tb, ta / tb))
    print("max |diff| = %.3e   mean = %.3e" % (d.max(), d.mean()))
    print("bit-identical: %s" % np.array_equal(a, b))
    print("fallback rows: %d / %d = %.4f%%"
          % (stats["fb"], stats["rows"], 100.0 * stats["fb"] / stats["rows"]))
    nz = int((d != 0).sum())
    print("cells differing: %d / %d" % (nz, d.size))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
