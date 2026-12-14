#!/usr/bin/env python3
"""verify_axo_scale.py -- brute vs tree LOF on the real AXO inputs at a given
scale, using exactly the same inputs the benchmark uses.

  python verify_axo_scale.py --size 2000 --counts cts_WHLBLD_s753_g8719.tsv.gz

Runs OUTRIDER + OUTSINGLE once, then axo_scores with lof_engine="brute" and
"tree", printing time, max|diff|, and the tie-fallback rate.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

import outsemble.axo as A
from outsemble.io import read_counts
from outsemble.pipeline import _outrider_core, outrider_normcounts
from outsemble.outsingle import outsingle_z, pvalues_from_z


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts", required=True)
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--q", type=int, default=42)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--iterations", type=int, default=8)
    ap.add_argument("--lof-block", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261124)
    ap.add_argument("--save", default=None, help="optional npz path")
    args = ap.parse_args(argv)

    base, genes, samples = read_counts(args.counts)
    donors = base.shape[1]
    if args.size == donors:
        K = base
    else:
        rng = np.random.default_rng(args.seed)
        idx = rng.integers(0, donors, size=args.size)
        K = rng.poisson(np.take(base, idx, axis=1)).astype(np.float64,
                                                          copy=False)

    t = time.perf_counter()
    od = _outrider_core()
    fit = od.fit_outrider(K, q=args.q, n_threads=args.threads,
                          iterations=args.iterations, convergence=0.0,
                          verbose=False)
    res = od.compute_results(K, fit)
    pvalue = res["pvalue"]
    normcounts = outrider_normcounts(K, fit["normF"])
    z = outsingle_z(K)[0]
    outsingle_p = pvalues_from_z(z)
    print("inputs %s ready in %.0f s (q=%d)" % (pvalue.shape,
          time.perf_counter() - t, args.q), flush=True)
    if args.save:
        np.savez(args.save, pval=pvalue, norm=normcounts, osp=outsingle_p)

    out = {}
    for eng in ("brute", "tree"):
        stats = {}
        orig = A.lof_batch_tree

        def wrapped(x, n_neighbors=20, tie_fallback=True, stats_=None,
                    _o=orig, _s=stats):
            return _o(x, n_neighbors, tie_fallback, _s)

        t = time.perf_counter()
        if eng == "tree":
            A.lof_batch_tree = wrapped
            try:
                score = A.axo_scores(pvalue, normcounts, outsingle_p,
                                     lof_block=args.lof_block, lof_engine=eng)
            finally:
                A.lof_batch_tree = orig
            out["fallback_rows"] = stats.get("fallback_rows", 0)
        else:
            score = A.axo_scores(pvalue, normcounts, outsingle_p,
                                 lof_block=args.lof_block, lof_engine=eng)
        out[eng + "_s"] = time.perf_counter() - t
        out[eng] = score
        print("%-5s %8.1f s" % (eng, out[eng + "_s"]), flush=True)

    d = np.abs(out["brute"] - out["tree"])
    rows = out["brute"].size
    print(json.dumps({
        "size": args.size,
        "brute_s": round(out["brute_s"], 1),
        "tree_s": round(out["tree_s"], 1),
        "speedup": round(out["brute_s"] / out["tree_s"], 2),
        "max_abs_diff": float(d.max()),
        "mean_abs_diff": float(d.mean()),
        "cells_differing": int((d != 0).sum()),
        "cells": int(rows),
        "fallback_rows": out.get("fallback_rows", 0),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
