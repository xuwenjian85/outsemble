#!/usr/bin/env python3
"""measure_stage_one.py -- one fresh-process measurement of one outsemble stage.

Used by ``measure_gtex_stages.py``; prints exactly one JSON line.

Stages
------
outrider   read counts, then OUTRIDER fit + compute_results (write=False)
outsingle  read counts, then OUTSINGLE z + p-values
axo        load outrider-p (fallback padj)/normcounts/outsingle-p from .npz,
           then AXO scores

Times exclude input I/O; peak RSS is the whole fresh process (inputs included),
matching the WHLBLD ``measure_stage_753.py`` convention.
"""
from __future__ import annotations

import argparse
import json
import resource
import time

import numpy as np


def peak_gib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0 / 1024.0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["outrider", "outsingle", "axo"],
                    required=True)
    ap.add_argument("--counts", default=None)
    ap.add_argument("--inputs", default=None, help="npz with padj/norm/osp")
    ap.add_argument("--q", type=int, default=None)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--lof-engine", default="brute", choices=["brute", "tree"])
    ap.add_argument("--lof-block", type=int, default=256)
    args = ap.parse_args(argv)

    if args.stage == "outrider":
        from outsemble.io import read_counts
        from outsemble.pipeline import _outrider_core

        K, genes, samples = read_counts(args.counts)
        od = _outrider_core()
        t = time.perf_counter()
        fit = od.fit_outrider(K, q=args.q, n_threads=args.threads,
                              verbose=False)
        od.compute_results(K, fit)
        secs = time.perf_counter() - t
        extra = {"shape": list(K.shape), "iterations": int(fit["iterations"])}
    elif args.stage == "outsingle":
        from outsemble.io import read_counts
        from outsemble.outsingle import outsingle_z, pvalues_from_z

        K, genes, samples = read_counts(args.counts)
        t = time.perf_counter()
        z = outsingle_z(K)[0]
        pvalues_from_z(z)
        secs = time.perf_counter() - t
        extra = {"shape": list(z.shape)}
    else:
        from outsemble.axo import axo_scores

        d = np.load(args.inputs)
        op = d["pval"] if "pval" in d.files else d["padj"]
        norm, osp = d["norm"], d["osp"]
        t = time.perf_counter()
        s = axo_scores(op, norm, osp, lof_block=args.lof_block,
                       lof_engine=args.lof_engine)
        secs = time.perf_counter() - t
        extra = {"shape": list(s.shape), "lof_engine": args.lof_engine}

    print(json.dumps({"stage": args.stage, "seconds": round(secs, 3),
                      "peak_gib": round(peak_gib(), 3), **extra}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
