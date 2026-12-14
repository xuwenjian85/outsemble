#!/usr/bin/env python3
"""measure_stage_753.py -- standalone time / peak RSS of one outsemble stage
at S=753, in a fresh process, so that stages can be compared point-by-point.

  python measure_stage_753.py --stage outsingle --counts cts_WHLBLD_s753_g8719.tsv.gz
  python measure_stage_753.py --stage axo --inputs /tmp/pipe753.npz

Prints one JSON line: {"stage": ..., "seconds": ..., "peak_gib": ...}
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
    ap.add_argument("--stage", choices=["outsingle", "axo"], required=True)
    ap.add_argument("--counts", default=None)
    ap.add_argument("--inputs", default=None)
    ap.add_argument("--lof-block", type=int, default=8)
    args = ap.parse_args(argv)

    if args.stage == "outsingle":
        from outsemble.io import read_counts
        from outsemble.outsingle import outsingle_z, pvalues_from_z
        K, genes, samples = read_counts(args.counts)
        t = time.perf_counter()
        z = outsingle_z(K)[0]
        p = pvalues_from_z(z)
        secs = time.perf_counter() - t
        extra = {"shape": list(z.shape)}
    else:
        from outsemble.axo import axo_scores
        d = np.load(args.inputs)
        op = d["pval"] if "pval" in d.files else d["padj"]
        norm, osp = d["norm"], d["osp"]
        t = time.perf_counter()
        s = axo_scores(op, norm, osp, lof_block=args.lof_block,
                       lof_engine="tree")
        secs = time.perf_counter() - t
        extra = {"shape": list(s.shape)}

    print(json.dumps({"stage": args.stage, "seconds": round(secs, 2),
                      "peak_gib": round(peak_gib(), 3), **extra}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
