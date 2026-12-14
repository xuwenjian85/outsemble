#!/usr/bin/env python3
"""rerun_axo_from_matrices.py -- recompute AXO from saved OUTRIDER/OUTSINGLE
matrices, without rerunning OUTRIDER or OUTSINGLE.

Uses the corrected AXOLOTL semantics:
  * OUTRIDER p-value (not padj)
  * devi window = 0.1% of genes (window_percent=0.1)

  python rerun_axo_from_matrices.py \
      --pvalue ly111_q22_outrider_pvalue.tsv.gz \
      --normcounts ly111_q22_outrider_normcounts.tsv.gz \
      --outsingle ly111_q22_outsingle_p.tsv.gz \
      --output ly111_q22_axo.tsv.gz
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd

from outsemble.axo import axo_scores
from outsemble.io import write_matrix


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pvalue", required=True)
    ap.add_argument("--normcounts", required=True)
    ap.add_argument("--outsingle", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--percent", type=float, default=0.1,
                    help="devi window in percent (0.1 = 0.1%%)")
    ap.add_argument("--neighbors", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--block", type=int, default=32)
    ap.add_argument("--lof-block", type=int, default=256)
    ap.add_argument("--lof-engine", default="brute", choices=["brute", "tree"])
    args = ap.parse_args(argv)

    p = pd.read_csv(args.pvalue, sep="\t", index_col=0)
    n = pd.read_csv(args.normcounts, sep="\t", index_col=0)
    o = pd.read_csv(args.outsingle, sep="\t", index_col=0)
    for name, df in (("normcounts", n), ("outsingle", o)):
        if list(df.index) != list(p.index) or list(df.columns) != list(p.columns):
            raise ValueError("%s labels differ from pvalue matrix" % name)

    t = time.perf_counter()
    axo = axo_scores(p.to_numpy(dtype=np.float64),
                     n.to_numpy(dtype=np.float64),
                     o.to_numpy(dtype=np.float64),
                     window_percent=args.percent,
                     n_neighbors=args.neighbors, seed=args.seed,
                     block=args.block, lof_block=args.lof_block,
                     lof_engine=args.lof_engine)
    seconds = time.perf_counter() - t
    axo = np.round(axo, 2)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
    write_matrix(args.output, axo, list(p.index), list(p.columns), "%.2f")
    print("wrote %s  shape=%s  axo<=-2=%d  time=%.2fs"
          % (args.output, axo.shape, int((axo <= -2).sum()), seconds))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
