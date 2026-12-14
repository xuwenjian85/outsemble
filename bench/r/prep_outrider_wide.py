#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
prep_outrider_wide.py -- the `general.postprocess('outrider', ...)` step, but
only for the three matrices AXOLOTL actually consumes, and without the
per-cell `applymap` (vectorised, same rounding rule).

The original postprocess pivots the long `results(ods, all=TRUE)` table six
times (raw / zScore / l2fc / normcounts / pValue / padj) and applies a scalar
Python function to every one of the 43.6 M cells at 5k.  ``run_mymethod.py``
reads three of them in the legacy padj semantics and three in the corrected
pValue semantics:

    <res>            wide padj (column `ds` after the rename)
    <res>_normcounts.gz
    <res>_zScore.gz
    <res>_pValue.gz  (needed by axolotl_script/run_mymethod.py)

so we write these.  Rounding rule is unchanged: padj values > 0.01 are
rounded to 3 decimals, values <= 0.01 are kept.

Usage:
    python prep_outrider_wide.py <results.txt> <counts_gene.tsv>
"""
from __future__ import annotations

import sys
import time

import pandas as pd


def pivot(df, value, genes, samples):
    wide = df.pivot(index="Gene", columns="Sample", values=value)
    common = [g for g in genes if g in wide.index]
    return wide.loc[common, [s for s in samples if s in wide.columns]]


def main(argv=None):
    argv = argv or sys.argv[1:]
    res, cts = argv[0], argv[1]

    genes = pd.read_csv(cts, sep="\t", usecols=[0]).iloc[:, 0].tolist()
    samples = pd.read_csv(cts, sep="\t", nrows=0).columns[1:].tolist()

    t0 = time.perf_counter()
    df = pd.read_csv(res, sep="\t",
                     usecols=["geneID", "sampleID", "padjust", "pValue",
                              "normcounts", "zScore"])
    df = df.rename(columns={"geneID": "Gene", "sampleID": "Sample",
                            "padjust": "ds"})
    print("[prep] long table %.1f M rows, %.1f s"
          % (len(df) / 1e6, time.perf_counter() - t0))

    for value, path, rounding in (
        ("pValue", res + "_pValue.gz", False),
        ("normcounts", res + "_normcounts.gz", False),
        ("zScore", res + "_zScore.gz", False),
        ("ds", res, True),
    ):
        t1 = time.perf_counter()
        wide = pivot(df, value, genes, samples)
        if rounding:
            wide = wide.where(wide <= 0.01, wide.round(3))
        wide.to_csv(path, sep="\t")
        print("[prep] %-10s %s  shape=%s  %.1f s"
              % (value, path, wide.shape, time.perf_counter() - t1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
