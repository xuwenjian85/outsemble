#!/usr/bin/env python3
"""compare_ly111_ref.py -- print the HUWE1 / AS35814 point for the original
(reference) pipeline and the outsemble ly111 q=22 run.

Reference layout (run_orig_python.sh):
  <ref>/outrider/S111/res.txt                  wide padj (rounded 3 dp)
  <ref>/outrider/S111/res.txt_normcounts.gz
  <ref>/outsingle/S111/rep1/outsingle.txt      OUTSINGLE p-values
  <ref>/axolotl/S111/rep1/axo.txt.gz           original AXOLOTL scores
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

GENE = "HUWE1"
SAMPLE = "AS35814"


def load(path):
    return pd.read_csv(path, sep="\t", index_col=0)


def point(df, gene=GENE, sample=SAMPLE):
    if gene not in df.index or sample not in df.columns:
        return None
    col = df[sample].astype(float)
    val = float(col.loc[gene])
    rank = float(col.rank(method="average", ascending=True).loc[gene])
    return val, rank, int(col.notna().sum())


def global_sig(df, value, threshold, le):
    arr = df.to_numpy(dtype=float)
    mask = arr <= threshold if le else arr < threshold
    vals = arr[mask]
    if le:
        n_le = int((vals <= value).sum())
    else:
        n_le = int((vals <= value).sum())
    return int(mask.sum()), n_le


def fmt_point(label, df, threshold, le):
    got = point(df)
    if got is None:
        return "%s: target missing (shape %s)" % (label, df.shape)
    val, rank, n = got
    nsig, nle = global_sig(df, val, threshold, le)
    return ("%s: value=%g  within-sample rank=%.1f of %d  "
            "global significant=%d  #%d among them"
            % (label, val, rank, n, nsig, nle))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="results/2026-12-03_ly111/orig_py")
    ap.add_argument("--outs", default="results/2026-12-03_ly111")
    args = ap.parse_args(argv)

    ref = args.ref
    outs = args.outs
    ref_axo = load(os.path.join(ref, "axolotl/S111/rep1/axo.txt.gz"))
    ref_padj = load(os.path.join(ref, "outrider/S111/res.txt"))
    ref_osp = load(os.path.join(ref, "outsingle/S111/rep1/outsingle.txt"))
    out_axo = load(os.path.join(outs, "ly111_q22_axo.tsv.gz"))
    out_padj = load(os.path.join(outs, "ly111_q22_outrider_padj.tsv.gz"))
    out_osp = load(os.path.join(outs, "ly111_q22_outsingle_p.tsv.gz"))

    print("target: gene=%s sample=%s" % (GENE, SAMPLE))
    print("reference shapes: axo=%s padj=%s osp=%s"
          % (ref_axo.shape, ref_padj.shape, ref_osp.shape))
    print("outsemble shapes: axo=%s padj=%s osp=%s"
          % (out_axo.shape, out_padj.shape, out_osp.shape))
    print()
    for label, df, thr, le in (
            ("reference AXO", ref_axo, -2.0, True),
            ("reference OUTRIDER padj", ref_padj, 0.05, False),
            ("reference OUTSINGLE p", ref_osp, 0.01, False),
            ("outsemble AXO", out_axo, -2.0, True),
            ("outsemble OUTRIDER padj", out_padj, 0.05, False),
            ("outsemble OUTSINGLE p", out_osp, 0.01, False)):
        print(fmt_point(label, df, thr, le))

    # R OUTRIDER wide zScore / normcounts (pValue is not kept by prep).
    for label, fname in (("zScore", "res.txt_zScore.gz"),
                         ("normcounts", "res.txt_normcounts.gz")):
        path = os.path.join(ref, "outrider/S111", fname)
        if os.path.isfile(path):
            df = load(path)
            if GENE in df.index and SAMPLE in df.columns:
                print("reference R %s at target: %g"
                      % (label, float(df.loc[GENE, SAMPLE])))

    # Same-sample context.
    if GENE in out_axo.index and SAMPLE in out_axo.columns:
        col = out_axo[SAMPLE].astype(float)
        print("\noutsemble AXO sample context: min=%.2f max=%.2f "
              "median=%.2f; target percentile=%.1f%%"
              % (col.min(), col.max(), col.median(),
                 100.0 * (col < col.loc[GENE]).mean()))
    if GENE in ref_axo.index and SAMPLE in ref_axo.columns:
        col = ref_axo[SAMPLE].astype(float)
        print("reference AXO sample context: min=%.2f max=%.2f "
              "median=%.2f; target percentile=%.1f%%"
              % (col.min(), col.max(), col.median(),
                 100.0 * (col < col.loc[GENE]).mean()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
