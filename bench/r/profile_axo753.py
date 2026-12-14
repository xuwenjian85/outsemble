#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""profile_axo753.py -- why does the outsemble AXO stage lose to the original
Python AXOLOTL at large S, when it wins at 753?

Runs both implementations on the SAME 753-sample inputs and times:
  original: pandas zscore, np.corrcoef, per-gene devi loop, per-gene
            sklearn LocalOutlierFactor.
  outsemble: vectorised zscore, blockwise devi (no G x G matrix),
            batched brute-force LOF at lof_block = 8 / 32 / 256.

Usage:
  python profile_axo753.py --outrider <orig_py/outrider/S753> \
      --outsingle <outsingle.txt> [--genes 8719]
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/xwj/data/work/axolotl")
from run_mymethod import zscore, corrmat, devi, compute_prediction  # noqa: E402
from sklearn.neighbors import LocalOutlierFactor  # noqa: E402

try:
    from outsemble import axo as O
except ImportError:
    sys.path.append(
        "/home/xwj/data/work/pyenv311/lib/python3.11/site-packages")
    from outsemble import axo as O

T = []


def run(name, fn):
    t0 = time.perf_counter()
    r = fn()
    T.append((name, time.perf_counter() - t0))
    return r


def show(title):
    print("\n== %s ==" % title)
    for name, t in T:
        print("%-46s %8.2f s" % (name, t))
    print("%-46s %8.2f s" % ("TOTAL", sum(t for _, t in T)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--outrider", required=True)
    ap.add_argument("--outsingle", required=True)
    ap.add_argument("--genes", type=int, default=0,
                    help="limit genes for the original LOF loop (0 = all)")
    args = ap.parse_args(argv)

    R = args.outrider
    padj = run("read padj (res.txt)", lambda: pd.read_csv(
        os.path.join(R, "res.txt"), sep="\t", index_col=0))
    norm = run("read normcounts.gz", lambda: pd.read_csv(
        os.path.join(R, "res.txt_normcounts.gz"), sep="\t", index_col=0))
    zsc = run("read zScore.gz", lambda: pd.read_csv(
        os.path.join(R, "res.txt_zScore.gz"), sep="\t", index_col=0))
    osp = run("read outsingle.txt", lambda: pd.read_csv(
        args.outsingle, sep="\t", index_col=0))
    print("shapes", padj.shape, norm.shape, zsc.shape, osp.shape)

    # ---------------- original ----------------
    z = run("ORIG zscore (pandas row transform)", lambda: zscore(norm))
    corr = run("ORIG corrmat (np.corrcoef)", lambda: corrmat(z))
    genes = z.index
    window = int(norm.shape[0] * 0.1)
    gl = genes[:args.genes] if args.genes else genes

    dscore = -np.log(np.clip(padj.values, 1e-300, 1.0))
    dscore = pd.DataFrame(dscore, index=padj.index, columns=padj.columns)

    def devi_loop():
        out = []
        for g in gl:
            out.append(devi(abs, corr, dscore, window, g))
        return pd.concat(out, axis=1, keys=gl).T

    dev = run("ORIG devi loop (%d genes, nlargest+loc.mean)" % len(gl),
              devi_loop)
    feat = run("ORIG concat features (pandas stack)",
               lambda: pd.concat([f.stack() for f in [osp, dev]], axis=1,
                                 keys=["outsingleP", "devi_feature"]))
    array_g = padj.index[:len(gl)]

    def lof_loop():
        rows = [compute_prediction(feat.loc[g, :].values) for g in array_g]
        return np.vstack(rows)

    sub = run("ORIG LOF loop (sklearn, %d genes)" % len(array_g), lof_loop)
    show("ORIGINAL AXOLOTL (753)")

    # per-call cost
    t0 = time.perf_counter()
    for g in genes[:30]:
        compute_prediction(feat.loc[g, :].values)
    dt = (time.perf_counter() - t0) / 30
    print("sklearn LOF per gene: %.2f ms -> 8,719 genes = %.0f s"
          % (1000 * dt, 8719 * dt))

    # ---------------- outsemble ----------------
    T.clear()
    P = run("OUT prep -log(padj)", lambda: -np.log(
        np.clip(padj.values.astype(float), 1e-300, 1.0)))
    Q = run("OUT prep -log(p_outsingle)", lambda: -np.log(
        np.clip(osp.values.astype(float), 1e-300, 1.0)))
    Z = run("OUT zscore rows (vectorised)", lambda: O._zscore_rows(
        norm.values.astype(float)))
    k = max(1, int(P.shape[0] * 0.1))
    devi_o = run("OUT devi_matrix (block=32)", lambda: O.devi_matrix(
        P, Z, k, block=32))
    feats = run("OUT stack features", lambda: np.stack([Q, devi_o], -1))
    show("OUTSEMBLE AXO (753, up to devi)")

    # LOF: one block size at a time, full matrix
    for B in (8, 32, 256):
        T.clear()

        def lof_all(B=B):
            out = np.empty(P.shape)
            for s in range(0, P.shape[0], B):
                e = min(s + B, P.shape[0])
                out[s:e] = O.lof_batch(feats[s:e], 20)
            return out

        lo = run("OUT lof_batch (lof_block=%d)" % B, lof_all)
        show("OUTSEMBLE LOF lof_block=%d" % B)
        if B == 8:
            ref = lo

    t0 = time.perf_counter()
    O.lof_batch(feats[:30], 20)
    dt = (time.perf_counter() - t0) / 30
    print("outsemble LOF per gene: %.2f ms -> 8,719 genes = %.0f s"
          % (1000 * dt, 8719 * dt))

    # agreement on the genes the original loop covered
    g0 = len(array_g)
    a = sub
    b = ref[:g0]
    print("\nagreement LOF (first %d genes, %d samples):" % (g0, a.shape[1]))
    print("  max |diff| = %.3e  corr = %.8f"
          % (np.abs(a - b).max(), np.corrcoef(a.ravel(), b.ravel())[0, 1]))
    print("  devi max |diff| = %.3e"
          % np.abs(dev.values - devi_o[:len(dev)]).max())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
