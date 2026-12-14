#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""profile_outsingle.py -- attribute the OUTSINGLE speed gap.

Runs the ORIGINAL steps (axolotl/outsingle: helpers, fast_zscore_estimation,
optht_svd_zs) with a timer around every step, then the outsemble
implementation on the same matrix, and prints:

  * per-step wall time of the original (read/write, size factors, z-score,
    SVD pass 1, optht, full reconstruction, row std, row standardize,
    transpose pass, extra '-t-zs' write),
  * wall time of the outsemble stages (size_factors, zscore_counts,
    svd_denoise, pvalues) with the same BLAS thread cap,
  * agreement between the two z-score matrices (max |diff|, corr).

Usage:
    python profile_outsingle.py --cts <matrix.tsv> [--skip-transpose]

Run inside py3.12 with the same OMP/OPENBLAS/MKL/NUMEXPR=16 as the grid.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

HELPERS = "/home/xwj/data/work/axolotl/outsingle"
sys.path.insert(0, HELPERS)

import helpers as h              # noqa: E402
import optht                     # noqa: E402
import fast_zscore_estimation    # noqa: E402

import scipy.linalg as sla       # noqa: E402

try:
    from outsemble import outsingle as osg  # noqa: E402
except ImportError:  # py3.12 env does not have the wheel; outsingle is pure python
    sys.path.append(
        "/home/xwj/data/work/pyenv311/lib/python3.11/site-packages")
    from outsemble import outsingle as osg  # noqa: E402

T = []


def tick(name):
    T.append([name, time.perf_counter()])


def tock():
    T[-1][1] = time.perf_counter() - T[-1][1]


def report():
    total = sum(t for _, t in T)
    print("\n%-42s %10s %6s" % ("step", "seconds", "%"))
    for name, t in T:
        print("%-42s %10.2f %5.1f%%" % (name, t, 100 * t / total))
    print("%-42s %10.2f" % ("TOTAL (original steps)", total))
    return total


def orig_recon(data, U, s, VT, k):
    # exactly optht_svd_zs.svd(): padded diagsvd + full matmuls
    S = sla.diagsvd(np.pad(s[:k], (0, len(s) - k)), *data.shape)
    return U.dot(S.dot(VT))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cts", required=True)
    ap.add_argument("--skip-transpose", action="store_true")
    ap.add_argument("--skip-io", action="store_true",
                    help="do not write the intermediate CSVs")
    args = ap.parse_args(argv)

    print("threads: OMP=%s OPENBLAS=%s MKL=%s NUMEXPR=%s"
          % tuple(os.environ.get(k, "-") for k in
                  ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                   "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")))

    work = os.path.join(os.path.dirname(os.path.abspath(args.cts)),
                        "_profile_tmp")
    os.makedirs(work, exist_ok=True)

    tick("1 read cts (pandas)")
    df = h.csv_to_df(args.cts, dtype=np.float64)
    tock()
    print("shape", df.shape)

    tick("2 mpmath size factors")
    sf = h.get_size_factors(df)
    tock()

    tick("3 normalise (counts/sf)")
    data = df.values.astype(np.float64) / sf.reshape((1, df.shape[1]))
    tock()

    tick("4 get_z_scores x2 (original)")
    z_scores, l_ji = fast_zscore_estimation.get_z_scores(data)
    z_scores, _ = fast_zscore_estimation.get_z_scores(data, l_ji)
    tock()

    fz = os.path.join(work, "fzse-zs.csv")
    if not args.skip_io:
        tick("5 write fzse-zs.csv")
        h.save_dfz_to_csv(pd.DataFrame(z_scores, index=df.index,
                                       columns=df.columns), fz)
        tock()
        tick("6 read fzse-zs.csv")
        df2 = h.csv_to_df(fz, dtype=np.float64)
        arr = df2.values
        tock()
    else:
        arr = z_scores

    tick("7 clean_zs")
    data_original = h.clean_zs(arr)
    tock()

    tick("8 SVD pass 1 (full_matrices=True)")
    U, s, VT = sla.svd(data_original)
    tock()

    tick("9 optht rank")
    k = optht.optht(data_original, sv=s, sigma=None)
    tock()
    print("rank(1) =", k)

    tick("10 reconstruct (padded diagsvd x full U)")
    data_new = orig_recon(data_original, U, s, VT, k)
    tock()

    tick("11 row std (python loop, h.std)")
    stds = h.std(data_new, axis=1)[:, 0].reshape((data_new.shape[0], 1))
    tock()

    tick("12 row standardize (python loop, h.transform)")
    z1 = h.transform((data_original - data_new) / stds,
                     h._standardize, axis=1, print_=False, mp=False)
    tock()

    if not args.skip_io:
        tick("13 write -zs.csv")
        h.save_dfz_to_csv(pd.DataFrame(z1, index=df.index,
                                       columns=df.columns),
                          os.path.join(work, "zs.csv"))
        tock()

    if not args.skip_transpose:
        dt = data_original.transpose()
        tick("14 SVD transpose pass")
        U, s, VT = sla.svd(dt)
        tock()
        tick("15 optht transpose")
        k = optht.optht(dt, sv=s, sigma=None)
        tock()
        print("rank(t) =", k)
        tick("16 reconstruct transpose")
        dn = orig_recon(dt, U, s, VT, k)
        tock()
        tick("17 row std transpose")
        sd = h.std(dn, axis=1)[:, 0].reshape((dn.shape[0], 1))
        tock()
        tick("18 row standardize transpose")
        zt = h.transform((dt - dn) / sd, h._standardize, axis=1,
                         print_=False, mp=False)
        tock()
        if not args.skip_io:
            tick("19 write -t-zs.csv (never read)")
            h.save_dfz_to_csv(pd.DataFrame(zt.transpose(), index=df.index,
                                           columns=df.columns),
                              os.path.join(work, "t-zs.csv"))
            tock()

    orig_total = report()

    # ---------------- outsemble ----------------
    print("\n===== outsemble stages (same process/threads) =====")
    O = []

    def ot(name, fn):
        t0 = time.perf_counter()
        r = fn()
        O.append((name, time.perf_counter() - t0))
        return r

    counts = df.values.astype(np.float64)
    sf2 = ot("outsemble size_factors", lambda: osg.size_factors(counts))
    zc = ot("outsemble zscore_counts", lambda: osg.zscore_counts(counts / sf2))
    res = ot("outsemble svd_denoise (1 pass)", lambda: osg.svd_denoise(zc))
    z2, k2 = res
    ot("outsemble pvalues_from_z", lambda: osg.pvalues_from_z(z2))
    o_total = sum(t for _, t in O)
    for name, t in O:
        print("%-42s %10.2f %5.1f%%" % (name, t, 100 * t / o_total))
    print("%-42s %10.2f" % ("TOTAL outsemble", o_total))
    print("rank(outsemble) =", k2)

    # ---------------- agreement ----------------
    n = min(z1.shape[0], z2.shape[0])
    a = np.asarray(z1)[:n]
    b = np.asarray(z2)[:n]
    d = np.abs(a - b)
    print("\nagreement on %d genes x %d samples:" % a.shape)
    print("  max |z_orig - z_outs| = %.3e" % d.max())
    print("  mean |diff| = %.3e" % d.mean())
    print("  corr = %.8f" % np.corrcoef(a.ravel(), b.ravel())[0, 1])

    print("\nSUMMARY  original=%.1f s  outsemble=%.1f s  ratio=%.1fx"
          % (orig_total, o_total, orig_total / o_total))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
