#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""prepare_matrices.py -- build the count matrices for the R OUTRIDER grid.

Same resampling as ``bench/bench_scale.py`` (Track A), so the R run sees
byte-identical matrices to the outsemble run:

    d_j  ~ Uniform{0 .. 753-1}          (donor column, with replacement)
    K[:, j] ~ Poisson(K_base[:, d_j])

S = 753 is the real GTEx Whole Blood matrix (no resampling).

Usage
-----
    python prepare_matrices.py --sizes 753,1000,2000,5000 \
        --base /home/xwj/data/work/cts_WHLBLD_s753_g8719.tsv.gz \
        --outdir /home/xwj/data/work/scale_data --seed 20261124

Writes ``cts_WHLBLD_s<S>_g<G>.tsv`` (plain TSV, genes x samples) plus
``manifest.json`` with the md5 of ``int64(K).tobytes()`` for every matrix.
Existing files are reused when the md5 matches.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

import numpy as np
import pandas as pd

# md5 of the matrices already used by the outsemble runs (checked when known)
KNOWN_MD5 = {
    5000: "ee4c3cd095b5f739be6fb2136e879e9c",
}


def build(base, size, seed):
    """Return (K int64 G x S, genes, md5)."""
    df = pd.read_csv(base, sep="\t", index_col=0)
    base_arr = df.to_numpy(dtype=np.float64)
    if size == base_arr.shape[1]:
        K = base_arr.astype(np.int64)
    else:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, base_arr.shape[1], size)
        K = np.take(base_arr, idx, axis=1)
        K = rng.poisson(K).astype(np.float64, copy=False)
        K = K.astype(np.int64, copy=False)
    md5 = hashlib.md5(K.tobytes()).hexdigest()
    return K, [str(g) for g in df.index], md5


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sizes", default="753,1000,2000,5000")
    ap.add_argument("--base",
                    default="/home/xwj/data/work/cts_WHLBLD_s753_g8719.tsv.gz")
    ap.add_argument("--outdir", default="/home/xwj/data/work/scale_data")
    ap.add_argument("--seed", type=int, default=20261124)
    args = ap.parse_args(argv)

    os.makedirs(args.outdir, exist_ok=True)
    manifest_path = os.path.join(args.outdir, "manifest.json")
    manifest = {}
    if os.path.isfile(manifest_path):
        with open(manifest_path) as fh:
            manifest = json.load(fh)

    for size in [int(s) for s in args.sizes.split(",") if s.strip()]:
        t0 = time.time()
        K, genes, md5 = build(args.base, size, args.seed)
        path = os.path.join(args.outdir,
                            "cts_WHLBLD_s%d_g%d.tsv" % (size, len(genes)))
        if os.path.isfile(path) and manifest.get(str(size), {}).get("md5") == md5:
            print("[reuse] %s (md5 %s)" % (path, md5[:12]))
        else:
            pd.DataFrame(K, index=genes,
                         columns=["s%05d" % i for i in range(K.shape[1])]
                         ).to_csv(path, sep="\t")
            print("[write] %s  %.1f s" % (path, time.time() - t0))

        manifest[str(size)] = {
            "path": path,
            "genes": len(genes),
            "samples": int(K.shape[1]),
            "cells": int(K.size),
            "md5": md5,
            "expected_md5": KNOWN_MD5.get(size),
            "md5_ok": (KNOWN_MD5.get(size) is None) or KNOWN_MD5[size] == md5,
            "bytes": os.path.getsize(path),
            "seed": args.seed,
        }
        if not manifest[str(size)]["md5_ok"]:
            raise SystemExit("md5 mismatch for S=%d: %s != %s"
                             % (size, md5, KNOWN_MD5[size]))

    with open(manifest_path, "w") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
    print("wrote %s" % manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
