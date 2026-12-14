#!/usr/bin/env python
"""End-to-end benchmark on the 20k x 128 cohort.

Run on the server with 16 BLAS threads::

    OPENBLAS_NUM_THREADS=16 OMP_NUM_THREADS=16 \
    /home/xwj/data/work/pyenv311/bin/python bench/bench_big.py \
        --counts /tmp/axo_bench/big.tsv --outdir /tmp/outsemble_bench

Pick a method with ``--method outrider|outsingle|axo``.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from outsemble.pipeline import METHODS, run_pipeline


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts", default="/tmp/axo_bench/big.tsv")
    ap.add_argument("--outdir", default="/tmp/outsemble_bench")
    ap.add_argument("-m", "--method", choices=METHODS, default="axo")
    ap.add_argument("--q", type=int, default=42)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    res = run_pipeline(
        args.counts,
        outdir=args.outdir,
        prefix="big",
        q=args.q,
        threads=args.threads,
        method=args.method,
        write=True,
        verbose=True,
    )
    wall = time.perf_counter() - t0
    report = dict(res["timings"])
    report["method"] = res["method"]
    report["wall"] = wall
    report["peak_rss_gb"] = rss_gb()
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(report, fh, indent=2, sort_keys=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
