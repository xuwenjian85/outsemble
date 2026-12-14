#!/usr/bin/env python3
"""run_ly111_q37.py -- ly111 q = S//3 experiment (OUTRIDER + AXO only).

OUTSINGLE does not depend on q, so this reuses the existing q=22 OUTSINGLE
p-value matrix instead of recomputing it.  OUTRIDER is refit at q=37, then AXO
is scored from that fit plus the reused OUTSINGLE p-values.

  python run_ly111_q37.py \
      --counts cts_copy/ly_111/cts_B_s111_g11310.tsv.gz \
      --outdir results/2026-12-03_ly111/q37 \
      --outsingle-p results/2026-12-03_ly111/ly111_q22_outsingle_p.tsv.gz
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from outsemble.axo import axo_scores
from outsemble.io import write_matrix
from outsemble.pipeline import run_pipeline


def main(argv=None):
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts", default=os.path.join(
        here, "cts_copy", "ly_111", "cts_B_s111_g11310.tsv.gz"))
    ap.add_argument("--outdir", default=os.path.join(
        here, "results", "2026-12-03_ly111", "q37"))
    ap.add_argument("--prefix", default="ly111_q37")
    ap.add_argument("--q", type=int, default=37)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--outsingle-p", default=os.path.join(
        here, "results", "2026-12-03_ly111", "ly111_q22_outsingle_p.tsv.gz"))
    ap.add_argument("--percent", type=float, default=0.1,
                    help="devi window in percent (0.1 = 0.1%%, original AXOLOTL)")
    ap.add_argument("--neighbors", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--block", type=int, default=32)
    ap.add_argument("--lof-block", type=int, default=256)
    ap.add_argument("--lof-engine", default="brute", choices=["brute", "tree"])
    args = ap.parse_args(argv)

    if not os.path.isfile(args.counts):
        ap.error("counts not found: %s" % args.counts)
    if not os.path.isfile(args.outsingle_p):
        ap.error("OUTSINGLE p matrix not found: %s" % args.outsingle_p)
    os.makedirs(args.outdir, exist_ok=True)

    t_all = time.perf_counter()
    print("OUTRIDER q=%d ..." % args.q, flush=True)
    res = run_pipeline(args.counts, outdir=args.outdir, prefix=args.prefix,
                       q=args.q, threads=args.threads, method="outrider",
                       verbose=True)

    osp_df = pd.read_csv(args.outsingle_p, sep="\t", index_col=0)
    if list(osp_df.index) != list(res["genes"]) or \
            list(osp_df.columns) != list(res["samples"]):
        osp_df = osp_df.reindex(index=res["genes"], columns=res["samples"])
        print("reindexed reused OUTSINGLE p matrix to OUTRIDER labels",
              flush=True)
    osp = osp_df.to_numpy(dtype=np.float64)
    if not np.isfinite(osp).all():
        raise ValueError("reused OUTSINGLE p matrix has non-finite values")

    t_axo = time.perf_counter()
    print("AXO from q=%d OUTRIDER + reused q=22 OUTSINGLE p ..." % args.q,
          flush=True)
    axo = axo_scores(res["pvalue"], res["normcounts"], osp,
                     window_percent=args.percent, n_neighbors=args.neighbors,
                     seed=args.seed, block=args.block,
                     lof_block=args.lof_block, lof_engine=args.lof_engine)
    axo_rounded = np.round(axo, 2)
    write_matrix(os.path.join(args.outdir, args.prefix + "_axo.tsv.gz"),
                 axo_rounded, res["genes"], res["samples"], "%.2f")
    axo_seconds = time.perf_counter() - t_axo
    total_seconds = time.perf_counter() - t_all

    meta = {
        "q": args.q,
        "threads": args.threads,
        "counts": os.path.abspath(args.counts),
        "outdir": os.path.abspath(args.outdir),
        "prefix": args.prefix,
        "outsingle_p_reused": os.path.abspath(args.outsingle_p),
        "timings_s": {
            "read": res["timings"].get("read"),
            "outrider": res["timings"].get("outrider"),
            "axo": axo_seconds,
            "write_outrider": res["timings"].get("write"),
            "total": total_seconds,
        },
        "iterations": res["fit"]["iterations"] if res["fit"] else None,
        "shape": list(res["counts"].shape),
        "sig": {
            "outrider_padj_lt_0.05": int((res["padj"] < 0.05).sum()),
            "axo_le_-2": int((axo_rounded <= -2.0).sum()),
        },
        "axo_lof_engine": args.lof_engine,
        "axo_lof_block": args.lof_block,
        "axo_percent": args.percent,
        "axo_neighbors": args.neighbors,
        "axo_seed": args.seed,
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    meta_path = os.path.join(args.outdir, args.prefix + "_run.json")
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1, ensure_ascii=False)
        fh.write("\n")

    print("wrote %s" % os.path.join(args.outdir, args.prefix + "_axo.tsv.gz"))
    print("wrote %s" % meta_path)
    print("timings: outrider=%.2fs axo=%.2fs total=%.2fs"
          % (meta["timings_s"]["outrider"] or 0.0, axo_seconds, total_seconds))
    print("sig: OUTRIDER padj<0.05=%d  AXO<=-2=%d"
          % (meta["sig"]["outrider_padj_lt_0.05"], meta["sig"]["axo_le_-2"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
