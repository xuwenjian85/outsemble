#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
outsingle_stage.py -- run the ORIGINAL OutSingle steps from
`axolotl/outsingle.py`, but measure each step.

The original wrapper does exactly this, in order:

    temp = read(cts); temp.index.name = None; temp -> <cts>_norowname.txt
    python outsingle/fast_zscore_estimation.py <cts>_norowname.txt
    python outsingle/optht_svd_zs.py <cts>_norowname-fzse-zs.csv
    score = read(<cts>_norowname-fzse-zs-svd-optht-zs-pv.csv)
    score.index = temp.index; score -> <out>

We call the same two scripts with the same arguments, wrap each child in
`/usr/bin/time -v` (so the peak RSS of the child is measured, not the
wrapper's), and print a JSON record.

Usage:
    python outsingle_stage.py --cts <cts.tsv> --out <outsingle.txt> \
        --logdir <dir> --json <dir>/stage.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time

import pandas as pd

HMS_RE = re.compile(r"Elapsed \(wall clock\) time[^:]*:\s*"
                    r"(?:(\d+):)?(\d+):(\d+(?:\.\d+)?)")
MS_RE = re.compile(r"Elapsed \(wall clock\) time[^:]*:\s*(\d+):(\d+(?:\.\d+)?)")
RSS_RE = re.compile(r"Maximum resident set size \(kbytes\):\s*(\d+)")

HELPERS = "/home/xwj/data/work/axolotl/outsingle"
PY = "/home/xwj/micromamba/envs/py3.12/bin/python"


def parse_time(text):
    m = HMS_RE.search(text)
    if m:
        h = int(m.group(1)) if m.group(1) else 0
        return h * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    m = MS_RE.search(text)
    if m:
        return int(m.group(1)) * 60 + float(m.group(2))
    return None


def timed(cmd, log_path):
    t0 = time.perf_counter()
    with open(log_path, "w") as fh:
        fh.write("# " + " ".join(cmd) + "\n")
        subprocess.run(["/usr/bin/time", "-v"] + cmd, stdout=fh,
                       stderr=fh, check=True)
    wall = time.perf_counter() - t0
    text = open(log_path, errors="replace").read()
    rss = RSS_RE.search(text)
    return {"cmd": " ".join(cmd), "wall_s": round(wall, 2),
            "peak_gib": round(int(rss.group(1)) / 1024.0 / 1024.0, 3)
            if rss else None,
            "log": log_path}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--logdir", required=True)
    ap.add_argument("--json", required=True)
    args = ap.parse_args(argv)

    os.makedirs(args.logdir, exist_ok=True)
    steps = []

    # step 0: strip the row-name header, exactly like outsingle.py
    t0 = time.perf_counter()
    cts = pd.read_csv(args.cts, sep="\t", index_col=0, header=0)
    cts.index.name = None
    no_row = args.cts + "_norowname.txt"
    cts.to_csv(no_row, sep="\t")
    steps.append({"cmd": "write norowname", "wall_s": round(time.perf_counter() - t0, 2),
                  "peak_gib": None, "log": None})

    zs_csv = os.path.splitext(no_row)[0] + "-fzse-zs.csv"
    steps.append(timed([PY, os.path.join(HELPERS, "fast_zscore_estimation.py"),
                        no_row],
                       os.path.join(args.logdir, "outsingle_1_zscore.log")))
    pv_csv = os.path.splitext(zs_csv)[0] + "-svd-optht-zs-pv.csv"
    steps.append(timed([PY, os.path.join(HELPERS, "optht_svd_zs.py"), zs_csv],
                       os.path.join(args.logdir, "outsingle_2_svd.log")))

    t0 = time.perf_counter()
    score = pd.read_csv(pv_csv, sep="\t", index_col=0, header=0)
    score.index = cts.index
    score.to_csv(args.out, sep="\t", index=True, header=True)
    steps.append({"cmd": "restore gene names", "wall_s": round(time.perf_counter() - t0, 2),
                  "peak_gib": None, "log": None})

    for f in [no_row, zs_csv, pv_csv]:
        if os.path.exists(f):
            os.remove(f)

    total = sum(s["wall_s"] for s in steps)
    peaks = [s["peak_gib"] for s in steps if s["peak_gib"]]
    rec = {"method": "outsingle_original", "cells": int(cts.size),
           "genes": int(cts.shape[0]), "samples": int(cts.shape[1]),
           "total_s": round(total, 2), "peak_gib": max(peaks) if peaks else None,
           "steps": steps}
    with open(args.json, "w") as fh:
        json.dump(rec, fh, indent=2)
    print("[outsingle] total %.1f s  peak %s GiB  -> %s"
          % (total, rec["peak_gib"], args.json))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
