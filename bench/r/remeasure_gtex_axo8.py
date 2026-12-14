#!/usr/bin/env python3
"""remeasure_gtex_axo8.py -- re-measure only the AXO stage at lof_block=8.

The first GTEx stage pass used lof_block=256, which is much slower than the
WHLBLD stage benchmark (lof_block=8) and than the observed pipeline AXO time.
This script keeps the existing OUTRIDER / OUTSINGLE records, replaces
``axo`` / ``axo_tree`` with block-8 measurements, and rewrites stage_s*.json.

  python bench/r/remeasure_gtex_axo8.py --cohorts ADPSBQ ARTTBL
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

COHORTS = [
    ("ADPSBQ", 13675, 648, 129, "adpsbq_q129"),
    ("ARTTBL", 12768, 653, 130, "arttbl_q130"),
    ("MSCLSK", 11831, 802, 160, "msclsk_q160"),
    ("SKINS", 13963, 695, 139, "skins_q139"),
]


def agg(values):
    a = np.asarray(values, dtype=float)
    return float(a.mean()), float(a.std(ddof=1)) if a.size > 1 else 0.0


def build_inputs(result_dir, prefix, npz_path, log):
    if os.path.isfile(npz_path):
        return
    paths = {
        "padj": os.path.join(result_dir, prefix + "_outrider_padj.tsv.gz"),
        "norm": os.path.join(result_dir, prefix + "_outrider_normcounts.tsv.gz"),
        "osp": os.path.join(result_dir, prefix + "_outsingle_p.tsv.gz"),
    }
    mats = {k: pd.read_csv(p, sep="\t", index_col=0) for k, p in paths.items()}
    ref = mats["padj"]
    for key in ("norm", "osp"):
        if list(mats[key].index) != list(ref.index) or \
                list(mats[key].columns) != list(ref.columns):
            raise ValueError("%s labels differ from padj" % key)
    np.savez(npz_path,
             padj=ref.to_numpy(dtype=np.float64),
             norm=mats["norm"].to_numpy(dtype=np.float64),
             osp=mats["osp"].to_numpy(dtype=np.float64))
    log.write("  built %s (%.0f MB)\n"
              % (npz_path, os.path.getsize(npz_path) / 1e6))


def run_one(child, npz, engine, block, log):
    cmd = [sys.executable, child, "--stage", "axo", "--inputs", npz,
           "--lof-block", str(block), "--lof-engine", engine]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError("child failed: %s\n%s\n%s"
                           % (" ".join(cmd), proc.stdout, proc.stderr))
    rec = json.loads(proc.stdout.strip().splitlines()[-1])
    log.write("    %-5s %8.2f s  %.3f GiB\n"
              % (engine, rec["seconds"], rec["peak_gib"]))
    log.flush()
    return rec


def main(argv=None):
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(
        here, "results", "2026-12-03_gtex_s600"))
    ap.add_argument("--stage-dir", default=None,
                    help="default: <root>/stage")
    ap.add_argument("--child", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "measure_stage_one.py"))
    ap.add_argument("--cohorts", nargs="+", default=None)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--lof-block", type=int, default=8)
    ap.add_argument("--engines", nargs="+", default=["brute", "tree"])
    ap.add_argument("--log", default=None)
    args = ap.parse_args(argv)

    root = os.path.abspath(args.root)
    stage = os.path.abspath(args.stage_dir or os.path.join(root, "stage"))
    inputs = os.path.join(stage, "inputs")
    os.makedirs(inputs, exist_ok=True)
    log_path = args.log or os.path.join(stage, "remeasure_axo8.log")
    log = open(log_path, "a", encoding="utf-8")
    log.write("\n=== remeasure AXO block=%d start %s ===\n"
              % (args.lof_block, time.strftime("%Y-%m-%d %H:%M:%S")))
    log.flush()

    wanted = set(args.cohorts) if args.cohorts else None
    for name, genes, samples, q, prefix in COHORTS:
        if wanted and name not in wanted:
            continue
        json_path = os.path.join(stage, "stage_s%d.json" % samples)
        data = json.load(open(json_path, encoding="utf-8"))
        log.write("[%s] S=%d G=%d\n" % (name, samples, genes))
        npz = os.path.join(inputs, prefix + ".npz")
        build_inputs(os.path.join(root, name), prefix, npz, log)
        for engine, key in (("brute", "axo"), ("tree", "axo_tree")):
            if engine not in args.engines:
                continue
            secs, peaks = [], []
            for _ in range(args.reps):
                rec = run_one(args.child, npz, engine, args.lof_block, log)
                secs.append(rec["seconds"])
                peaks.append(rec["peak_gib"])
            sm, ss = agg(secs)
            mm, ms = agg(peaks)
            data[key] = {
                "seconds": round(sm, 3), "sd_seconds": round(ss, 3),
                "peak_gib": round(mm, 3), "sd_peak": round(ms, 3),
                "reps": args.reps,
                "reps_s": [round(x, 3) for x in secs],
                "reps_gib": [round(x, 3) for x in peaks],
                "lof_engine": engine, "lof_block": args.lof_block,
            }
            log.write("  %-10s %.1f +/- %.1f s  %.2f +/- %.2f GiB\n"
                      % (key, sm, ss, mm, ms))
        data["axo_lof_block"] = args.lof_block
        with open(json_path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=1, ensure_ascii=False)
            fh.write("\n")
        os.remove(npz)
    log.write("=== done %s ===\n" % time.strftime("%Y-%m-%d %H:%M:%S"))
    log.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
