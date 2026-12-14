#!/usr/bin/env python3
"""make_tree_summary.py -- aggregate the LOF-tree ``tree5`` runs into the same
CSV schema as ``outsemble_methods_summary.csv`` / ``_detail.csv``.

  python make_tree_summary.py \
      results/2026-11-24_scale_bench/tree5 \
      --prefix results/outsemble_methods_tree

Rows carry ``method=axo_tree`` so they can be concatenated with the
brute-force ``axo`` rows without a key clash.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import statistics as st

SUMMARY_COLS = ["S", "method", "lof_block", "n_reps", "iters", "wall_s",
                "outrider_s", "outsingle_s", "axo_s", "peak_GiB",
                "B_per_cell", "CV_percent_max"]
DETAIL_COLS = ["S", "method", "lof_block", "rep", "cells", "wall_s",
               "outrider_s", "outsingle_s", "axo_s", "peak_GiB",
               "B_per_cell", "iters", "host", "outsemble_version", "python",
               "threads", "started", "counts_md5", "source_path"]


def pm(vals):
    """mean +/- sd with 6 significant digits, matching extract_reps5_table."""
    vals = [v for v in vals if v is not None]
    if not vals:
        return ""
    med = st.fmean(vals)
    sd = st.stdev(vals) if len(vals) > 1 else 0.0
    return "%.6g +/- %.6g" % (med, sd)


def cv(vals):
    vals = [v for v in vals if v is not None]
    if len(vals) < 2:
        return 0.0
    m = st.fmean(vals)
    return 100.0 * st.stdev(vals) / m if m else 0.0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--prefix", default="outsemble_methods_tree")
    args = ap.parse_args(argv)

    runs = []
    for path in sorted(glob.glob(os.path.join(
            args.root, "S*_axo_b*_tree", "rep*", "bench_scale.json"))):
        doc = json.load(open(path))
        man = doc.get("manifest", {})
        for r in doc["results"]:
            t = r["timings_s"]
            runs.append({
                "S": r["size"],
                "lof_block": r["lof_block"],
                "rep": os.path.basename(os.path.dirname(path)).replace("rep", ""),
                "cells": r["cells"],
                "wall": t["total"],
                "outrider": t.get("outrider"),
                "outsingle": t.get("outsingle"),
                "axo": t.get("axo"),
                "peak": r["peak_rss_gib"],
                "bpc": r["peak_rss_gib"] * 1024.0 ** 3 / r["cells"],
                "iters": r.get("iterations"),
                "host": man.get("host", ""),
                "ver": man.get("outsemble", ""),
                "py": man.get("python", ""),
                "threads": man.get("threads", ""),
                "started": man.get("started", ""),
                "md5": man.get("counts_md5", ""),
                "src": os.path.relpath(path, os.path.dirname(args.root)),
            })

    groups = {}
    for r in runs:
        groups.setdefault((r["S"], r["lof_block"]), []).append(r)

    with open(args.prefix + "_summary.csv", "w", newline="",
              encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, SUMMARY_COLS)
        w.writeheader()
        for (S, B), rs in sorted(groups.items()):
            w.writerow({
                "S": S, "method": "axo_tree", "lof_block": B,
                "n_reps": len(rs),
                "iters": ",".join(str(i) for i in
                                  sorted({r["iters"] for r in rs})),
                "wall_s": pm([r["wall"] for r in rs]),
                "outrider_s": pm([r["outrider"] for r in rs]),
                "outsingle_s": pm([r["outsingle"] for r in rs]),
                "axo_s": pm([r["axo"] for r in rs]),
                "peak_GiB": pm([r["peak"] for r in rs]),
                "B_per_cell": pm([r["bpc"] for r in rs]),
                "CV_percent_max": "%.3g" % max(
                    cv([r[k] for r in rs])
                    for k in ("wall", "outrider", "outsingle", "axo", "peak")),
            })

    with open(args.prefix + "_detail.csv", "w", newline="",
              encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, DETAIL_COLS)
        w.writeheader()
        for r in sorted(runs, key=lambda r: (r["S"], r["lof_block"],
                                             int(r["rep"]))):
            w.writerow({
                "S": r["S"], "method": "axo_tree",
                "lof_block": r["lof_block"], "rep": r["rep"],
                "cells": r["cells"], "wall_s": round(r["wall"], 1),
                "outrider_s": round(r["outrider"], 1),
                "outsingle_s": round(r["outsingle"], 1),
                "axo_s": round(r["axo"], 1), "peak_GiB": round(r["peak"], 3),
                "B_per_cell": round(r["bpc"], 1),
                "iters": r["iters"], "host": r["host"], "outsemble_version":
                r["ver"], "python": r["py"], "threads": r["threads"],
                "started": r["started"], "counts_md5": r["md5"],
                "source_path": r["src"],
            })

    print("| S | B | n | wall s | OUTRIDER | AXO | peak GiB |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for (S, B), rs in sorted(groups.items()):
        print("| %d | %d | %d | %s | %s | %s | %.2f |"
              % (S, B, len(rs), pm([r["wall"] for r in rs]),
                 pm([r["outrider"] for r in rs]),
                 pm([r["axo"] for r in rs]),
                 max(r["peak"] for r in rs)))
    print("\nwrote %s_summary.csv / %s_detail.csv" % (args.prefix, args.prefix))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
