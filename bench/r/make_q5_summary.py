#!/usr/bin/env python3
"""make_q5_summary.py -- aggregate the q = S//5 tree-LOF grid
(``results/2026-12-01_scale_bench``) into summary/detail CSVs.

  python make_q5_summary.py results/2026-12-01_scale_bench \
      --prefix results/2026-12-01_scale_bench/outsemble_q5

Unlike ``make_tree_summary.py`` the directory name carries the q used, so the
run table has one row per (S, q, lof_block).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import statistics as st

SUMMARY_COLS = ["S", "q", "method", "lof_block", "n_reps", "iters",
                "wall_s", "outrider_s", "outsingle_s", "axo_s", "peak_GiB",
                "B_per_cell", "CV_percent_max"]
DETAIL_COLS = ["S", "q", "method", "lof_block", "rep", "cells", "wall_s",
               "outrider_s", "outsingle_s", "axo_s", "peak_GiB", "B_per_cell",
               "iters", "host", "outsemble_version", "python", "threads",
               "started", "counts_md5", "source_path"]

PAT = re.compile(r"S(?P<S>\d+)_axo_q(?P<q>\d+)_b(?P<b>\d+)_tree")


def pm(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return ""
    m = st.fmean(vals)
    sd = st.stdev(vals) if len(vals) > 1 else 0.0
    return "%.6g +/- %.6g" % (m, sd)


def cv(vals):
    vals = [v for v in vals if v is not None]
    if len(vals) < 2:
        return 0.0
    m = st.fmean(vals)
    return 100.0 * st.stdev(vals) / m if m else 0.0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--prefix", default=None)
    args = ap.parse_args(argv)
    prefix = args.prefix or os.path.join(args.root, "outsemble_q5")

    runs = []
    for path in sorted(glob.glob(os.path.join(
            args.root, "S*_axo_q*_b*_tree", "rep*", "bench_scale.json"))):
        m = PAT.search(os.path.dirname(os.path.dirname(path)))
        if not m:
            continue
        doc = json.load(open(path))
        man = doc.get("manifest", {})
        for r in doc["results"]:
            t = r["timings_s"]
            runs.append({
                "S": int(m.group("S")), "q": int(m.group("q")),
                "lof_block": int(m.group("b")),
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
        groups.setdefault((r["S"], r["q"], r["lof_block"]), []).append(r)

    with open(prefix + "_summary.csv", "w", newline="",
              encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, SUMMARY_COLS)
        w.writeheader()
        for key in sorted(groups):
            S, q, B = key
            rs = groups[key]
            w.writerow({
                "S": S, "q": q, "method": "axo_tree", "lof_block": B,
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

    with open(prefix + "_detail.csv", "w", newline="",
              encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, DETAIL_COLS)
        w.writeheader()
        for r in sorted(runs, key=lambda r: (r["S"], r["q"], r["lof_block"],
                                             int(r["rep"]))):
            w.writerow({
                "S": r["S"], "q": r["q"], "method": "axo_tree",
                "lof_block": r["lof_block"], "rep": r["rep"],
                "cells": r["cells"], "wall_s": round(r["wall"], 1),
                "outrider_s": round(r["outrider"], 1),
                "outsingle_s": round(r["outsingle"], 1),
                "axo_s": round(r["axo"], 1), "peak_GiB": round(r["peak"], 3),
                "B_per_cell": round(r["bpc"], 1), "iters": r["iters"],
                "host": r["host"], "outsemble_version": r["ver"],
                "python": r["py"], "threads": r["threads"],
                "started": r["started"], "counts_md5": r["md5"],
                "source_path": r["src"],
            })

    print("wrote %s_{summary,detail}.csv  (%d runs, %d groups)"
          % (prefix, len(runs), len(groups)))
    for key in sorted(groups):
        S, q, B = key
        rs = groups[key]
        print("  S=%-5d q=%-4d B=%-3d n=%d  wall=%s  peak=%s"
              % (S, q, B, len(rs), pm([r["wall"] for r in rs]),
                 pm([r["peak"] for r in rs])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
