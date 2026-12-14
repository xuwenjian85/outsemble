#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""make_q5_formal_summary.py -- aggregate the formal q=S//5 benchmark.

Sources
-------
outsemble   results/2026-12-09_scale_bench_q5_formal/outsemble/S753_axo_q150_b8_tree/rep*/bench_scale.json
            results/2026-12-03_scale_bench_WHLBLD/serial_S*_q*_b8_tree/rep*/bench_scale.json
R           results/.../r/S*_r_outrider_q*/rep*/bench_r.json
OutSingle   results/.../orig/outsingle/S*/rep*/stage.json
AXOLOTL     results/.../orig/axolotl/S*/rep*/run.log

The output CSV keeps the schema of ``outsemble_methods_summary.csv`` and adds
a ``q`` column, so ``plot_method_curves.py`` can draw the formal q=S//5 figure
without mixing q=42 and q=S//5 rows.

    python bench/r/make_q5_formal_summary.py \
        --root results/2026-12-09_scale_bench_q5_formal \
        --out-prefix results/2026-12-09_scale_bench_q5_formal/outsemble_methods_q5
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
               "iters", "host", "source_path"]

REP_RE = re.compile(r"/rep(\d+)/")
SIZE_RE = re.compile(r"/S(\d+)/")
HMS_RE = re.compile(r"(\d+):(\d{2}):(\d+(?:\.\d+)?)\s*$")
MS_RE = re.compile(r"(\d+):(\d+(?:\.\d+)?)\s*$")
RSS_RE = re.compile(r"Maximum resident set size \(kbytes\):\s*(\d+)")


def pm(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return ""
    mean = st.fmean(vals)
    sd = st.stdev(vals) if len(vals) > 1 else 0.0
    return "%.6g +/- %.6g" % (mean, sd)


def cv(vals):
    vals = [v for v in vals if v is not None]
    if len(vals) < 2:
        return 0.0
    mean = st.fmean(vals)
    return 100.0 * st.stdev(vals) / mean if mean else 0.0


def rep_from_path(path):
    m = REP_RE.search(path.replace(os.sep, "/"))
    return int(m.group(1)) if m else 1


def size_from_path(path):
    m = SIZE_RE.search(path.replace(os.sep, "/"))
    return int(m.group(1)) if m else None


def parse_time_v(text):
    wall = None
    for line in text.splitlines():
        if "Elapsed (wall clock)" in line:
            m = HMS_RE.search(line)
            if m:
                wall = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
            else:
                m = MS_RE.search(line)
                if m:
                    wall = int(m.group(1)) * 60 + float(m.group(2))
            break
    peak = None
    m = RSS_RE.search(text)
    if m:
        peak = int(m.group(1)) / 1024.0 / 1024.0
    return wall, peak


def add_outsemble(runs, path):
    doc = json.load(open(path))
    man = doc.get("manifest", {})
    for r in doc["results"]:
        t = r.get("timings_s", {})
        runs.append({
            "S": int(r["samples"]), "q": int(r.get("q") or 0),
            "method": "axo_tree", "lof_block": int(r.get("lof_block") or 0),
            "rep": rep_from_path(path), "cells": int(r["cells"]),
            "wall": t.get("total"), "outrider": t.get("outrider"),
            "outsingle": t.get("outsingle"), "axo": t.get("axo"),
            "peak": r.get("peak_rss_gib"), "iters": r.get("iterations"),
            "host": man.get("host", ""), "source": path,
        })


def add_r(runs, path):
    d = json.load(open(path))
    t = d.get("timings_s", {})
    runs.append({
        "S": int(d["size"]), "q": int(d.get("q") or 0),
        "method": "r_outrider", "lof_block": 0,
        "rep": rep_from_path(path), "cells": int(d.get("cells") or 0),
        "wall": t.get("total"), "outrider": t.get("outrider"),
        "outsingle": None, "axo": None,
        "peak": d.get("peak_rss_gib"), "iters": d.get("iterations"),
        "host": d.get("host", ""), "source": path,
    })


def add_outsingle(runs, path):
    d = json.load(open(path))
    S = size_from_path(path)
    runs.append({
        "S": S, "q": (S // 5) if S else 0,
        "method": "r_outsingle", "lof_block": 0,
        "rep": rep_from_path(path), "cells": 8719 * S if S else 0,
        "wall": d.get("total_s"), "outrider": None,
        "outsingle": d.get("total_s"), "axo": None,
        "peak": d.get("peak_gib"), "iters": None,
        "host": "", "source": path,
    })


def add_axolotl(runs, path):
    text = open(path, errors="replace").read()
    wall, peak = parse_time_v(text)
    if wall is None or peak is None:
        return
    S = size_from_path(path)
    runs.append({
        "S": S, "q": (S // 5) if S else 0,
        "method": "orig_axolotl", "lof_block": 0,
        "rep": rep_from_path(path), "cells": 8719 * S if S else 0,
        "wall": wall, "outrider": None, "outsingle": None,
        "axo": wall, "peak": peak, "iters": None,
        "host": "", "source": path,
    })


def aggregate(runs):
    groups = {}
    for r in runs:
        groups.setdefault((r["S"], r["q"], r["method"], r["lof_block"]),
                          []).append(r)
    detail, summary = [], []
    for key in sorted(groups):
        S, q, method, B = key
        rs = groups[key]
        cells = next((r["cells"] for r in rs if r["cells"]), 0)
        wall = [r["wall"] for r in rs]
        outrider = [r["outrider"] for r in rs]
        outsingle = [r["outsingle"] for r in rs]
        axo = [r["axo"] for r in rs]
        peak = [r["peak"] for r in rs]
        iters = sorted({r["iters"] for r in rs if r["iters"] is not None})
        for r in rs:
            detail.append({
                "S": S, "q": q, "method": method, "lof_block": B,
                "rep": r["rep"], "cells": r["cells"],
                "wall_s": "" if r["wall"] is None else r["wall"],
                "outrider_s": "" if r["outrider"] is None else r["outrider"],
                "outsingle_s": "" if r["outsingle"] is None else r["outsingle"],
                "axo_s": "" if r["axo"] is None else r["axo"],
                "peak_GiB": "" if r["peak"] is None else r["peak"],
                "B_per_cell": ("%.4g" % (r["peak"] * 1024 ** 3 / r["cells"])
                               if r["peak"] and r["cells"] else ""),
                "iters": "" if r["iters"] is None else r["iters"],
                "host": r["host"], "source_path": r["source"],
            })
        mean_peak = (st.fmean([p for p in peak if p is not None])
                     if any(p is not None for p in peak) else None)
        summary.append({
            "S": S, "q": q, "method": method, "lof_block": B,
            "n_reps": len(rs), "iters": iters[0] if len(iters) == 1 else "",
            "wall_s": pm(wall), "outrider_s": pm(outrider),
            "outsingle_s": pm(outsingle), "axo_s": pm(axo),
            "peak_GiB": pm(peak),
            "B_per_cell": ("%.6g" % (mean_peak * 1024 ** 3 / cells)
                           if mean_peak and cells else ""),
            "CV_percent_max": "%.2f" % max(
                cv(wall), cv(outrider), cv(outsingle), cv(axo), cv(peak)),
        })
    return summary, detail


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",
                    default="/home/xwj/data/work/outsemble/results/"
                            "2026-12-09_scale_bench_q5_formal")
    ap.add_argument("--outsemble-root", default=None,
                    help="new S=753 outsemble tree runs (default: <root>/outsemble)")
    ap.add_argument("--reuse-root", default=None,
                    help="uncontended q=S//5 outsemble batch for S>=1000 "
                         "(default: results/2026-12-03_scale_bench_WHLBLD)")
    ap.add_argument("--r-root", default=None, help="default: <root>/r")
    ap.add_argument("--orig-root", default=None, help="default: <root>/orig")
    ap.add_argument("--out-prefix", default=None,
                    help="default: <root>/outsemble_methods_q5")
    ap.add_argument("--strict", action="store_true",
                    help="exit 1 unless every method has all four sizes")
    args = ap.parse_args(argv)

    base = "/home/xwj/data/work/outsemble/results"
    outsemble_root = args.outsemble_root or os.path.join(args.root, "outsemble")
    reuse_root = args.reuse_root or os.path.join(
        base, "2026-12-03_scale_bench_WHLBLD")
    r_root = args.r_root or os.path.join(args.root, "r")
    orig_root = args.orig_root or os.path.join(args.root, "orig")
    prefix = args.out_prefix or os.path.join(args.root, "outsemble_methods_q5")

    runs = []
    seen = set()

    def add_outsemble_tree(path):
        doc = json.load(open(path))
        r = doc["results"][0]
        key = (int(r["samples"]), int(r.get("q") or 0), "axo_tree",
               rep_from_path(path))
        if key in seen:
            return
        seen.add(key)
        add_outsemble(runs, path)

    for path in sorted(glob.glob(os.path.join(
            outsemble_root, "S*_axo_q*_b*_tree", "rep*", "bench_scale.json"))):
        add_outsemble_tree(path)
    for path in sorted(glob.glob(os.path.join(
            reuse_root, "serial_S*_q*_b*_tree", "rep*", "bench_scale.json"))):
        add_outsemble_tree(path)

    for path in sorted(glob.glob(os.path.join(
            r_root, "S*_r_outrider_q*", "rep*", "bench_r.json"))):
        add_r(runs, path)
    for path in sorted(glob.glob(os.path.join(
            orig_root, "outsingle", "S*", "rep*", "stage.json"))):
        add_outsingle(runs, path)
    for path in sorted(glob.glob(os.path.join(
            orig_root, "axolotl", "S*", "rep*", "run.log"))):
        add_axolotl(runs, path)

    if not runs:
        raise SystemExit("no complete runs found under %s" % args.root)

    summary, detail = aggregate(runs)
    os.makedirs(os.path.dirname(prefix) or ".", exist_ok=True)
    with open(prefix + "_summary.csv", "w", newline="",
              encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, SUMMARY_COLS)
        w.writeheader()
        w.writerows(summary)
    with open(prefix + "_detail.csv", "w", newline="",
              encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, DETAIL_COLS)
        w.writeheader()
        w.writerows(detail)

    print("[summary] %d runs -> %d groups" % (len(runs), len(summary)))
    for row in summary:
        print("  S=%(S)-4s q=%(q)-5s %(method)-12s B=%(lof_block)-2s "
              "n=%(n_reps)-2s wall=%(wall_s)s" % row)
    for method in ("axo_tree", "r_outrider", "r_outsingle", "orig_axolotl"):
        sizes = sorted({r["S"] for r in summary if r["method"] == method})
        print("[check] %-12s sizes=%s" % (method, sizes))
        if args.strict and len(sizes) != 4:
            raise SystemExit("strict: %s has %d/4 sizes" % (method, len(sizes)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
