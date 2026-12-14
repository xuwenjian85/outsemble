#!/usr/bin/env python3
"""Aggregate the reps5 tree into medians / ranges for the paper table.

Usage:
    python aggregate_reps5.py /path/to/reps5 [--json out.json]

Reads ``reps5/<combo>/rep<N>/bench_scale.json`` and prints one Markdown table
row per (S, method, lof_block) with n, median wall/AXO time, min-max, max peak
RSS and the forced iteration count.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics as st


def load(root):
    combos = {}
    pattern = os.path.join(root, "S*_*_b*", "rep*", "bench_scale.json")
    for path in sorted(glob.glob(pattern)):
        with open(path) as fh:
            doc = json.load(fh)
        for r in doc["results"]:
            t = r["timings_s"]
            key = (r["size"], r["method"], r["lof_block"])
            row = {
                "wall": t["total"],
                "outrider": t.get("outrider"),
                "outsingle": t.get("outsingle"),
                "axo": t.get("axo"),
                "peak": r["peak_rss_gib"],
                "iters": r.get("iterations"),
                "forced": r.get("iterations_forced"),
                "cells": r["cells"],
                "rep": path,
            }
            combos.setdefault(key, []).append(row)
    return combos


def fmt(vals, nd=1):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "-"
    if len(vals) == 1:
        return "%.*f" % (nd, vals[0])
    med = st.median(vals)
    sd = st.stdev(vals) if len(vals) > 1 else 0.0
    rel = 100.0 * sd / med if med else 0.0
    return "%.*f ± %.*f (%.1f%%)" % (nd, med, nd, sd, rel)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root")
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)

    combos = load(args.root)
    rows = []
    print("| S | method | B | n | wall s (median ± sd) | range | "
          "OUTRIDER med | AXO med | peak GiB max | iters |")
    print("| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for (size, method, block), rs in sorted(combos.items()):
        walls = [r["wall"] for r in rs]
        if len(walls) > 1:
            rng = "%.0f–%.0f" % (min(walls), max(walls))
        else:
            rng = "%.0f" % walls[0]
        iters = sorted({r["iters"] for r in rs})
        print("| %d | %s | %d | %d | %s | %s | %s | %s | %.2f | %s |"
              % (size, method, block, len(rs), fmt(walls), rng,
                 fmt([r["outrider"] for r in rs]), fmt([r["axo"] for r in rs]),
                 max(r["peak"] for r in rs),
                 ",".join(str(i) for i in iters)))
        rows.append({
            "size": size, "method": method, "lof_block": block, "n": len(rs),
            "wall_median": st.median(walls),
            "wall_min": min(walls), "wall_max": max(walls),
            "outrider_median": st.median([r["outrider"] for r in rs
                                         if r["outrider"]] or [0]),
            "axo_median": st.median([r["axo"] for r in rs if r["axo"]] or [0]),
            "peak_max": max(r["peak"] for r in rs),
            "iters": iters,
            "cells": rs[0]["cells"],
        })

    if args.json:
        with open(args.json, "w") as fh:
            json.dump(rows, fh, indent=2)
        print("\nwrote %s" % args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
