#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""plot_q5_scaling.py -- q=S//5 serial scaling, several GTEx tissues.

Each dataset (ADPSBQ, ARTTBL, MSCLSK, SKINS, WHLBLD, ...) gets one colour and
one marker.  Panels A/B show mean +/- sample SD over the 5 strictly serial
repeats; panel C shows the stage shares at the largest measured S.

  python bench/r/plot_q5_scaling.py \
      --serial 'results/2026-12-03_scale_bench_*/serial_S*_b*_tree/rep*/bench_scale.json' \
      --out results/2026-12-03_scale_bench_driver/q5_scaling_multi.png

The dataset name is read from the manifest counts file (``cts_<NAME>_s...``);
the containing results directory is used as a fallback.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import statistics as st

import matplotlib

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator

STAGE_COLORS = {"OUTRIDER": "#1f5fa9", "OUTSINGLE": "#e08214", "AXO": "#e7298a"}
PALETTE = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#1f78b4",
           "#66a61e", "#e6ab02", "#a6761d"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
KEYS = ("wall", "outrider", "outsingle", "axo", "peak")


def load_run_json(path):
    doc = json.load(open(path))
    r = doc["results"][0]
    t = r["timings_s"]
    return {"S": int(r["samples"]), "wall": float(t["total"]),
            "outrider": float(t["outrider"]),
            "outsingle": float(t["outsingle"]),
            "axo": float(t["axo"]), "peak": float(r["peak_rss_gib"]),
            "dataset": dataset_name(doc, path)}


def dataset_name(doc, path):
    counts = (doc.get("manifest") or {}).get("counts", "")
    m = re.search(r"cts_([A-Za-z0-9]+)_s\d+", os.path.basename(counts))
    if m:
        return m.group(1)
    parts = os.path.abspath(path).split(os.sep)
    for part in reversed(parts):
        if part.startswith("2026-") and "_scale_bench_" in part:
            return part.split("_scale_bench_", 1)[1]
    if len(parts) >= 4:
        return parts[-4]
    return "dataset"


def expand(paths):
    out = []
    for p in paths:
        hits = sorted(glob.glob(p))
        out.extend(hits or [p])
    return out


def summarise(paths):
    """Group runs by (dataset, S) -> mean and sample SD for every key."""
    by_group = {}
    for path in expand(paths):
        if not os.path.exists(path):
            raise SystemExit("missing: %s" % path)
        r = load_run_json(path)
        by_group.setdefault((r["dataset"], r["S"]), []).append(r)
    rows = []
    for (name, S) in sorted(by_group):
        rs = by_group[(name, S)]
        row = {"dataset": name, "S": S, "n": len(rs)}
        for k in KEYS:
            vals = [r[k] for r in rs]
            row[k] = st.fmean(vals)
            row[k + "_sd"] = st.stdev(vals) if len(vals) > 1 else 0.0
        rows.append(row)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--serial", nargs="+", required=True,
                    help="serial bench_scale.json (globs allowed)")
    ap.add_argument("--out", default="q5_scaling_multi.png")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args(argv)

    rows = summarise(args.serial)
    if not rows:
        raise SystemExit("no serial runs found")

    names = sorted({r["dataset"] for r in rows})
    style = {name: (PALETTE[i % len(PALETTE)], MARKERS[i % len(MARKERS)])
             for i, name in enumerate(names)}
    ns = sorted({r["n"] for r in rows})

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 6.2))
    axA, axB, axC = axes
    for ax in axes:
        ax.set_box_aspect(1)

    def panel(ax, key, ylabel, title):
        for name in names:
            rs = [r for r in rows if r["dataset"] == name]
            S = [r["S"] for r in rs]
            m = [r[key] for r in rs]
            e = [r[key + "_sd"] for r in rs]
            color, marker = style[name]
            ax.errorbar(S, m, yerr=e, fmt=marker + "-", color=color,
                        ms=6.5, lw=1.6, capsize=3.5, capthick=1.2,
                        elinewidth=1.2, label=name, zorder=4)
        ax.set_xscale("log")
        ax.set_yscale("log")
        allS = sorted({r["S"] for r in rows})
        ax.set_xlim(allS[0] * 0.85, allS[-1] * 1.25)
        xticks = list(range(int(allS[0]), int(allS[-1]) + 1, 1000))
        ax.set_xticks(xticks)
        ax.set_xticklabels(["%.0fk" % (s / 1000.0) for s in xticks])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_locator(LogLocator(base=10))
        ax.yaxis.set_minor_locator(
            LogLocator(base=10, subs=[2, 3, 4, 5, 6, 7, 8, 9]))
        plain = FuncFormatter(lambda v, pos: "%g" % v)
        ax.yaxis.set_major_formatter(plain)
        ax.yaxis.set_minor_formatter(plain)
        ax.tick_params(axis="y", which="minor", labelsize=7.5)
        ax.set_xlabel("samples (S)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontweight="bold")

    panel(axA, "wall", "runtime (s)", "Runtime")
    panel(axB, "peak", "peak RSS (GiB)", "Peak memory")
    axA.legend(loc="upper left", fontsize=8, frameon=False, title="tissue")
    note = ("markers = mean, bars = SD; n = %s serial reps"
            % "/".join(str(n) for n in ns))
    axA.text(0.02, 0.02, note, transform=axA.transAxes, fontsize=7.5,
             color="#555555", va="bottom")

    # C: stage shares at the largest measured S, one stacked bar per dataset.
    smax = max(r["S"] for r in rows)
    rows_max = [r for r in rows if r["S"] == smax]
    rows_max.sort(key=lambda r: r["dataset"])
    x = list(range(len(rows_max)))
    bottoms = [0.0] * len(rows_max)
    for key, label in (("OUTRIDER", "OUTRIDER"), ("OUTSINGLE", "OUTSINGLE"),
                       ("AXO", "AXO")):
        vals = [100.0 * r[key.lower()] /
                (r["outrider"] + r["outsingle"] + r["axo"]) for r in rows_max]
        axC.bar(x, vals, bottom=bottoms, color=STAGE_COLORS[label],
                width=0.66, label=label, edgecolor="white", lw=0.6)
        for xi, v, b in zip(x, vals, bottoms):
            if v > 2.5:
                axC.text(xi, b + v / 2, "%.0f%%" % v, ha="center",
                         va="center", fontsize=7.5, color="white",
                         fontweight="bold")
        bottoms = [b + v for b, v in zip(bottoms, vals)]
    axC.set_xticks(x)
    axC.set_xticklabels([r["dataset"] for r in rows_max], rotation=25,
                        ha="right")
    axC.set_ylim(0, 100)
    axC.set_yticks(range(0, 101, 10))
    axC.set_xlabel("tissue (S = %d)" % smax)
    axC.set_ylabel("share of runtime (%)")
    axC.set_title("Stage share", loc="left", fontweight="bold")
    handles, labels = axC.get_legend_handles_labels()

    for ax in axes:
        ax.grid(True, ls=":", alpha=0.45)
        ax.set_axisbelow(True)

    fig.suptitle("q = S//5 · tree LOF (b=8) · strictly serial runs",
                 fontsize=12)
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.0), fontsize=9)
    fig.tight_layout(rect=(0.0, 0.045, 1.0, 0.96))
    fig.savefig(args.out, dpi=args.dpi)
    pdf = os.path.splitext(args.out)[0] + ".pdf"
    fig.savefig(pdf)
    print("[out] %s" % args.out)
    print("[out] %s" % pdf)
    for r in rows:
        print("%-8s S=%-5d n=%d wall=%.1f±%.1f peak=%.3f±%.3f"
              % (r["dataset"], r["S"], r["n"], r["wall"], r["wall_sd"],
                 r["peak"], r["peak_sd"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
