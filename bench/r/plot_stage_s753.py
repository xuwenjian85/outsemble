#!/usr/bin/env python3
"""plot_stage_s753.py -- one-stage-per-point scatter at S = 753.

x = stage runtime (s, log), y = peak RSS (GiB), circles:
filled = outsemble stage, open = original implementation stage.

Stages
------
OUTRIDER   R package (`r_reps5`)            vs outsemble `run_outrider`
OUTSINGLE  original python pipeline         vs outsemble OUTSINGLE stage
AXO        original `run_mymethod.py`       vs outsemble AXO stage (LOF tree)

The two outsemble stages that the pipeline runs in one process (OUTSINGLE,
AXO) are measured in fresh processes so that every point is a standalone
time / peak-RSS pair (`measure_stage_753.py`, 3 reps).

Usage
-----
    python plot_stage_s753.py \
        --summary outsemble_methods_summary.csv \
                  outsemble_methods_tree_summary.csv \
        --stage-json stage_s753.json \
        --out outsemble_stage_s753_time_memory.png
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re

import numpy as np
import matplotlib

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

NUM_RE = re.compile(r"([-+0-9.eE]+)\s*\+/-\s*([-+0-9.eE]+)")
S = 753

# point label offset in points, (dx, dy)
OFFSETS = {
    ("OUTRIDER", False): (0, 16),
    ("OUTRIDER", True): (0, -22),
    ("OUTSINGLE", False): (16, 10),
    ("OUTSINGLE", True): (14, -16),
    ("AXO", False): (16, -13),
    ("AXO", True): (-10, -22),
}
# speedup caption anchor in data coordinates
SPEED_XY = {"OUTRIDER": (215.0, 3.55),
            "OUTSINGLE": (6.8, 1.52),
            "AXO": (52.0, 2.24)}


def num(text):
    m = NUM_RE.search(text or "")
    return (float(m.group(1)), float(m.group(2))) if m else (np.nan, np.nan)


def rows_at(path, size=S):
    with open(path, encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            if int(float(r["S"])) == size:
                yield r


def pick(rows, method, block=None):
    cand = [r for r in rows if r["method"] == method]
    if block is not None:
        hit = [r for r in cand if int(float(r["lof_block"])) == block]
        if hit:
            return hit[0]
    if not cand:
        raise KeyError(method)
    return min(cand, key=lambda r: float(r["lof_block"]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", nargs="+",
                    default=["outsemble_methods_summary.csv",
                             "outsemble_methods_tree_summary.csv"])
    ap.add_argument("--stage-json", default="stage_s753.json")
    ap.add_argument("--out", default="outsemble_stage_s753_time_memory.png")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args(argv)

    rows = []
    for p in args.summary:
        rows.extend(rows_at(p))
    st = json.load(open(args.stage_json))

    # stage -> (original (t, sd_t, m, sd_m), outsemble (...), colour)
    stages = []
    r = pick(rows, "r_outrider")
    o = pick(rows, "outrider")
    stages.append(("OUTRIDER",
                   (*num(r["wall_s"]), *num(r["peak_GiB"])),
                   (num(o["outrider_s"])[0], num(o["outrider_s"])[1],
                    *num(o["peak_GiB"])),
                   "#1f5fa9"))
    r = pick(rows, "r_outsingle")
    stages.append(("OUTSINGLE",
                   (*num(r["wall_s"]), *num(r["peak_GiB"])),
                   (st["outsingle"]["seconds"], st["outsingle"]["sd_seconds"],
                    st["outsingle"]["peak_gib"], st["outsingle"]["sd_peak"]),
                   "#e08214"))
    r = pick(rows, "orig_axolotl")
    stages.append(("AXO",
                   (*num(r["axo_s"]), *num(r["peak_GiB"])),
                   (st["axo"]["seconds"], st["axo"]["sd_seconds"],
                    st["axo"]["peak_gib"], st["axo"]["sd_peak"]),
                   "#c0392b"))

    fig, (ax, axr) = plt.subplots(
        1, 2, figsize=(13.4, 5.9),
        gridspec_kw={"width_ratios": [1.65, 1.0]})
    for name, orig, ours, color in stages:
        (to, dto, mo, dmo), (tn, dtn, mn, dmn) = orig, ours

        # improvement arrow, original -> outsemble
        ax.annotate("", xy=(tn, mn), xytext=(to, mo),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.1,
                                    shrinkA=10, shrinkB=10, alpha=0.45))

        for (t, dt, m, dm), filled in ((orig, False), (ours, True)):
            ax.errorbar([t], [m], xerr=[dt], yerr=[dm], fmt="o", ms=8,
                        mfc=color if filled else "white", mec=color, mew=1.6,
                        ecolor=color, elinewidth=1.5, capsize=4,
                        capthick=1.3, zorder=5)
            dx, dy = OFFSETS[(name, filled)]
            ax.annotate("%s %s" % (name, "outsemble" if filled else "original"),
                        xy=(t, m), xytext=(dx, dy),
                        textcoords="offset points", fontsize=8.6,
                        color=color, zorder=6,
                        ha="center" if dx == 0 else ("left" if dx > 0 else "right"),
                        va="center")

        sx, sy = SPEED_XY[name]
        ax.annotate("%.1f$\\times$ faster\n%.1f$\\times$ less RAM"
                    % (to / tn, mo / mn),
                    xy=(sx, sy), fontsize=9.2, color=color, ha="center",
                    va="center", zorder=7,
                    bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))

    handles = [
        Line2D([], [], marker="o", ls="", ms=10, mfc="#555555",
               mec="#555555", label="outsemble (filled)"),
        Line2D([], [], marker="o", ls="", ms=10, mfc="white",
               mec="#555555", mew=1.8, label="original (open)"),
    ]
    ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=9,
              borderaxespad=0.8)

    ax.set_xscale("log")
    ax.set_xlim(1.2, 1200)
    ax.set_ylim(0, 6.0)
    ax.set_xticks([2, 5, 10, 20, 50, 100, 200, 500])
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: "%g" % v))
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("stage runtime (s, log scale)")
    ax.set_ylabel("stage peak RSS (GiB)")
    ax.set_title("GTEx Whole Blood, S = 753 (8,719 genes): per-stage runtime vs "
                 "peak memory", fontsize=11, loc="left")
    ax.grid(True, ls=":", alpha=0.45)
    ax.text(0.985, 0.02,
            "outsemble OUTSINGLE / AXO: fresh-process measurement\n"
            "full-pipeline shared peak = 1.39 GiB",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=7.2, color="#666666")
    # right panel: relative SD of every measured point (error bars in the
    # left panel are sub-pixel for the <1%-level memory SDs)
    pts = []
    for name, orig, ours, color in stages:
        to, dto, mo, dmo = orig
        tn, dtn, mn, dmn = ours
        pts.append((name, "orig", to, dto, mo, dmo, color))
        pts.append((name, "ours", tn, dtn, mn, dmn, color))
    ypos = np.arange(len(pts))[::-1]
    h = 0.36
    for y, (_name, _kind, t, dt, m, dm, color) in zip(ypos, pts):
        tv = 100.0 * dt / t if t else 0.0
        mv = 100.0 * dm / m if m else 0.0
        axr.barh(y + h / 2, tv, height=h, color=color,
                 edgecolor="white", lw=0.5)
        axr.barh(y - h / 2, mv, height=h, color=color, alpha=0.38,
                 edgecolor="white", lw=0.5)
        axr.text(tv + 0.18, y + h / 2, "%.1f" % tv, va="center",
                 fontsize=6.8, color="#333333")
        axr.text(mv + 0.18, y - h / 2, "%.1f" % mv, va="center",
                 fontsize=6.8, color="#666666")
    axr.set_yticks(ypos)
    axr.set_yticklabels(
        ["%s %s" % (p[0], "original" if p[1] == "orig" else "outsemble")
         for p in pts], fontsize=7.2)
    axr.set_xlim(0, 12)
    axr.set_ylim(-0.7, len(pts) - 0.3)
    axr.set_xlabel("relative SD (% of mean)", fontsize=9)
    axr.set_title("Measurement uncertainty", fontsize=11, loc="left")
    axr.grid(True, axis="x", ls=":", alpha=0.45)
    axr.set_axisbelow(True)
    axr.legend(handles=[Patch(color="#555555", label="runtime"),
                        Patch(color="#555555", alpha=0.38, label="peak RSS")],
               loc="lower right", fontsize=7.5, frameon=False)

    fig.tight_layout()
    fig.savefig(args.out, dpi=args.dpi)
    pdf = os.path.splitext(args.out)[0] + ".pdf"
    fig.savefig(pdf)
    print("[out] %s" % args.out)
    print("[out] %s" % pdf)

    print("| stage | original t / mem | outsemble t / mem | speedup | mem |")
    print("| :--- | ---: | ---: | ---: | ---: |")
    for name, (to, _, mo, _), (tn, _, mn, _), _c in stages:
        print("| %s | %.1f s / %.2f GiB | %.1f s / %.2f GiB | %.1fx | %.1fx |"
              % (name, to, mo, tn, mn, to / tn, mo / mn))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
