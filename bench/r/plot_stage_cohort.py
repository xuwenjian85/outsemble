#!/usr/bin/env python3
"""plot_stage_cohort.py -- per-cohort stage runtime vs peak memory.

Same visual mode as ``plot_stage_s753.py``: left panel is one point per stage
(runtime on a log x-axis, peak RSS on y), right panel is the relative SD of
every measured point.  Here the points are the three outsemble stages; for AXO
the production brute-force engine and the exact k-d tree engine can be shown
side by side.

  python plot_stage_cohort.py --stage-json stage_s648.json \
      --out stage_s648_time_memory.png
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import matplotlib

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

COLORS = {
    "outrider": "#1f5fa9",
    "outsingle": "#e08214",
    "axo": "#c0392b",
    "axo_tree": "#c0392b",
}
LABELS = {
    "outrider": "OUTRIDER",
    "outsingle": "OUTSINGLE",
    "axo": "AXO (brute)",
    "axo_tree": "AXO (tree)",
}
OFFSETS = {
    "outrider": (0, 15),
    "outsingle": (14, -12),
    "axo": (0, -24),
    "axo_tree": (16, 9),
}
ORDER = ["outrider", "outsingle", "axo", "axo_tree"]


def stages_from_json(data):
    out = []
    for key in ORDER:
        if key not in data:
            continue
        s = data[key]
        out.append({
            "key": key,
            "label": LABELS[key],
            "seconds": float(s["seconds"]),
            "sd_seconds": float(s.get("sd_seconds") or 0.0),
            "peak_gib": float(s["peak_gib"]),
            "sd_peak": float(s.get("sd_peak") or 0.0),
            "reps": int(s.get("reps") or 0),
            "color": COLORS[key],
            "filled": key != "axo_tree",
        })
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-json", required=True)
    ap.add_argument("--out", default=None,
                    help="PNG path; the PDF is written next to it")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--title", default=None)
    args = ap.parse_args(argv)

    data = json.load(open(args.stage_json, encoding="utf-8"))
    stages = stages_from_json(data)
    if not stages:
        raise ValueError("no stages in %s" % args.stage_json)
    out = args.out or ("stage_s%d_time_memory.png" % int(data["samples"]))
    cohort = data.get("cohort", "GTEx")
    samples = int(data["samples"])
    genes = int(data.get("genes") or 0)
    title = args.title or (
        "GTEx %s, S = %d (%s genes): outsemble per-stage runtime vs peak memory"
        % (cohort, samples, format(genes, ",")))

    fig, (ax, axr) = plt.subplots(
        1, 2, figsize=(13.0, 5.6),
        gridspec_kw={"width_ratios": [1.7, 1.0]})

    for st in stages:
        ax.errorbar([st["seconds"]], [st["peak_gib"]],
                    xerr=[st["sd_seconds"]], yerr=[st["sd_peak"]],
                    fmt="o" if st["filled"] else "D",
                    ms=9 if st["filled"] else 8,
                    mfc=st["color"] if st["filled"] else "white",
                    mec=st["color"], mew=1.7,
                    ecolor=st["color"], elinewidth=1.5, capsize=4,
                    capthick=1.3, zorder=5)
        dx, dy = OFFSETS[st["key"]]
        ax.annotate("%s\n%.1f s · %.2f GiB"
                    % (st["label"], st["seconds"], st["peak_gib"]),
                    xy=(st["seconds"], st["peak_gib"]),
                    xytext=(dx, dy), textcoords="offset points",
                    fontsize=8.3, color=st["color"], zorder=6,
                    ha="center" if dx == 0 else ("left" if dx > 0 else "right"),
                    va="center",
                    bbox=dict(fc="white", ec="none", alpha=0.72, pad=1.0))

    times = [s["seconds"] for s in stages]
    mems = [s["peak_gib"] for s in stages]
    lo = max(0.5, min(times) / 3.0)
    hi = max(times) * 2.2
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(0, max(mems) * 1.30)
    ticks = [t for t in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000)
             if lo <= t <= hi]
    if len(ticks) >= 2:
        ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: "%g" % v))
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("stage runtime (s, log scale)")
    ax.set_ylabel("stage peak RSS (GiB)")
    ax.set_title(title, fontsize=11, loc="left")
    ax.grid(True, ls=":", alpha=0.45)

    handles = [
        Line2D([], [], marker="o", ls="", ms=9, mfc="#555555",
               mec="#555555", label="production stage"),
        Line2D([], [], marker="D", ls="", ms=8, mfc="white", mec="#555555",
               mew=1.7, label="exact tree AXO (optional)"),
    ]
    ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=8.5,
              borderaxespad=0.8)
    reps = sorted({s["reps"] for s in stages})
    note = ("fresh process per repetition; n = %s\n"
            "times exclude input I/O; peak RSS includes inputs"
            % "/".join(str(r) for r in reps))
    if data.get("axo_lof_block"):
        note += "\nAXO lof_block = %d" % int(data["axo_lof_block"])
    ax.text(0.985, 0.02, note,
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=7.2, color="#666666")

    ypos = np.arange(len(stages))[::-1]
    h = 0.36
    for y, st in zip(ypos, stages):
        tv = 100.0 * st["sd_seconds"] / st["seconds"] if st["seconds"] else 0.0
        mv = 100.0 * st["sd_peak"] / st["peak_gib"] if st["peak_gib"] else 0.0
        axr.barh(y + h / 2, tv, height=h, color=st["color"],
                 edgecolor="white", lw=0.5)
        axr.barh(y - h / 2, mv, height=h, color=st["color"], alpha=0.38,
                 edgecolor="white", lw=0.5)
        axr.text(tv + 0.18, y + h / 2, "%.1f" % tv, va="center",
                 fontsize=6.8, color="#333333")
        axr.text(mv + 0.18, y - h / 2, "%.1f" % mv, va="center",
                 fontsize=6.8, color="#666666")
    axr.set_yticks(ypos)
    axr.set_yticklabels([s["label"] for s in stages], fontsize=8.0)
    xmax = max([100.0 * s["sd_seconds"] / s["seconds"] if s["seconds"] else 0.0
                for s in stages] +
               [100.0 * s["sd_peak"] / s["peak_gib"] if s["peak_gib"] else 0.0
                for s in stages] + [1.0])
    axr.set_xlim(0, max(4.0, xmax * 1.35))
    axr.set_ylim(-0.7, len(stages) - 0.3)
    axr.set_xlabel("relative SD (% of mean)", fontsize=9)
    axr.set_title("Measurement uncertainty", fontsize=11, loc="left")
    axr.grid(True, axis="x", ls=":", alpha=0.45)
    axr.set_axisbelow(True)
    axr.legend(handles=[Patch(color="#555555", label="runtime"),
                        Patch(color="#555555", alpha=0.38,
                              label="peak RSS")],
               loc="lower right", fontsize=7.5, frameon=False)

    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    fig.savefig(out, dpi=args.dpi)
    pdf = os.path.splitext(out)[0] + ".pdf"
    fig.savefig(pdf)
    print("[out] %s" % out)
    print("[out] %s" % pdf)

    print("| stage | runtime | peak RSS | n |")
    print("| :--- | ---: | ---: | ---: |")
    for st in stages:
        print("| %s | %.1f +/- %.1f s | %.2f +/- %.2f GiB | %d |"
              % (st["label"], st["seconds"], st["sd_seconds"],
                 st["peak_gib"], st["sd_peak"], st["reps"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
