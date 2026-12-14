#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot_r_vs_outsemble.py

Draw the head-to-head figure for the scale benchmark: the original R OUTRIDER
package against outsemble, **same matrix, same q=42, same 8 iterations, same
16 threads, 5 repeats each**.

Inputs are the two aggregated CSVs written by ``results/extract_reps5_table.py``:

    outsemble_scale_reps5_summary.csv     (outsemble rows, 11 configs)
    outsemble_vs_r_summary.csv            (the same rows + r_outrider rows)

Panel A: stage runtime [s]          Panel B: peak RSS [GiB]
  stars  = R (only OUTRIDER exists there)
  circles= outsemble OUTRIDER stage
  squares= outsemble AXO total, lof_block=32
  triangles = outsemble AXO total, lof_block=8 (2000/5000 only)

Ratios annotate R / outsemble at each measured S.

Usage:
    python plot_r_vs_outsemble.py \
        --summary outsemble_vs_r_summary.csv \
        --out outsemble_vs_r_ratio.png
"""
from __future__ import annotations

import argparse
import csv
import re

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

NUM_RE = re.compile(r"([0-9.]+)\s*\+/-\s*([0-9.]+)")


def parse_num(text):
    """'691.04 +/- 7.40088' -> (691.04, 7.40088); '-' -> (nan, nan)."""
    m = NUM_RE.search(text or "")
    if not m:
        return (np.nan, np.nan)
    return (float(m.group(1)), float(m.group(2)))


def load(path):
    with open(path, encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    out = []
    for r in rows:
        rec = {
            "S": int(r["S"]),
            "method": r["method"],
            "B": int(float(r["lof_block"])),
            "n": int(float(r["n_reps"])),
            "iters": int(float(r["iters"])),
        }
        for key in ("wall_s", "outrider_s", "axo_s", "peak_GiB", "B_per_cell"):
            rec[key] = parse_num(r.get(key, ""))
        out.append(rec)
    return out


def series(rows, method, B=None, field="wall_s"):
    pts = [r for r in rows
           if r["method"] == method and (B is None or r["B"] == B)]
    if not pts:
        return (np.array([]), np.array([]), np.array([]))
    pts.sort(key=lambda r: r["S"])
    S = np.array([p["S"] for p in pts], float)
    y = np.array([p[field][0] for p in pts])
    e = np.array([p[field][1] for p in pts])
    return S, y, e


def draw(rows, out, dpi):
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.4))

    C_R = "#111111"
    C_AXO = "#c0392b"
    C_AXO8 = "#e08a80"
    C_OUT = "#1f5fa9"

    for ax, field, ylabel, title, ylim in (
        (axes[0], "wall_s", "stage runtime (s)", "A   runtime (16 threads, q=42, 8 iters)",
         None),
        (axes[1], "peak_GiB", "peak RSS (GiB)", "B   peak memory", None),
    ):
        S, y, e = series(rows, "r_outrider", field=field)
        ax.errorbar(S, y, yerr=e, fmt="*", ms=17, mfc="white", mec=C_R, mew=1.8,
                    ecolor=C_R, capsize=3, lw=1.2,
                    label="original R OUTRIDER (total, incl. p-values)", zorder=5)

        S, y, e = series(rows, "outrider", field=field)
        ax.errorbar(S, y, yerr=e, fmt="o", ms=7, color=C_OUT, ecolor=C_OUT,
                    capsize=3, lw=1.6, label="outsemble OUTRIDER stage", zorder=4)

        S, y, e = series(rows, "axo", 32, field=field)
        ax.errorbar(S, y, yerr=e, fmt="s", ms=7, color=C_AXO, ecolor=C_AXO,
                    capsize=3, lw=1.8, label="outsemble AXO total, lof_block=32", zorder=4)

        S, y, e = series(rows, "axo", 8, field=field)
        ax.errorbar(S, y, yerr=e, fmt="^", ms=8, mfc="white", mec=C_AXO8,
                    ecolor=C_AXO8, capsize=3, lw=0,
                    label="outsemble AXO total, lof_block=8", zorder=4)

        ax.set_xlabel("number of samples (S)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.set_xscale("log")
        ax.set_xticks([753, 1000, 2000, 5000])
        ax.set_xticklabels(["753", "1,000", "2,000", "5,000"])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.grid(True, ls=":", alpha=0.45, which="major")
        ax.set_xlim(650, 5800)

        # ratio labels: R / outsemble, only where both exist
        if field == "wall_s":
            base = {r["S"]: r["outrider_s"][0] for r in rows
                    if r["method"] == "outrider" and r["B"] == 32}
            tot = {r["S"]: r["wall_s"][0] for r in rows
                   if r["method"] == "axo" and r["B"] == 32}
            for r in rows:
                if r["method"] != "r_outrider":
                    continue
                S = r["S"]
                if S in base:
                    # stage vs stage: R FIT_SECONDS / outsemble OUTRIDER stage
                    ax.annotate("%.1f×" % (r["outrider_s"][0] / base[S]),
                                (S, r["wall_s"][0]), xytext=(0, 14),
                                textcoords="offset points", ha="center",
                                fontsize=8.5, color=C_OUT,
                                bbox=dict(fc="white", ec="none", alpha=0.7, pad=1.0))
                if S in tot:
                    ax.annotate("%.1f×" % (r["wall_s"][0] / tot[S]),
                                (S, r["wall_s"][0]), xytext=(0, -20),
                                textcoords="offset points", ha="center",
                                fontsize=8.5, color=C_AXO,
                                bbox=dict(fc="white", ec="none", alpha=0.7, pad=1.0))
        else:
            base = {r["S"]: r["peak_GiB"][0] for r in rows
                    if r["method"] == "axo" and r["B"] == 8}
            tot = {r["S"]: r["peak_GiB"][0] for r in rows
                   if r["method"] == "axo" and r["B"] == 32}
            for r in rows:
                if r["method"] != "r_outrider":
                    continue
                S = r["S"]
                for table, dy, color in ((tot, 14, C_AXO), (base, -20, C_AXO8)):
                    if S in table:
                        ax.annotate("%.1f×" % (r["peak_GiB"][0] / table[S]),
                                    (S, r["peak_GiB"][0]), xytext=(0, dy),
                                    textcoords="offset points", ha="center",
                                    fontsize=8.5, color=color,
                                    bbox=dict(fc="white", ec="none", alpha=0.7, pad=1.0))

    axes[0].set_ylim(-250, 5400)
    axes[1].set_ylim(-0.6, 31.5)

    # one shared legend below both panels (same series in both, no overlap)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9,
               frameon=False, bbox_to_anchor=(0.5, -0.02))

    # headline: per-sample cost of one iteration at the largest measured S
    r_big = max((r for r in rows if r["method"] == "r_outrider"),
                key=lambda r: r["S"])
    o_big = max((r for r in rows
                 if r["method"] == "outrider" and r["B"] == 32),
                key=lambda r: r["S"])
    smax = r_big["S"]
    r_ms = r_big["outrider_s"][0] / smax / 8 * 1000
    o_ms = o_big["outrider_s"][0] / smax / 8 * 1000
    axes[0].annotate("%s samples, per sample per iteration:\n"
                     "R OUTRIDER %.0f ms   vs   outsemble OUTRIDER %.1f ms"
                     % (format(smax, ","), r_ms, o_ms),
                     xy=(0.03, 0.72), xycoords="axes fraction", fontsize=8.5,
                     va="top",
                     bbox=dict(fc="#f4f4f4", ec="#bbbbbb", pad=4.0))

    fig.suptitle("outsemble vs. original R OUTRIDER — identical matrices, "
                 "q=42, 8 iterations, 16 threads, median of 5",
                 fontsize=10.5, y=1.0)
    fig.tight_layout()
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    print("[out] %s" % out)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--summary", default="outsemble_vs_r_summary.csv")
    ap.add_argument("--out", default="outsemble_vs_r_ratio.png")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args(argv)
    return draw(load(args.summary), args.out, args.dpi)


if __name__ == "__main__":
    raise SystemExit(main())
