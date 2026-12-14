#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""plot_method_curves.py

Three-panel scaling figure for the q=S//5 GTEx whole-blood benchmark.

    A  end-to-end time   original R->OutSingle->AXOLATL chain vs outsemble axo
    B  stage time        OUTRIDER / OUTSINGLE / AXO, original vs outsemble
    C  peak memory       original stages vs the outsemble full-run peak

Style: colour and marker shape identify the method, marker fill identifies the
implementation --- open = original, filled = outsemble.  Dashed lines are
curve fits; the shaded region to the right of the dotted line is extrapolated
beyond the largest measured cohort.

    python plot_method_curves.py \
        --summary results/2026-12-09_scale_bench_q5_formal/outsemble_methods_q5_summary.csv \
        --out results/2026-12-09_scale_bench_q5_formal/outsemble_methods_curves.png \
        --q-label "q=S/5"

Both PNG and PDF are written next to `--out`, whatever its extension.
"""
from __future__ import annotations

import argparse
import csv
import os
import re

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.ticker

NUM_RE = re.compile(r"([-+0-9.eE]+)\s*\+/-\s*([-+0-9.eE]+)")

# Okabe-Ito colours: distinguishable in greyscale / colour-vision deficiency.
COLORS = {
    "outrider": "#0072B2",    # blue
    "outsingle": "#E69F00",   # orange
    "axo": "#009E73",         # green
    "pipeline": "#6A3D9A",    # purple, end-to-end
}
MARKERS = {"outrider": "o", "outsingle": "^", "axo": "s", "pipeline": "D"}
METHOD_LABEL = {
    "outrider": "OUTRIDER",
    "outsingle": "OUTSINGLE",
    "axo": "AXO",
    "pipeline": "end-to-end",
}


def parse_num(text):
    m = NUM_RE.search(text or "")
    return (float(m.group(1)), float(m.group(2))) if m else (np.nan, np.nan)


def load(path):
    with open(path, encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    out = []
    for r in rows:
        rec = {"S": int(r["S"]), "method": r["method"],
               "B": int(float(r["lof_block"])), "n": int(float(r["n_reps"])),
               "q": int(float(r["q"])) if r.get("q") not in (None, "") else 0}
        for key in ("wall_s", "outrider_s", "outsingle_s", "axo_s",
                    "peak_GiB"):
            rec[key] = parse_num(r.get(key, ""))
        out.append(rec)
    return out


def preferred_block(rows, method, prefer=8):
    """One row per S, preferring lof_block=8, else the smallest block."""
    sizes = sorted({r["S"] for r in rows if r["method"] == method})
    out = []
    for S in sizes:
        cand = [r for r in rows if r["method"] == method and r["S"] == S]
        hit = [r for r in cand if r["B"] == prefer]
        out.append(hit[0] if hit else min(cand, key=lambda r: r["B"]))
    return out


def fit_curve(S, y):
    """Pick the lowest polynomial degree (1 or 2) that fits noticeably better."""
    coef1 = np.polyfit(S, y, 1)
    res1 = np.max(np.abs(np.polyval(coef1, S) - y) / np.abs(y))
    if len(S) < 3:
        return coef1, res1, 1
    coef2 = np.polyfit(S, y, 2)
    res2 = np.max(np.abs(np.polyval(coef2, S) - y) / np.abs(y))
    if res2 < 0.5 * res1 and res1 - res2 > 0.01:
        return coef2, res2, 2
    return coef1, res1, 1


def chain_series(rows):
    """Original end-to-end chain: R OUTRIDER -> OutSingle -> AXOLATL (serial).

    Time adds up; the peak is the largest stage peak (the R stage).
    """
    parts = [preferred_block(rows, m) for m in
             ("r_outrider", "r_outsingle", "orig_axolotl")]
    maps = [{p["S"]: p for p in part} for part in parts]
    common = sorted(set.intersection(*[set(m) for m in maps]))
    out = []
    for S in common:
        ps = [m[S] for m in maps]
        t = sum(p["wall_s"][0] for p in ps)
        sd = float(np.sqrt(sum(p["wall_s"][1] ** 2 for p in ps)))
        best = max(ps, key=lambda p: p["peak_GiB"][0])
        out.append({"S": S, "wall_s": (t, sd), "peak_GiB": best["peak_GiB"]})
    return out


def _data(rows):
    # q=S//5 runs use the tree engine and are stored as ``axo_tree``; the
    # older q=42 summary stores the same thing as ``axo``.
    axo = (preferred_block(rows, "axo_tree", prefer=8)
           or preferred_block(rows, "axo", prefer=8))
    r = preferred_block(rows, "r_outrider")
    osingle = preferred_block(rows, "r_outsingle")
    axolotl = preferred_block(rows, "orig_axolotl")
    chain = chain_series(rows)
    return axo, r, osingle, axolotl, chain


# Each panel: (title, ylabel, log_y, series)
# series: (points, value_key, method_key, filled)
def _panels(rows):
    axo, r, osingle, axolotl, chain = _data(rows)
    return (
        ("A   End-to-end time", "time (s)", True, [
            (chain, "wall_s", "pipeline", False),
            (axo, "wall_s", "pipeline", True),
        ]),
        ("B   Stage time", "stage time (s)", True, [
            (r, "wall_s", "outrider", False),
            (axo, "outrider_s", "outrider", True),
            (osingle, "wall_s", "outsingle", False),
            (axo, "outsingle_s", "outsingle", True),
            (axolotl, "wall_s", "axo", False),
            (axo, "axo_s", "axo", True),
        ]),
        ("C   Peak memory", "peak RSS (GiB)", False, [
            (r, "peak_GiB", "outrider", False),
            (osingle, "peak_GiB", "outsingle", False),
            (axolotl, "peak_GiB", "axo", False),
            # The only outsemble memory measurement is the full axo run, so it
            # is shown once, as the filled partner of the AXO pair.
            (axo, "peak_GiB", "axo", True),
        ]),
    )


def _legend(fig):
    handles = [
        Line2D([], [], ls="none", marker=MARKERS[k], ms=8,
               mfc=COLORS[k], mec=COLORS[k], label=METHOD_LABEL[k])
        for k in ("outrider", "outsingle", "axo", "pipeline")
    ]
    handles += [
        Line2D([], [], ls="none", marker="o", ms=8, mfc="white", mec="#444444",
               mew=1.4, label="original (open)"),
        Line2D([], [], ls="none", marker="o", ms=8, mfc="#444444",
               mec="#444444", label="outsemble (filled)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=9,
               frameon=False, bbox_to_anchor=(0.5, 0.005),
               title="colour = method    ·    fill = implementation",
               title_fontsize=9)


def draw(rows, out, dpi, xmax, q_label="q=S/5", suptitle=None):
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))
    smax = 0.0

    for ax, (title, ylabel, log_y, series) in zip(axes, _panels(rows)):
        for pts, key, method, filled in series:
            pts = [p for p in pts
                   if np.isfinite(p[key][0]) and np.isfinite(p[key][1])]
            if not pts:
                continue
            S = np.array([p["S"] for p in pts], float)
            y = np.array([p[key][0] for p in pts], float)
            e = np.array([p[key][1] for p in pts], float)
            smax = max(smax, S.max())

            color = COLORS[method]
            ax.errorbar(S, y, yerr=e, fmt=MARKERS[method], ms=8,
                        color=color, mfc=color if filled else "white",
                        mec=color, mew=1.5, ecolor=color, capsize=2.5,
                        lw=1.1, zorder=5 if filled else 4)

            if len(S) < 2:
                continue
            coef, resid, deg = fit_curve(S, y)
            xs = np.linspace(S.min(), xmax, 300)
            ys = np.polyval(coef, xs)
            if log_y:
                keep = ys > 0
                xs, ys = xs[keep], ys[keep]
            ax.plot(xs, ys, ls="--", lw=1.1, color=color,
                    alpha=0.45 if title.startswith("C") else 0.7, zorder=2)
            print("%-22s %-3s %-9s deg=%d  maxRelResid=%.2f%%"
                  % (METHOD_LABEL[method], title[0],
                     "outsemble" if filled else "original", deg, 100 * resid))

        ax.set_xscale("log")
        ax.set_xticks([753, 1000, 2000, 5000])
        ax.set_xticklabels(["753", "1,000", "2,000", "5,000"])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlim(650, xmax)
        ax.set_xlabel("cohort size (samples)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.grid(True, ls=":", alpha=0.4)
        if log_y:
            ax.set_yscale("log")
        else:
            ax.set_ylim(bottom=0)

    # One dotted line and one shaded band, shared by all three panels.
    for ax in axes:
        ax.axvline(smax, color="#777777", ls=":", lw=1.0, zorder=1)
        ax.axvspan(smax, xmax, color="#f2f2f2", alpha=0.6, zorder=0)

    _legend(fig)
    if suptitle is None:
        suptitle = ("GTEx whole blood  ·  %s  ·  8 iterations  ·  16 threads"
                    % q_label)
    fig.suptitle(suptitle, fontsize=11, y=0.985)
    fig.tight_layout(rect=(0.0, 0.10, 1.0, 0.95))

    base, ext = os.path.splitext(out)
    for suffix in (".png", ".pdf"):
        path = out if ext.lower() == suffix else base + suffix
        fig.savefig(path, dpi=dpi)
        print("[out] %s" % path)
    return 0


def _auto_q_label(rows):
    pairs = [(r["S"], r["q"]) for r in rows if r.get("q")]
    if not pairs:
        return "q=42"
    qs = {q for _, q in pairs}
    if len(qs) == 1:
        return "q=%d" % next(iter(qs))
    if all(abs(q - S / 5.0) <= 1 for S, q in pairs):
        return "q=S/5"
    return "q=%s" % ",".join(str(q) for q in sorted(qs))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--summary", nargs="+",
                    default=["outsemble_methods_summary.csv"])
    ap.add_argument("--out", default="outsemble_methods_curves.png")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--xmax", type=float, default=None,
                    help="x-axis upper limit (default 1.22x largest S)")
    ap.add_argument("--q-label", default=None,
                    help="q shown in the title (default: infer from the CSV)")
    ap.add_argument("--title", default=None, help="override the suptitle")
    args = ap.parse_args(argv)
    rows = []
    for path in args.summary:
        rows.extend(load(path))
    xmax = args.xmax or 1.22 * max(r["S"] for r in rows)
    q_label = args.q_label or _auto_q_label(rows)
    return draw(rows, args.out, args.dpi, float(xmax), q_label, args.title)


if __name__ == "__main__":
    raise SystemExit(main())
