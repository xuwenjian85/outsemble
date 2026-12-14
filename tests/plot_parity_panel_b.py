#!/usr/bin/env python
"""Draw the parity panel (Figure 1B style) from check_parity.py summaries.

The four bars are the largest absolute deviation of each stage from the
reference pipeline:

    OUTSINGLE z-score  -> unrounded stage-1 comparison
    OUTSINGLE p-value  -> unrounded stage-2 comparison
    OUTRIDER padj      -> end-to-end comparison
    AXO score (2 d.p.) -> end-to-end comparison

Unlike the original ``check_parity_py/plot_panel_b.py`` this version is
driven by the JSON emitted by the *new* ``tests/check_parity.py``, which
works for arbitrary datasets:

    python tests/check_parity.py --counts ... --ref-dir ... --prefix ... \
        --json parity_ly111.json
    python tests/plot_parity_panel_b.py --json parity_ly111.json -o panel.png

Several datasets can be stacked into one figure (one subplot each):

    python tests/plot_parity_panel_b.py \
        --json parity_toy.json parity_ly111.json -o panel_multi.png

The script also accepts the older flat schema
(``parity_panelB.example.json``), so existing JSON files keep working.

When a summary contains both ``axo`` (end-to-end) and ``axo_ref_inputs``
(same-input rewrite check), the default four-bar view uses
``axo_ref_inputs`` for the AXO row; pass an explicit ``--keys`` list to show
``axo`` or both.
"""
from __future__ import annotations

import argparse
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogFormatterMathtext

DEFAULT_ORDER = ["outsingle_z", "outsingle_p", "outrider_padj", "axo"]

DEFAULT_PRECISION_LINES = [
    {"value": 1e-6, "color": "#e05252", "label": "matrix output precision (%.6g)"},
    {"value": 1e-2, "color": "#a06fd0", "label": "AXO output precision (%.2f)"},
]

KEY_COLOR = {
    "outsingle_z": "#6f9e4b",
    "outsingle_p": "#a9c98d",
    "outrider_padj": "#e1933a",
    "axo": "#f0c68a",
    "axo_ref_inputs": "#7aa6b8",
}
KEY_EDGE = {
    "outsingle_z": "#4f7a33",
    "outsingle_p": "#7ba05b",
    "outrider_padj": "#b26f1c",
    "axo": "#cf9a55",
    "axo_ref_inputs": "#527b8c",
}
DEFAULT_LABELS = {
    "outsingle_z": "OUTSINGLE z-score",
    "outsingle_p": "OUTSINGLE p-value",
    "outrider_padj": "OUTRIDER padj",
    "axo": "AXO score (2 d.p.)",
    "axo_ref_inputs": "AXO (reference inputs)",
}


def fmt_value(v):
    v = float(v)
    if v == 0:
        return "0"
    return "%.2g" % v


def fmt_total(n):
    n = int(n)
    if n >= 1_000_000:
        return "%.3g M" % (n / 1_000_000.0)
    if n >= 1_000:
        return "%.3g k" % (n / 1_000.0)
    return str(n)


def load_cases(path):
    """Return a list of case dicts from a flat or ``{"cases": [...]}`` JSON."""
    with open(path) as fh:
        data = json.load(fh)
    defaults = {
        "title": data.get("title", "Agreement with the reference pipeline"),
        "order": data.get("order", DEFAULT_ORDER),
        "precision_lines": data.get("precision_lines", DEFAULT_PRECISION_LINES),
        "xlim_exp": data.get("xlim_exp"),
    }
    cases = data.get("cases") if "cases" in data else [data]
    out = []
    for case in cases:
        merged = dict(defaults)
        merged.update(case)
        if "entries" not in merged:
            continue
        out.append(merged)
    if not out:
        raise SystemExit("no entries to plot in %s" % path)
    return out


def _line_label(line):
    label = line.get("label", "")
    try:
        return label % float(line["value"])
    except (TypeError, ValueError):
        return label


def _case_labels(cases):
    labels = []
    for i, case in enumerate(cases):
        label = case.get("cohort") or case.get("prefix") or case.get("case")
        if not label:
            label = "dataset %d" % (i + 1)
        labels.append(str(label))
    return labels


def _display_order(case, order):
    """Prefer the same-input AXO row when both AXO flavours are available.

    ``axo_ref_inputs`` isolates the AXO rewrite; ``axo`` is the end-to-end
    score and also carries any OUTRIDER fit difference.  Keeping one AXO row
    means the four-bar layout stays the same while the default view shows the
    meaningful rewrite check.
    """
    entries = case.get("entries", {})
    out = []
    for key in order:
        if key == "axo" and "axo_ref_inputs" in entries:
            out.append("axo_ref_inputs")
        elif key == "axo_ref_inputs" and "axo_ref_inputs" not in entries \
                and "axo" in entries:
            out.append("axo")
        else:
            out.append(key)
    return out


def _x_extent(cases, order, precision_lines, override=None):
    if override is not None:
        return override
    vals = []
    for case in cases:
        display = _display_order(case, order)
        for key in display:
            entry = case["entries"].get(key)
            if entry:
                v = float(entry["max_abs"])
                if v > 0:
                    vals.append(v)
    for line in precision_lines:
        vals.append(float(line["value"]))
    if not vals:
        return -16.6, -1.5
    lo, hi = min(vals), max(vals)
    xmin = math.floor(math.log10(lo)) - 0.6
    xmax = math.ceil(math.log10(hi)) + 0.6
    if xmax - xmin < 4.0:
        xmin = xmax - 4.0
    return xmin, xmax


def _plot_case(ax, case, order, xmin_exp, xmax_exp, precision_lines,
               show_title=True):
    entries = case["entries"]
    display = _display_order(case, order)
    keys = [k for k in display if k in entries]
    if not keys:
        ax.axis("off")
        return False

    base = 10.0 ** xmin_exp
    floor_value = base * 3.0
    ys = [display.index(k) for k in keys]

    values = []
    for key in keys:
        v = float(entries[key]["max_abs"])
        values.append(max(v, floor_value))

    ax.barh(ys, [v - base for v in values], left=base, height=0.62,
            color=[KEY_COLOR.get(k, "#8c8c8c") for k in keys],
            edgecolor=[KEY_EDGE.get(k, "#5a5a5a") for k in keys], zorder=3)

    ax.set_facecolor("white")
    ax.set_xscale("log")
    ax.set_xlim(10.0 ** xmin_exp, 10.0 ** xmax_exp)
    ax.set_ylim(len(display) - 0.5, -0.5)
    labels = [entries[k].get("label", k) if k in entries
              else DEFAULT_LABELS.get(k, k) for k in display]
    ax.set_yticks(list(range(len(display))))
    ax.set_yticklabels(labels, fontsize=10)
    for tick, key in zip(ax.get_yticklabels(), display):
        if key not in entries:
            tick.set_color("#b0b0b0")
    step = 2 if (xmax_exp - xmin_exp) <= 20 else 4
    ticks = list(range(int(math.ceil(xmin_exp)),
                       int(math.floor(xmax_exp)) + 1, step))
    ax.set_xticks([10.0 ** e for e in ticks])
    ax.xaxis.set_major_formatter(LogFormatterMathtext(base=10))

    ax.grid(True, which="major", axis="y", color="#d9d9d9", ls="-",
            lw=0.8, zorder=0)
    ax.grid(True, which="major", axis="x", color="#ececec", ls=":",
            lw=0.6, zorder=0)

    xlo, xhi = 10.0 ** xmin_exp, 10.0 ** xmax_exp
    for key, yi in zip(keys, ys):
        entry = entries[key]
        real = float(entry["max_abs"])
        txt = "%s (%s / %s)" % (fmt_value(real),
                                fmt_total(entry.get("n_differ", 0)),
                                fmt_total(entry.get("n_total", 0)))
        x = max(real * 1.35, floor_value * 2.0)
        frac = ((math.log10(x) - xmin_exp) / (xmax_exp - xmin_exp)
                if x > 0 else 1.0)
        if frac > 0.70:
            # no room after the bar: right-align inside its end
            ax.text(xhi * 0.97, yi, txt, va="center", ha="right",
                    fontsize=8, color="#222222", zorder=4)
        else:
            ax.text(x, yi, txt, va="center", ha="left", fontsize=8,
                    color="#222222", zorder=4)

    for line in precision_lines:
        v = float(line["value"])
        if xlo < v < xhi:
            ax.axvline(v, color=line["color"], ls="--", lw=1.1, zorder=2)

    if show_title:
        title = case.get("cohort") or case.get("prefix") or case.get("case")
        ax.set_title(str(title), fontsize=9, loc="left")
    ax.set_ylabel("")
    return True


def draw(cases, out, title=None, xlim_exp=None, dpi=150,
         order_override=None):
    global_order = list(order_override or [])
    if not global_order:
        for case in cases:
            for key in case.get("order", DEFAULT_ORDER):
                if key not in global_order:
                    global_order.append(key)
    precision_lines = cases[0].get("precision_lines", DEFAULT_PRECISION_LINES)
    xmin_exp, xmax_exp = _x_extent(cases, global_order, precision_lines,
                                   override=xlim_exp)
    labels = _case_labels(cases)

    n = len(cases)
    if n == 1:
        fig, axes = plt.subplots(figsize=(8.6, 5.2), dpi=dpi)
        fig.patch.set_facecolor("white")
        axes = [axes]
        fig.subplots_adjust(left=0.30, right=0.82, top=0.90, bottom=0.21)
    else:
        height = max(2.6, 2.3 * n)
        fig, axes = plt.subplots(n, 1, figsize=(8.6, height + 1.5),
                                 dpi=dpi, sharex=True)
        fig.patch.set_facecolor("white")
        fig.subplots_adjust(left=0.30, right=0.82, top=0.90,
                            bottom=0.16, hspace=0.55)

    drew_any = False
    for ax, case, label in zip(axes, cases, labels):
        ok = _plot_case(ax, case, global_order, xmin_exp, xmax_exp,
                        precision_lines, show_title=(n > 1))
        drew_any = drew_any or ok
        if n > 1 and not ok:
            ax.set_title(label, fontsize=9, loc="left")

    if not drew_any:
        raise SystemExit("no entries to plot; nothing to do")

    axes[-1].set_xlabel("Max deviation from reference", fontsize=10)
    fig.suptitle(title or cases[0].get(
        "title", "Agreement with the reference pipeline"),
        fontsize=11, x=0.02, ha="left")

    handles = [Line2D([0], [0], color=line["color"], ls="--", lw=1.1)
               for line in precision_lines]
    fig.legend(handles, [_line_label(line) for line in precision_lines],
               loc="lower center", bbox_to_anchor=(0.56, 0.005),
               ncol=len(handles), frameon=False, fontsize=7,
               handlelength=1.8, columnspacing=2.0)

    fig.savefig(out)
    plt.close(fig)
    return out


def parse_xlim(text):
    if not text:
        return None
    parts = text.replace(",", " ").split()
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("--xlim-exp wants 'min,max'")
    return float(parts[0]), float(parts[1])


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", nargs="+", default=["parity_panelB.json"],
                    help="JSON summary/ies written by tests/check_parity.py")
    ap.add_argument("-o", "--out", default="figure1_panelB.png",
                    help="output image (PNG/PDF/SVG by extension)")
    ap.add_argument("--title", default=None)
    ap.add_argument("--xlim-exp", type=parse_xlim, default=None,
                    metavar="MIN,MAX",
                    help="override the log10 x limits, e.g. -17,0")
    ap.add_argument("--keys", default=None,
                    help="comma list of entries to draw, e.g. "
                         "outsingle_z,outsingle_p,axo_ref_inputs")
    ap.add_argument("--dpi", type=int, default=150)
    args = ap.parse_args(argv)

    cases = []
    for path in args.json:
        cases.extend(load_cases(path))

    order = None
    if args.keys:
        order = [k.strip() for k in args.keys.split(",") if k.strip()]

    draw(cases, args.out, title=args.title, xlim_exp=args.xlim_exp,
         dpi=args.dpi, order_override=order)
    print("wrote %s (%d case%s)" % (args.out, len(cases),
                                    "" if len(cases) == 1 else "s"))


if __name__ == "__main__":
    main()
