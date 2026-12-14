"""Command line entry point (``outsemble``).

One executable, three methods::

    outsemble outrider counts.tsv results/    # OUTRIDER only
    outsemble outsingle counts.tsv results/   # OUTSINGLE only
    outsemble axo counts.tsv results/         # OUTRIDER + OUTSINGLE + AXO
    outsemble run counts.tsv results/ -m axo  # same, explicit method

``outsemble counts.tsv results/`` is kept as a shorthand for ``outsemble run``.
A YAML config can supply paths and per-method parameters::

    outsemble run --config run.yaml
    outsemble --config run.yaml          # shorthand for the line above
    outsemble axo --config run.yaml counts.tsv results/

``outsemble report results/ -o report.html`` builds an interactive HTML view
of all result files below ``results/``.
"""
from __future__ import annotations

import argparse
import os
import sys

from . import __version__
from .config import ConfigError, default_config, effective_runs, load_config
from .pipeline import METHODS, default_prefix, normalize_method

METHODS = tuple(METHODS)


class UsageError(ValueError):
    """Bad combination of CLI flags and/or config values."""


def _common(p):
    p.add_argument("counts", nargs="?", help="genes x samples TSV (optionally .gz)")
    p.add_argument("outdir", nargs="?", help="output directory")
    p.add_argument("-c", "--config", default=None, metavar="YAML",
                   help="YAML run configuration (paths + per-method parameters)")
    p.add_argument("--prefix", default=None,
                   help="output basename (default: input basename)")
    p.add_argument("--html", action=argparse.BooleanOptionalAction,
                   default=None,
                   help="write an interactive HTML report after the run")
    p.add_argument("--html-output", default=None, metavar="FILE",
                   help="HTML report path (default: <outdir>/<prefix>_report.html)")
    p.add_argument("--report-top", type=int, default=None, metavar="N",
                   help="initially render N event rows in the HTML report "
                        "(default: 200)")
    p.add_argument("--quiet", action="store_true", help="less logging")


def _add_outrider_opts(p):
    p.add_argument("-q", "--q", type=int, default=None,
                   help="OUTRIDER encoding dimension (default: n_samples // 3)")
    p.add_argument("-t", "--threads", type=int, default=None,
                   help="threads for the OUTRIDER fit (default: 16)")


def _add_axo_opts(p, top_default=5):
    p.add_argument("--percent", type=float, default=None,
                   help="top correlated-gene window for devi, in percent "
                        "(default: 0.1 = 0.1%%)")
    p.add_argument("--neighbors", type=int, default=None,
                   help="LOF neighbours (default: 20)")
    p.add_argument("--seed", type=int, default=None,
                   help="AXO tie-breaking RNG seed (default: 0)")
    p.add_argument("--top", type=int, default=top_default,
                   help="show the N most outlying AXO cells (default: 5, 0=off)")


def _add_outsingle_opts(p):
    p.add_argument("--transpose", action=argparse.BooleanOptionalAction,
                   default=None,
                   help="also compute the transpose OUTSINGLE pass")


def _build_parser():
    ap = argparse.ArgumentParser(
        prog="outsemble",
        description="OUTRIDER + OUTSINGLE + AXO in one process (outsemble). "
                    "Pick a method; `axo` runs all three.")
    ap.add_argument("--version", action="version",
                    version="outsemble %s" % __version__)
    sub = ap.add_subparsers(
        dest="command",
        metavar="{outrider,outsingle,axo,run,report,info}")

    p = sub.add_parser("outrider",
                       help="run OUTRIDER only (padj/pvalue/zscore/normcounts)")
    _common(p)
    _add_outrider_opts(p)

    p = sub.add_parser("outsingle", help="run OUTSINGLE only (z-score/p-value)")
    _common(p)
    _add_outsingle_opts(p)

    p = sub.add_parser("axo", help="run all three methods and report AXO")
    _common(p)
    _add_outrider_opts(p)
    _add_outsingle_opts(p)
    _add_axo_opts(p)

    p = sub.add_parser("run", help="run one method (alias of the subcommands)")
    _common(p)
    p.add_argument("-m", "--method", choices=METHODS, default=None,
                   help="method to run (default: axo)")
    _add_outrider_opts(p)
    _add_axo_opts(p)
    _add_outsingle_opts(p)

    p = sub.add_parser("report",
                       help="build an interactive HTML report from result files")
    p.add_argument("paths", nargs="+",
                   help="result directories and/or individual result files")
    p.add_argument("-o", "--output", default=None, metavar="FILE",
                   help="output HTML (default: outsemble_report.html)")
    p.add_argument("--title", default=None, help="report title")
    p.add_argument("--top", type=int, default=200, metavar="N",
                   help="initially render N event rows (default: 200, 0=all)")
    p.add_argument("--max-events", type=int, default=0, metavar="N",
                   help="write at most N events (default: 0 = all)")
    p.add_argument("-T", "--threshold", metavar="KEY=VALUE",
                   action="append", default=None,
                   help="per-method significance threshold, e.g. "
                        "-T outrider=0.01 -T axo=-3 (repeatable)")
    p.add_argument("--quiet", action="store_true", help="less logging")

    sub.add_parser("info", help="show versions and whether OUTRIDER is available")
    return ap


def _print_info():
    import platform

    import numpy
    import pandas
    import scipy

    import outsemble

    print("outsemble %s" % outsemble.__version__)
    print("python %s  %s" % (platform.python_version(), platform.platform()))
    print("numpy %s  scipy %s  pandas %s"
          % (numpy.__version__, scipy.__version__, pandas.__version__))
    try:
        import yaml
        print("PyYAML %s" % yaml.__version__)
    except ImportError:
        print("PyYAML: NOT AVAILABLE (--config disabled)")
    try:
        from . import _outrider
        print("OUTRIDER core: %s %s"
              % (getattr(_outrider, "__version__", "?"),
                 _outrider.__file__))
        print("methods: outrider, outsingle, axo")
    except ImportError as exc:
        print("OUTRIDER core: NOT AVAILABLE (%s)" % exc)
        print("methods: outsingle (reinstall outsemble to build the extension)")
    print("report: self-contained interactive HTML")


def _print_table(res, top=0):
    import numpy as np

    t = res["timings"]
    outputs = res.get("outputs") or {}
    method = res["method"]
    rows = []

    labels = {
        "outrider_padj": ("OUTRIDER", "padj"),
        "outrider_pvalue": ("OUTRIDER", "pvalue"),
        "outrider_zscore": ("OUTRIDER", "zscore"),
        "outrider_normcounts": ("OUTRIDER", "normcounts"),
        "outsingle_z": ("OUTSINGLE", "z"),
        "outsingle_p": ("OUTSINGLE", "p"),
        "outsingle_t_z": ("OUTSINGLE", "z (transpose)"),
        "axo": ("AXO", "score (round 2)"),
    }
    for key, info in outputs.items():
        stage, short = labels.get(key, ("?", key))
        rows.append("  %-9s %-14s %-8s  %s"
                    % (stage, short, "x".join(map(str, info["shape"])),
                       info["path"]))
    if rows:
        print("outputs (%s):" % method)
        print("\n".join(rows))

    print("summary (%s):" % method)
    n = res["counts"].size
    if res.get("padj") is not None:
        print("  OUTRIDER   padj<0.05: %s / %s"
              % (format(int((res["padj"] < 0.05).sum()), ","), format(n, ",")))
    if res.get("outsingle_p") is not None:
        print("  OUTSINGLE  p<0.01:   %s / %s"
              % (format(int((res["outsingle_p"] < 0.01).sum()), ","),
                 format(n, ",")))
    if res.get("axo") is not None:
        a = res["axo"]
        print("  AXO        min=%-.3f  score<=-2: %s / %s"
              % (float(a.min()), format(int((a <= -2).sum()), ","),
                 format(n, ",")))
        if top > 0:
            flat = a.ravel()
            k = min(top, flat.size)
            idx = np.argpartition(flat, k - 1)[:k]
            idx = idx[np.argsort(flat[idx])]
            print("  top %d AXO cells (most negative first):" % k)
            for i in idx:
                g, s = divmod(int(i), a.shape[1])
                print("    %-12.3f  %-24s  %s"
                      % (flat[i], res["genes"][g], res["samples"][s]))

    order = ["read", "outrider", "outsingle", "axo", "write", "total"]
    print("timings: " + "  ".join("%s=%.2fs" % (k, t[k])
                                  for k in order if k in t))


def _cfg_value(args, eff, section, key, default=None):
    cli = getattr(args, key, None)
    if cli is not None:
        return cli
    if eff is not None:
        value = eff.get(section, {}).get(key, None) if section else eff.get(key)
        if value is not None:
            return value
    return default


def _build_run_specs(args, cfg, fixed_method=None):
    """Combine defaults, YAML config, per-run overrides and CLI flags."""
    cfg = cfg or default_config()
    effective = effective_runs(cfg)
    total = len(effective)
    counts = args.counts or cfg.get("counts")
    outdir = args.outdir or cfg.get("outdir")
    if not counts:
        raise UsageError("counts is required (positional argument or config: counts)")
    if not outdir:
        raise UsageError("outdir is required (positional argument or config: outdir)")
    if total > 1 and args.prefix:
        raise UsageError("--prefix cannot be used with a multi-run config; "
                         "set prefix/name per run instead")

    specs = []
    prefixes = []
    for eff in effective:
        index = eff["_run_index"]
        method = fixed_method or args.method or eff.get("method") or "axo"
        method = normalize_method(method)

        if total == 1:
            prefix = args.prefix or eff.get("prefix") or default_prefix(counts)
        elif eff.get("_run_prefix_explicit"):
            prefix = eff.get("prefix")
        elif eff.get("prefix"):
            prefix = "%s_run%d" % (eff["prefix"], index + 1)
        else:
            prefix = "%s_run%d" % (default_prefix(counts), index + 1)
        prefixes.append(prefix)
        if not prefix or prefix in (".", "..") or os.sep in prefix or (
                os.altsep and os.altsep in prefix):
            raise UsageError("output prefix must be a plain file basename, "
                             "got %r" % prefix)

        threads = _cfg_value(args, eff, "outrider", "threads", None)
        if threads is None:
            threads = eff.get("threads", 16)
        q = _cfg_value(args, eff, "outrider", "q", None)
        percent = _cfg_value(args, eff, "axo", "percent", 0.1)
        neighbors = _cfg_value(args, eff, "axo", "n_neighbors", 20)
        seed = _cfg_value(args, eff, "axo", "seed", 0)
        transpose = _cfg_value(args, eff, "outsingle", "transpose", False)
        html = args.html if args.html is not None else eff.get("html", False)
        report = eff.get("report", {})
        report_top = (args.report_top if args.report_top is not None
                      else report.get("top", 200))
        report_title = report.get("title")
        html_output = args.html_output or report.get("output")

        if int(threads) < 1:
            raise UsageError("threads must be >= 1")
        if q is not None and int(q) < 1:
            raise UsageError("q must be >= 1")
        if not (0 < float(percent) <= 100):
            raise UsageError("percent must be in (0, 100]")
        if int(neighbors) < 1:
            raise UsageError("n_neighbors must be >= 1")
        if int(seed) < 0:
            raise UsageError("seed must be >= 0")
        if int(report_top) < 0:
            raise UsageError("report top must be >= 0")

        specs.append({
            "method": method,
            "prefix": prefix,
            "counts": counts,
            "outdir": outdir,
            "pipeline": dict(
                counts_path=counts,
                outdir=outdir,
                prefix=prefix,
                q=q,
                threads=threads,
                method=method,
                percent=percent,
                n_neighbors=neighbors,
                outsingle_transpose=transpose,
                axo_seed=seed,
                axo_block=eff["axo"].get("block", 32),
                axo_lof_block=eff["axo"].get("lof_block", 256),
                axo_replace_zeros=eff["axo"].get("replace_zeros", True),
                write=True,
                verbose=not args.quiet,
            ),
            "html": bool(html),
            "html_output": html_output,
            "report_top": report_top,
            "report_title": report_title,
        })

    duplicates = {p for p in prefixes if prefixes.count(p) > 1}
    if duplicates:
        raise UsageError("duplicate output prefix(es): %s; set distinct "
                         "prefix/name per run" % ", ".join(sorted(duplicates)))
    return specs, outdir


def _run_report(args):
    from .report import build_report

    output = args.output
    if output is None:
        output = "outsemble_report.html"
    if args.top < 0:
        raise UsageError("--top must be >= 0")
    if args.max_events < 0:
        raise UsageError("--max-events must be >= 0")
    thresholds = {}
    for item in (args.threshold or []):
        if "=" not in item:
            raise UsageError("--threshold expects KEY=VALUE, got %r"
                             % (item,))
        key, value = item.split("=", 1)
        thresholds[key.strip()] = value.strip()
    try:
        info = build_report(args.paths, output, title=args.title,
                            top=args.top, max_events=args.max_events,
                            thresholds=thresholds or None)
    except (OSError, ValueError) as exc:
        raise UsageError(str(exc)) from exc
    if not args.quiet:
        print("report: %s (%d events, %d columns, %d files)"
              % (info["output"], info["events"], info["columns"],
                 info["files"]))
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    known = {"outrider", "outsingle", "axo", "run", "report", "info",
             "-h", "--help", "--version"}
    # Convenience/back-compat: ``outsemble counts.tsv outdir`` means method=axo.
    if argv and argv[0] not in known:
        argv = ["run"] + argv

    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    if args.command == "info":
        _print_info()
        return 0
    if args.command == "report":
        try:
            return _run_report(args)
        except UsageError as exc:
            parser.exit(2, "outsemble: error: %s\n" % exc)

    cfg = None
    if args.config:
        try:
            cfg = load_config(args.config)
        except ConfigError as exc:
            parser.exit(2, "outsemble: config error: %s\n" % exc)

    fixed_method = None if args.command == "run" else args.command
    try:
        specs, outdir = _build_run_specs(args, cfg,
                                         fixed_method=fixed_method)
    except UsageError as exc:
        parser.error(str(exc))

    from .pipeline import run_pipeline

    for index, spec in enumerate(specs):
        if len(specs) > 1 and not args.quiet:
            print("\n[%d/%d] prefix=%s method=%s"
                  % (index + 1, len(specs), spec["prefix"], spec["method"]),
                  flush=True)
        try:
            result = run_pipeline(**spec["pipeline"])
        except (ImportError, OSError, ValueError) as exc:
            parser.exit(1, "outsemble: error: %s\n" % exc)
        if not args.quiet:
            _print_table(result, top=getattr(args, "top", 0))

    if any(spec["html"] for spec in specs):
        from .report import build_report

        first = specs[0]
        if first["html_output"]:
            report_path = os.path.abspath(os.path.expanduser(
                first["html_output"]))
        elif len(specs) == 1:
            report_path = os.path.join(outdir, first["prefix"] + "_report.html")
        else:
            report_path = os.path.join(outdir, "outsemble_report.html")
        report_top = first["report_top"]
        if report_top is None:
            report_top = 200
        try:
            info = build_report(
                [outdir], report_path,
                title=first["report_title"], top=report_top)
        except (OSError, ValueError) as exc:
            parser.exit(1, "outsemble: report error: %s\n" % exc)
        if not args.quiet:
            print("report: %s (%d genes, %d columns, %d files)"
                  % (info["output"], info["genes"], info["columns"],
                     info["files"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
