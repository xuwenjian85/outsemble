#!/usr/bin/env python3
"""build_cohort_report.py -- event-level HTML report for one GTEx cohort.

Uses the standalone ``outsemble_report_fixed.py`` (global + within-sample
ranks) so every cohort report matches the ly111 report format.

  python build_cohort_report.py --outdir results/.../ADPSBQ \
      --output results/.../ADPSBQ/adpsbq_q129_report.html \
      --title "ADPSBQ (S=648, q=129) -- OUTRIDER / OUTSINGLE / AXO"
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys

DEFAULT_REPORT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "results", "2026-10-27_axo_bench", "outsemble_report_fixed.py")


def load_report_module(path):
    spec = importlib.util.spec_from_file_location("outsemble_report_fixed", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    try:
        import outsemble
        module.__version__ = outsemble.__version__
    except Exception:
        module.__version__ = "unknown"
    return module


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", required=True,
                    help="directory containing the cohort result files")
    ap.add_argument("--output", required=True, help="destination HTML path")
    ap.add_argument("--title", default=None, help="report title")
    ap.add_argument("--top", type=int, default=200,
                    help="initially rendered event rows (default: 200)")
    ap.add_argument("--report-script", default=DEFAULT_REPORT,
                    help="path to outsemble_report_fixed.py")
    args = ap.parse_args(argv)

    if not os.path.isfile(args.report_script):
        ap.error("report script not found: %s" % args.report_script)
    module = load_report_module(args.report_script)
    info = module.build_report([args.outdir], args.output,
                               title=args.title, top=args.top)
    print("report: %(output)s (%(events)d events, %(genes)d genes, "
          "%(columns)d columns)" % info)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
