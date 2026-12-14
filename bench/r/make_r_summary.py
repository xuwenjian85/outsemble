#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""make_r_summary.py -- turn one R run directory into an extract-compatible
``summary.md`` plus ``bench_r.json``.

The markdown layout is the same one ``bench/bench_scale.py`` writes, so
``results/extract_reps5_table.py`` can read R and outsemble runs together
(R rows carry method ``r_outrider`` and are drawn as the reference star).

Usage
-----
    python make_r_summary.py --dir <rundir> --S 5000 --genes 8719 \
        --threads 16 --iter 8 --q 42
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import time
from datetime import datetime

TS_RE = re.compile(r"([A-Z][a-z]{2} [A-Z][a-z]{2} +\d+ \d{2}:\d{2}:\d{2} \d{4})")
ITER_RE = re.compile(r"Iteration:\s*(\d+)\s+loss:\s*([0-9.eE+-]+)")
FINAL_RE = re.compile(r"(\d+)\s+Final nb-AE loss")
END_HMS_RE = re.compile(r"(\d+):(\d{2}):(\d{2}(?:\.\d+)?)\s*$")
END_MS_RE = re.compile(r"(\d+):(\d{2}(?:\.\d+)?)\s*$")


def parse_time(text):
    """Parse the value printed by GNU time, which is NOT parenthesised:
    ``...: 3:43:35`` or ``...: 19:26.41``."""
    line = text.strip()
    m = END_HMS_RE.search(line)
    if m:  # h:mm:ss
        return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    m = END_MS_RE.search(line)
    if m:  # m:ss
        return int(m.group(1)) * 60 + float(m.group(2))
    return None


def read_log(path):
    with open(path, errors="replace") as fh:
        return fh.read()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--S", type=int, required=True)
    ap.add_argument("--genes", type=int, default=8719)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--iter", type=int, default=8)
    ap.add_argument("--q", type=int, default=42)
    ap.add_argument("--conv", default="0",
                    help="convergence passed to OUTRIDER (0 = exact iterations)")
    ap.add_argument("--method", default="r_outrider")
    args = ap.parse_args(argv)

    log_path = os.path.join(args.dir, "r_outrider.log")
    text = read_log(log_path)

    wall = None
    for line in text.splitlines():
        if "Elapsed (wall clock)" in line:
            wall = parse_time(line)
            break
    peak_kb = None
    for line in text.splitlines():
        if "Maximum resident set size" in line:
            peak_kb = int(line.split(":")[-1].strip())
            break

    iters = [int(m.group(1)) for m in ITER_RE.finditer(text)]
    n_iter = max(iters) if iters else None
    final = FINAL_RE.search(text)
    if final:
        n_iter = int(final.group(1))

    q_used = None
    m = re.search(r"Using estimated q with:\s*(\d+)", text)
    if m:
        q_used = int(m.group(1))
    m = re.search(r"Optimal encoding dimension:\s*(\d+)", text)
    if q_used is None and m:
        q_used = int(m.group(1))
    if args.q > 0:
        q_used = args.q

    fit_s = None
    m = re.search(r"# FIT_SECONDS ([0-9.]+)", text)
    if m:
        fit_s = float(m.group(1))

    # per-iteration timestamps (for the progress table)
    progress = []
    last = None
    for line in text.splitlines():
        ts = TS_RE.search(line)
        if not ts:
            continue
        try:
            t = datetime.strptime(" ".join(ts.group(1).split()), "%a %b %d %H:%M:%S %Y")
        except ValueError:
            continue
        kind = "init"
        it = ITER_RE.search(line)
        if it:
            kind = "iter%s" % it.group(1)
        elif FINAL_RE.search(line):
            kind = "final"
        delta = (t - last).total_seconds() if last else 0.0
        progress.append({"at": t.strftime("%F %T"), "event": kind,
                         "delta_s": round(delta, 1)})
        last = t

    cells = args.genes * args.S
    peak_gib = (peak_kb / 1024.0 / 1024.0) if peak_kb else None
    record = {
        "size": args.S,
        "method": args.method,
        "genes": args.genes,
        "samples": args.S,
        "cells": cells,
        "threads": args.threads,
        "lof_block": 0,
        "q": q_used,
        "q_requested": args.q,
        "iterations_requested": args.iter,
        "convergence": args.conv,
        "iterations": n_iter,
        "timings_s": {
            "total": wall,
            "outrider": fit_s,
            "write": None,
        },
        "peak_rss_gib": round(peak_gib, 3) if peak_gib else None,
        "rss_per_cell_kb": round(peak_gib * 1024 * 1024 / cells, 4) if peak_gib else None,
        "progress": progress,
        "host": platform.node(),
        "dir": os.path.abspath(args.dir),
        "log": log_path,
    }
    with open(os.path.join(args.dir, "bench_r.json"), "w") as fh:
        json.dump(record, fh, indent=2, sort_keys=True)

    config = {
        "host": platform.node(),
        "outsemble": "R %s / OUTRIDER %s" % (
            re.search(r"# R (\S+)", text).group(1) if re.search(r"# R (\S+)", text) else "?",
            re.search(r"OUTRIDER (\S+)", text).group(1)
            if re.search(r"OUTRIDER (\S+)", text) else "?"),
        "python": "-",
        "threads": args.threads,
        "lof_block": 0,
        "q": q_used,
        "iterations_requested": args.iter,
        "convergence": args.conv,
        "started": time.strftime("%Y-%m-%d %H:%M:%S",
                                 time.localtime(os.path.getmtime(log_path))),
        "counts_md5": "",
        "resampler": "bootstrap+Poisson (shared with outsemble)",
    }
    def num(v, nd=1):
        return "-" if v is None else ("%.*f" % (nd, v))
    table = "\n".join([
        "| S | method | cells | wall s | outrider | outsingle | axo | peak GiB | B/cell | iters |",
        "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        "| %d | %s | %d | %s | %s | - | - | %s | %s | %s |" % (
            args.S, args.method, cells, num(wall), num(fit_s),
            num(peak_gib, 2),
            num(record["rss_per_cell_kb"] * 1024 if record["rss_per_cell_kb"] else None, 0),
            n_iter if n_iter else "-"),
    ])
    with open(os.path.join(args.dir, "summary.md"), "w") as fh:
        fh.write("# r_outrider summary\n\n```json\n%s\n```\n\n%s\n"
                 % (json.dumps(config, indent=2, sort_keys=True), table))
    print("[summary] S=%d wall=%s fit=%s peak=%s iters=%s q=%s -> %s"
          % (args.S, num(wall), num(fit_s), num(peak_gib, 2), n_iter, q_used,
             args.dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
