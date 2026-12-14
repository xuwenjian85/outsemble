#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_orig_summary.py -- write an extract_reps5_table.py-compatible summary.md
for the two original Python stages of the axolotl pipeline.

Kinds
-----
r_outsingle    reads <dir>/stage.json written by outsingle_stage.py
orig_axolotl   reads the GNU `time -v` log of run_mymethod.py

Usage:
    python make_orig_summary.py --kind r_outsingle --dir <d> --S 753 \
        --json <d>/stage.json
    python make_orig_summary.py --kind orig_axolotl --dir <d> --S 753 \
        --log <d>/run.log
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import time

# GNU time prints "... (h:mm:ss or m:ss): 3:43:35" -- parse from the END of
# the line, because the format hint itself contains colons.
HMS_RE = re.compile(r"(\d+):(\d{2}):(\d+(?:\.\d+)?)\s*$")
MS_RE = re.compile(r"(\d+):(\d+(?:\.\d+)?)\s*$")
RSS_RE = re.compile(r"Maximum resident set size \(kbytes\):\s*(\d+)")


def parse_time(text):
    line = next((ln for ln in text.splitlines()
                 if "Elapsed (wall clock)" in ln), "")
    m = HMS_RE.search(line)
    if m:
        h = int(m.group(1)) if m.group(1) else 0
        return h * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    m = MS_RE.search(line)
    if m:
        return int(m.group(1)) * 60 + float(m.group(2))
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kind", required=True,
                    choices=["r_outsingle", "orig_axolotl"])
    ap.add_argument("--dir", required=True)
    ap.add_argument("--S", type=int, required=True)
    ap.add_argument("--genes", type=int, default=8719)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--iter", type=int, default=8)
    ap.add_argument("--q", type=int, default=42)
    ap.add_argument("--json", default=None)
    ap.add_argument("--log", default=None)
    args = ap.parse_args(argv)

    if args.kind == "r_outsingle":
        with open(args.json) as fh:
            rec = json.load(fh)
        wall = rec["total_s"]
        peak = rec["peak_gib"]
        extra = {"steps": rec["steps"], "source": "outsingle_stage.py"}
    else:
        text = open(args.log, errors="replace").read()
        wall = parse_time(text)
        m = RSS_RE.search(text)
        peak = round(int(m.group(1)) / 1024.0 / 1024.0, 3) if m else None
        extra = {"source": "run_mymethod.py + /usr/bin/time -v"}

    cells = args.genes * args.S
    b_per_cell = (peak * 1024 * 1024 * 1024 / cells) if peak else None
    method = args.kind
    config = {
        "host": platform.node(),
        "outsemble": "original axolotl (python)",
        "python": "py3.12",
        "threads": args.threads,
        "lof_block": 0,
        "q": args.q,
        "iterations_requested": args.iter,
        "started": time.strftime("%Y-%m-%d %H:%M:%S",
                                 time.localtime(os.path.getmtime(
                                     args.json or args.log))),
        "counts_md5": "",
        "resampler": "bootstrap+Poisson (shared with outsemble)",
        "method": method,
    }
    config.update(extra)

    def num(v, nd=1):
        return "-" if v is None else ("%.*f" % (nd, v))

    if method == "r_outsingle":
        row = "| %d | %s | %d | %s | - | %s | - | %s | %s | - |" % (
            args.S, method, cells, num(wall), num(wall), num(peak, 2),
            num(b_per_cell, 0))
    else:
        row = "| %d | %s | %d | %s | - | - | %s | %s | %s | - |" % (
            args.S, method, cells, num(wall), num(wall), num(peak, 2),
            num(b_per_cell, 0))

    table = "\n".join([
        "| S | method | cells | wall s | outrider | outsingle | axo | peak GiB | B/cell | iters |",
        "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        row,
    ])
    out = os.path.join(args.dir, "summary.md")
    with open(out, "w") as fh:
        fh.write("# %s summary\n\n```json\n%s\n```\n\n%s\n"
                 % (method, json.dumps(config, indent=2, sort_keys=True),
                    table))
    print("[summary] S=%d %s wall=%s peak=%s -> %s"
          % (args.S, method, num(wall), num(peak, 2), out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
