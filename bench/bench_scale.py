#!/usr/bin/env python3
"""Scale benchmark on a real count matrix, resampled to N samples.

Track A of the "large cohort" study: take one real GTEx tissue matrix
(genes x 753 samples), resample it to 1k/2k/5k/10k columns, and measure wall
clock and peak RSS for ``outrider`` / ``outsingle`` / ``axo``.

Two modes
---------
driver (default)
    Spawns one child process per (size, method) configuration, so that
    ``ru_maxrss`` is measured for that configuration alone, and writes a
    JSON + Markdown summary.
child (``--one``)
    Runs a single configuration and prints one ``RESULT {...}`` line.

Resampling
----------
For every new column ``j``:

    d_j ~ Uniform{0 .. S0-1}          (donor column, with replacement)
    K_new[:, j] ~ Poisson(K_base[:, d_j])

This keeps each new column's within-sample gene co-expression and its
library size in expectation, and breaks exact duplicate columns.  It adds
Poisson shot noise on top of the observed counts, i.e. the new column is a
*technical* replicate of its donor, not an independent biological sample.
That is fine for a compute benchmark and is documented in the result README.

Peak RSS is ``resource.getrusage(RUSAGE_SELF).ru_maxrss`` (KiB on Linux).
Everything runs in memory: no intermediate TSV is written (``write=False``
equivalent), so the numbers are pure compute.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import time

import numpy as np


# --------------------------------------------------------------------------
# child: one configuration
# --------------------------------------------------------------------------

def _peak_rss_gib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0 / 1024.0


def _run_one(args):
    from outsemble.io import read_counts
    from outsemble.pipeline import _outrider_core, outrider_normcounts
    from outsemble.outsingle import outsingle_z, pvalues_from_z
    from outsemble.axo import axo_scores

    timings = {}
    t_all = time.perf_counter()

    t = time.perf_counter()
    base, genes, samples = read_counts(args.counts)
    timings["read"] = time.perf_counter() - t
    genes0, donors = base.shape

    t = time.perf_counter()
    if args.size == donors and not args.force_resample:
        K = base
        resampled = False
    else:
        rng = np.random.default_rng(args.seed)
        idx = rng.integers(0, donors, size=args.size)
        K = np.take(base, idx, axis=1)
        # Poisson jitter: mean-preserving, breaks exact duplicate columns.
        K = rng.poisson(K).astype(np.float64, copy=False)
        resampled = True
    timings["resample"] = time.perf_counter() - t

    genes_n, samples_n = K.shape
    q = args.q if args.q > 0 else max(2, samples_n // 3)

    fit = None
    padj = normcounts = outsingle_p = None
    res = z = axo_res = None
    if args.method in ("outrider", "axo"):
        od = _outrider_core()
        t = time.perf_counter()
        # iterations > 0 means "run exactly this many": convergence=0 disables
        # the early stop, so the count does not depend on the sample size.
        fit = od.fit_outrider(K, q=q, n_threads=args.threads,
                              iterations=args.iterations,
                              convergence=0.0 if args.iterations > 0 else 1e-5,
                              verbose=False)
        res = od.compute_results(K, fit)
        normcounts = outrider_normcounts(K, fit["normF"])
        padj = res["padj"]
        pvalue = res["pvalue"]
        timings["outrider"] = time.perf_counter() - t

    if args.method in ("outsingle", "axo"):
        t = time.perf_counter()
        z = outsingle_z(K)[0]
        outsingle_p = pvalues_from_z(z)
        timings["outsingle"] = time.perf_counter() - t

    if args.method == "axo":
        t = time.perf_counter()
        axo_res = axo_scores(pvalue, normcounts, outsingle_p,
                             window_percent=args.percent,
                             n_neighbors=args.n_neighbors,
                             seed=args.seed, block=args.devi_block,
                             lof_block=args.lof_block,
                             replace_zeros=True,
                             lof_engine=args.lof_engine)
        timings["axo"] = time.perf_counter() - t

    if args.write_dir:
        from outsemble.io import write_matrix
        os.makedirs(args.write_dir, exist_ok=True)
        labels = ["s%05d" % i for i in range(samples_n)]
        t = time.perf_counter()
        pairs = [("outrider_padj", padj),
                 ("outrider_pvalue", res["pvalue"] if res else None),
                 ("outrider_zscore", res["zscore"] if res else None),
                 ("outrider_normcounts", normcounts),
                 ("outsingle_z", z), ("outsingle_p", outsingle_p),
                 ("axo", None if axo_res is None else np.round(axo_res, 2))]
        for name, mat in pairs:
            if mat is None:
                continue
            write_matrix(os.path.join(args.write_dir,
                                      "%s.tsv.gz" % name), mat, genes, labels)
        timings["write"] = time.perf_counter() - t

    timings["total"] = time.perf_counter() - t_all
    cells = genes_n * samples_n
    report = {
        "size": args.size,
        "method": args.method,
        "genes": genes_n,
        "samples": samples_n,
        "cells": cells,
        "q": q,
        "threads": args.threads,
        "lof_block": args.lof_block,
        "devi_block": args.devi_block,
        "lof_engine": args.lof_engine,
        "percent": args.percent,
        "resampled": resampled,
        "seed": args.seed,
        "iterations_forced": args.iterations,
        "write_dir": args.write_dir,
        "iterations": (fit or {}).get("iterations"),
        "converged": (fit or {}).get("converged"),
        "timings_s": timings,
        "peak_rss_gib": round(_peak_rss_gib(), 3),
        "rss_per_cell_kb": round(_peak_rss_gib() * 1024 * 1024 / cells, 4),
    }
    print("RESULT " + json.dumps(report, sort_keys=True), flush=True)
    return 0


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------

def _fmt_table(rows):
    head = ("| S | method | cells | wall s | outrider | outsingle | axo | "
            "peak GiB | B/cell | iters |")
    sep = "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    out = [head, sep]
    for r in rows:
        t = r["timings_s"]
        out.append(
            "| %d | %s | %d | %.1f | %s | %s | %s | %.2f | %.0f | %s |"
            % (r["size"], r["method"], r["cells"], t["total"],
               _s(t.get("outrider")), _s(t.get("outsingle")), _s(t.get("axo")),
               r["peak_rss_gib"], r["rss_per_cell_kb"] * 1024,
               r.get("iterations") or "-"))
    return "\n".join(out)


def _s(v):
    return "-" if v is None else "%.1f" % v


def _run_driver(args):
    sizes = [int(s) for s in args.samples.split(",") if s.strip()]
    methods = [m for m in args.methods.split(",") if m.strip()]
    os.makedirs(args.outdir, exist_ok=True)
    logdir = os.path.join(args.outdir, "logs")
    os.makedirs(logdir, exist_ok=True)

    env = dict(os.environ)
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[k] = str(args.threads)

    manifest = {
        "host": platform.node(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "counts": os.path.abspath(args.counts),
        "counts_bytes": os.path.getsize(args.counts),
        "counts_md5": args.md5 or None,
        "threads": args.threads,
        "q": args.q,
        "lof_block": args.lof_block,
        "devi_block": args.devi_block,
        "percent": args.percent,
        "seed": args.seed,
        "iterations_forced": args.iterations,
        "resampler": "bootstrap+Poisson",
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    try:
        import outsemble
        manifest["outsemble"] = getattr(outsemble, "__version__", "?")
    except Exception:
        pass
    with open(os.path.join(args.outdir, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)

    results = []
    for size in sizes:
        for method in methods:
            tag = "S%d_%s_b%d" % (size, method, args.lof_block)
            logpath = os.path.join(logdir, tag + ".log")
            cmd = [sys.executable, os.path.abspath(__file__), "--one",
                   "--counts", os.path.abspath(args.counts),
                   "--size", str(size), "--method", method,
                   "--q", str(args.q), "--threads", str(args.threads),
                   "--lof-block", str(args.lof_block),
                   "--lof-engine", args.lof_engine,
                   "--devi-block", str(args.devi_block),
                   "--percent", str(args.percent),
                   "--iterations", str(args.iterations),
                   "--seed", str(args.seed)]
            if args.force_resample:
                cmd.append("--force-resample")
            t0 = time.time()
            with open(logpath, "w") as fh:
                fh.write("$ %s\n" % " ".join(cmd))
                fh.flush()
                proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT,
                                      env=env)
            elapsed = time.time() - t0
            row = None
            with open(logpath) as fh:
                for line in fh:
                    if line.startswith("RESULT "):
                        row = json.loads(line[len("RESULT "):])
            if proc.returncode != 0 or row is None:
                print("[FAIL] %s  rc=%d  %s (%.0f s)"
                      % (tag, proc.returncode, logpath, elapsed), flush=True)
                continue
            row["driver_elapsed_s"] = round(elapsed, 1)
            row["log"] = os.path.relpath(logpath, args.outdir)
            results.append(row)
            print("[ok] %-22s %7.1f s  %.2f GiB  %s"
                  % (tag, row["timings_s"]["total"], row["peak_rss_gib"],
                     ", ".join("%s=%.1f" % (k, v) for k, v in
                               row["timings_s"].items()
                               if k not in ("total", "read", "resample"))),
                  flush=True)

    out = {"manifest": manifest, "results": results}
    jpath = os.path.join(args.outdir, "bench_scale.json")
    with open(jpath, "w") as fh:
        json.dump(out, fh, indent=2, sort_keys=True)

    table = _fmt_table(results)
    with open(os.path.join(args.outdir, "summary.md"), "w") as fh:
        fh.write("# bench_scale summary\n\n")
        fh.write("```\n%s\n```\n\n" % json.dumps(manifest, indent=2,
                                                  sort_keys=True))
        fh.write(table + "\n")
    print("\n" + table, flush=True)
    print("\nwrote %s" % jpath, flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--counts", required=True)
    ap.add_argument("--samples", default="1000,2000,5000,10000",
                    help="comma separated sizes (driver mode)")
    ap.add_argument("--methods", default="outrider,axo")
    ap.add_argument("--q", type=int, default=42,
                    help="0 = library default (samples // 3)")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--lof-block", type=int, default=32)
    ap.add_argument("--lof-engine", choices=["brute", "tree"],
                    default="brute")
    ap.add_argument("--devi-block", type=int, default=32)
    ap.add_argument("--percent", type=float, default=0.1,
                    help="devi window in percent (0.1 = 0.1%%)")
    ap.add_argument("--n-neighbors", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261124)
    ap.add_argument("--iterations", type=int, default=8,
                    help="force this many OUTRIDER autoencoder iterations "
                         "(convergence check disabled; 0 = library default 15)")
    ap.add_argument("--outdir", default="bench_scale_out")
    ap.add_argument("--md5", default=None)
    ap.add_argument("--force-resample", action="store_true",
                    help="resample even when size == donor count")
    ap.add_argument("--write-dir", default=None,
                    help="also write the 7 output matrices here (write cost)")
    ap.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--size", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--method", default="axo", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    if args.one:
        return _run_one(args)
    return _run_driver(args)


if __name__ == "__main__":
    sys.exit(main())
