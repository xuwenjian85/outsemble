#!/usr/bin/env python3
"""measure_gtex_stages.py -- fresh-process stage time / peak RSS for the four
GTEx S>600 cohorts, in the same style as stage_s753.json.

For every cohort: OUTRIDER, OUTSINGLE, and AXO (brute, the production engine;
optionally also the exact tree engine).  Each repetition runs in a fresh child
process so ``ru_maxrss`` and the stage timing are standalone.

  python bench/r/measure_gtex_stages.py \
      --outdir results/2026-12-03_gtex_s600/stage

Writes ``stage_s<S>.json`` per cohort and a long-form summary CSV.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd

COHORTS = [
    # name, genes, samples, q, prefix
    ("ADPSBQ", 13675, 648, 129, "adpsbq_q129"),
    ("ARTTBL", 12768, 653, 130, "arttbl_q130"),
    ("MSCLSK", 11831, 802, 160, "msclsk_q160"),
    ("SKINS", 13963, 695, 139, "skins_q139"),
]


def agg(values):
    a = np.asarray(values, dtype=float)
    return float(a.mean()), float(a.std(ddof=1)) if a.size > 1 else 0.0


def run_child(child, args, log):
    cmd = [sys.executable, child] + args
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.time() - t0
    if proc.returncode != 0:
        raise RuntimeError("child failed (%s):\n%s\n%s"
                           % (" ".join(cmd), proc.stdout, proc.stderr))
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        raise RuntimeError("child produced no output: %s" % " ".join(cmd))
    try:
        rec = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        raise RuntimeError("bad child output: %r" % lines[-1]) from exc
    log.write("    %-10s %8.2fs wall  %s\n"
              % (rec.get("stage", "?"), elapsed, lines[-1]))
    log.flush()
    return rec


def build_inputs(result_dir, prefix, npz_path, log):
    if os.path.isfile(npz_path):
        log.write("  reuse npz %s\n" % npz_path)
        return
    paths = {
        "padj": os.path.join(result_dir, prefix + "_outrider_padj.tsv.gz"),
        "norm": os.path.join(result_dir, prefix + "_outrider_normcounts.tsv.gz"),
        "osp": os.path.join(result_dir, prefix + "_outsingle_p.tsv.gz"),
    }
    mats = {}
    for key, path in paths.items():
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        df = pd.read_csv(path, sep="\t", index_col=0)
        mats[key] = df
        log.write("  load %-4s %s %s\n" % (key, df.shape, path))
    ref = mats["padj"]
    for key in ("norm", "osp"):
        if list(mats[key].index) != list(ref.index) or \
                list(mats[key].columns) != list(ref.columns):
            raise ValueError("%s labels differ from padj" % key)
    np.savez(npz_path,
             padj=mats["padj"].to_numpy(dtype=np.float64),
             norm=mats["norm"].to_numpy(dtype=np.float64),
             osp=mats["osp"].to_numpy(dtype=np.float64))
    log.write("  wrote %s (%.0f MB)\n"
              % (npz_path, os.path.getsize(npz_path) / 1e6))


def measure_stage(child, stage, count, reps, log, common, extra):
    seconds, peaks = [], []
    for i in range(reps):
        rec = run_child(child, common + extra, log)
        seconds.append(rec["seconds"])
        peaks.append(rec["peak_gib"])
        log.write("  rep %d/%d %s: %.3f s, %.3f GiB\n"
                  % (i + 1, reps, stage, rec["seconds"], rec["peak_gib"]))
        log.flush()
    sm, ss = agg(seconds)
    mm, ms = agg(peaks)
    return {
        "seconds": round(sm, 3), "sd_seconds": round(ss, 3),
        "peak_gib": round(mm, 3), "sd_peak": round(ms, 3),
        "reps": reps, "reps_s": [round(x, 3) for x in seconds],
        "reps_gib": [round(x, 3) for x in peaks],
    }


def main(argv=None):
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(
        here, "results", "2026-12-03_gtex_s600"))
    ap.add_argument("--counts-dir", default=os.path.join(
        here, "cts_copy", "gtex_processed"))
    ap.add_argument("--outdir", default=None,
                    help="default: <root>/stage")
    ap.add_argument("--child", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "measure_stage_one.py"))
    ap.add_argument("--cohorts", nargs="+", default=None,
                    help="subset of cohort names")
    ap.add_argument("--reps-outrider", type=int, default=3)
    ap.add_argument("--reps-outsingle", type=int, default=5)
    ap.add_argument("--reps-axo", type=int, default=3)
    ap.add_argument("--engines", nargs="+", default=["brute", "tree"],
                    choices=["brute", "tree"])
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--keep-inputs", action="store_true")
    args = ap.parse_args(argv)

    root = os.path.abspath(args.root)
    outdir = os.path.abspath(args.outdir or os.path.join(root, "stage"))
    inputs_dir = os.path.join(outdir, "inputs")
    os.makedirs(inputs_dir, exist_ok=True)
    log_path = os.path.join(outdir, "measure.log")
    log = open(log_path, "a", encoding="utf-8")
    log.write("\n=== measure start %s ===\n"
              % time.strftime("%Y-%m-%d %H:%M:%S"))
    log.flush()

    wanted = set(args.cohorts) if args.cohorts else None
    rows = []
    for name, genes, samples, q, prefix in COHORTS:
        if wanted and name not in wanted:
            continue
        result_dir = os.path.join(root, name)
        json_path = os.path.join(outdir, "stage_s%d.json" % samples)
        if os.path.isfile(json_path) and not args.force:
            log.write("skip %s (exists: %s)\n" % (name, json_path))
            continue

        counts = os.path.join(args.counts_dir,
                              "cts_%s_s%d_g%d.tsv.gz" % (name, samples, genes))
        if not os.path.isfile(counts):
            raise FileNotFoundError(counts)
        log.write("\n[%s] S=%d G=%d q=%d\n" % (name, samples, genes, q))
        log.flush()

        npz_path = os.path.join(inputs_dir, prefix + ".npz")
        if any(e == "brute" for e in args.engines) or \
                any(e == "tree" for e in args.engines):
            build_inputs(result_dir, prefix, npz_path, log)

        common = ["--counts", counts, "--q", str(q),
                  "--threads", str(args.threads)]
        data = {
            "note": ("Standalone outsemble stage measurements at S=%d (%s, "
                     "%d genes); fresh process per rep, times exclude input "
                     "I/O, peak RSS includes inputs. Times in seconds, memory "
                     "in GiB; mean +/- sample SD."
                     % (samples, name, genes)),
            "cohort": name,
            "genes": genes,
            "samples": samples,
            "q": q,
            "counts": counts,
            "threads": args.threads,
            "outrider": measure_stage(
                args.child, "outrider", counts, args.reps_outrider, log,
                common, ["--stage", "outrider"]),
            "outsingle": measure_stage(
                args.child, "outsingle", counts, args.reps_outsingle, log,
                common, ["--stage", "outsingle"]),
        }
        for engine in args.engines:
            key = "axo" if engine == "brute" else "axo_%s" % engine
            data[key] = measure_stage(
                args.child, "axo", counts, args.reps_axo, log,
                ["--inputs", npz_path, "--lof-block", "256"],
                ["--stage", "axo", "--lof-engine", engine])
            data[key]["lof_engine"] = engine

        with open(json_path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=1, ensure_ascii=False)
            fh.write("\n")
        log.write("  wrote %s\n" % json_path)
        log.flush()

        for stage in ("outrider", "outsingle", "axo", "axo_tree"):
            if stage not in data:
                continue
            s = data[stage]
            rows.append({
                "cohort": name, "S": samples, "genes": genes, "q": q,
                "stage": stage, "lof_engine": s.get("lof_engine", ""),
                "reps": s["reps"], "seconds": s["seconds"],
                "sd_seconds": s["sd_seconds"], "peak_gib": s["peak_gib"],
                "sd_peak": s["sd_peak"],
            })
        if not args.keep_inputs:
            os.remove(npz_path)

    if rows:
        csv_path = os.path.join(outdir, "stage_gtex_s600_summary.csv")
        write_header = not os.path.isfile(csv_path)
        with open(csv_path, "a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            if write_header:
                w.writeheader()
            w.writerows(rows)
        log.write("\nwrote %s\n" % csv_path)
    log.write("=== measure done %s ===\n"
              % time.strftime("%Y-%m-%d %H:%M:%S"))
    log.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
