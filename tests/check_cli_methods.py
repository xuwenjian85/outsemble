#!/usr/bin/env python
"""Exercise the three `outsemble` methods and their output files on the toy set.

    OPENBLAS_NUM_THREADS=16 OMP_NUM_THREADS=16 \
    /home/xwj/data/work/pyenv311/bin/python tests/check_cli_methods.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COUNTS = os.environ.get(
    "OUTSEMBLE_TOY", "/home/xwj/data/work/axolotl/testdata/toy_small.tsv")

OUTRIDER_FILES = {
    "toy_outrider_padj.tsv.gz",
    "toy_outrider_pvalue.tsv.gz",
    "toy_outrider_zscore.tsv.gz",
    "toy_outrider_normcounts.tsv.gz",
}
OUTSINGLE_FILES = {"toy_outsingle_z.tsv.gz", "toy_outsingle_p.tsv.gz"}
AXO_FILES = {"toy_axo.tsv.gz"}


def outsemble(*args, check=True):
    cmd = [sys.executable, "-m", "outsemble", *args]
    env = os.environ.copy()
    env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if check and proc.returncode != 0:
        sys.stderr.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        raise SystemExit("command failed: %s" % " ".join(cmd))
    return proc


def read(path):
    return pd.read_csv(path, sep="\t", index_col=0)


def main():
    with tempfile.TemporaryDirectory(prefix="outsemble_cli_") as tmp:
        # info
        proc = outsemble("info")
        assert "OUTRIDER core" in proc.stdout, proc.stdout
        print("[info] ok")

        # outsingle only
        out = os.path.join(tmp, "outsingle")
        outsemble("outsingle", COUNTS, out, "--prefix", "toy", "--quiet")
        files = set(os.listdir(out))
        assert files == OUTSINGLE_FILES, (files, OUTSINGLE_FILES)
        p_os = read(os.path.join(out, "toy_outsingle_p.tsv.gz"))
        assert p_os.shape == (1000, 128), p_os.shape
        assert p_os.values.min() >= 0 and p_os.values.max() <= 1
        print("[outsingle] %d files, p in [%.3g, %.3g]"
              % (len(files), p_os.values.min(), p_os.values.max()))

        # outrider only
        out = os.path.join(tmp, "outrider")
        outsemble("outrider", COUNTS, out, "--prefix", "toy",
                  "-q", "42", "-t", "16", "--quiet")
        files = set(os.listdir(out))
        assert files == OUTRIDER_FILES, (files, OUTRIDER_FILES)
        padj = read(os.path.join(out, "toy_outrider_padj.tsv.gz"))
        assert padj.shape == (1000, 128), padj.shape
        assert padj.values.min() >= 0 and padj.values.max() <= 1
        print("[outrider] %d files, padj in [%.3g, %.3g]"
              % (len(files), padj.values.min(), padj.values.max()))

        # axo = all three
        out = os.path.join(tmp, "axo")
        outsemble("axo", COUNTS, out, "--prefix", "toy",
                  "-q", "42", "-t", "16", "--quiet")
        files = set(os.listdir(out))
        expected = OUTRIDER_FILES | OUTSINGLE_FILES | AXO_FILES
        assert files == expected, (files, expected)
        axo = read(os.path.join(out, "toy_axo.tsv.gz"))
        assert axo.shape == (1000, 128), axo.shape
        assert np.isfinite(axo.values).all()
        print("[axo] %d files, score in [%.3g, %.3g]"
              % (len(files), axo.values.min(), axo.values.max()))

        # report command consumes the existing multi-method outputs
        report = os.path.join(out, "report.html")
        outsemble("report", out, "-o", report, "--top", "20", "--quiet")
        html = open(report, encoding="utf-8").read()
        assert "OUTRIDER" in html and "OUTSINGLE" in html and "AXO" in html
        assert "toy" in html
        print("[report] %d bytes, all three methods present" % len(html))

        # run -m outsingle must match the subcommand exactly
        out2 = os.path.join(tmp, "run_outsingle")
        outsemble("run", COUNTS, out2, "--prefix", "toy", "-m", "outsingle",
                  "--quiet")
        p2 = read(os.path.join(out2, "toy_outsingle_p.tsv.gz"))
        assert np.array_equal(p_os.values, p2.values)
        print("[run -m outsingle] identical to subcommand")

        # bare shorthand defaults to axo and writes its files
        out4 = os.path.join(tmp, "shorthand")
        outsemble(COUNTS, out4, "--prefix", "toy", "-q", "42", "--quiet")
        assert "toy_axo.tsv.gz" in os.listdir(out4)
        print("[shorthand] outsemble counts outdir writes axo")

        # --no-write was removed
        proc = outsemble("axo", COUNTS, os.path.join(tmp, "x"), "--no-write",
                         check=False)
        assert proc.returncode != 0 and "--no-write" in proc.stderr
        print("[usage] --no-write rejected")

        # outdir is a required positional
        proc = outsemble("outsingle", COUNTS, check=False)
        assert proc.returncode != 0
        print("[usage] missing outdir rejected")

    print("all CLI method checks passed")


if __name__ == "__main__":
    main()
