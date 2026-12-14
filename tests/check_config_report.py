#!/usr/bin/env python
"""Checks for YAML configuration and the interactive HTML report.

Runs without the native OUTRIDER extension (only OUTSINGLE is executed), so it
works in a plain numpy/scipy/pandas/pyyaml environment::

    /path/to/python tests/check_config_report.py
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from outsemble.config import ConfigError, effective_runs, load_config
from outsemble.report import build_report, discover_results

PY = sys.executable
ENV = os.environ.copy()
ENV["PYTHONPATH"] = ROOT + (os.pathsep + ENV["PYTHONPATH"]
                            if ENV.get("PYTHONPATH") else "")


def cli(*args, check=True, cwd=None):
    proc = subprocess.run([PY, "-m", "outsemble"] + list(args),
                          cwd=cwd, env=ENV, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if check and proc.returncode != 0:
        sys.stderr.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        raise SystemExit("command failed: %s" % " ".join(args))
    return proc


def read_payload(path):
    text = open(path, encoding="utf-8").read()
    match = re.search(
        r'<script id="report-data" type="application/json">(.*?)</script>',
        text, re.S)
    assert match, "report JSON not found"
    return json.loads(match.group(1)), text


def write_matrix(path, genes, samples, values, fmt="%.6g"):
    pd.DataFrame(np.asarray(values, dtype=float), index=genes,
                 columns=samples).to_csv(path, sep="\t", float_format=fmt)


def check_config():
    with tempfile.TemporaryDirectory(prefix="outs_cfg_") as tmp:
        counts = os.path.join(tmp, "counts.tsv")
        rng = np.random.default_rng(1)
        genes = ["g%02d" % i for i in range(40)]
        samples = ["s%d" % i for i in range(8)]
        write_matrix(counts, genes, samples, rng.poisson(20, (40, 8)))
        cfg_path = os.path.join(tmp, "run.yaml")
        with open(cfg_path, "w", encoding="utf-8") as fh:
            fh.write(textwrap.dedent("""
                counts: counts.tsv
                outdir: out
                method: outsingle
                prefix: base
                threads: 8
                outsingle: {transpose: true}
                axo: {percent: 0.05, seed: 7}
                html: true
                report: {output: out/report.html, top: 5, title: config demo}
                runs:
                  - name: runA
                  - name: runB
            """))
        cfg = load_config(cfg_path)
        assert cfg["counts"] == counts, cfg["counts"]
        assert cfg["outdir"] == os.path.join(tmp, "out")
        assert cfg["axo"]["percent"] == 0.05
        assert cfg["axo"]["seed"] == 7
        assert cfg["report"]["top"] == 5
        runs = effective_runs(cfg)
        assert len(runs) == 2
        assert [r["_run_prefix_explicit"] for r in runs] == [True, True]
        print("[config] relative paths, sections and runs parsed")

        proc = cli("--config", "run.yaml", cwd=tmp)
        out = os.path.join(tmp, "out")
        files = set(os.listdir(out))
        for prefix in ("runA", "runB"):
            assert "%s_outsingle_z.tsv.gz" % prefix in files, files
            assert "%s_outsingle_p.tsv.gz" % prefix in files, files
            assert "%s_outsingle_t_z.tsv.gz" % prefix in files, files
        assert "report.html" in files, files
        payload, text = read_payload(os.path.join(out, "report.html"))
        assert len(payload["columns"]) == 2, payload["meta"]
        assert payload["consensus"] is not None
        assert "runA" in text and "runB" in text
        print("[config-cli] runs=%d, outputs + %d-column report"
              % (len(runs), payload["meta"]["n_columns"]))

        # A single-run config plus a CLI prefix override.
        cfg2 = os.path.join(tmp, "one.yaml")
        with open(cfg2, "w", encoding="utf-8") as fh:
            fh.write(textwrap.dedent("""
                counts: counts.tsv
                outdir: out2
                method: outsingle
                prefix: cfgbase
                html: false
            """))
        cli("outsingle", "--config", "one.yaml", "--prefix", "cliover",
            cwd=tmp)
        assert os.path.exists(
            os.path.join(tmp, "out2", "cliover_outsingle_p.tsv.gz"))
        print("[config-cli] CLI --prefix overrides config")

        # --prefix is ambiguous with multiple runs.
        proc = cli("--config", "run.yaml", "--prefix", "x", cwd=tmp,
                   check=False)
        assert proc.returncode != 0 and "multi-run" in proc.stderr
        print("[config-cli] --prefix rejected for multi-run config")

        # Unknown keys are errors, not silently ignored.
        bad = os.path.join(tmp, "bad.yaml")
        with open(bad, "w", encoding="utf-8") as fh:
            fh.write("counts: counts.tsv\noutdir: out\nmethod: nope\n")
        try:
            load_config(bad)
        except ConfigError as exc:
            assert "method" in str(exc)
        else:
            raise AssertionError("bad method accepted")
        print("[config] invalid values rejected")

        # A run-level thread value wins over top-level/section defaults,
        # unless the run also sets the more specific outrider.threads.
        cfg3 = os.path.join(tmp, "threads.yaml")
        with open(cfg3, "w", encoding="utf-8") as fh:
            fh.write(textwrap.dedent("""
                counts: counts.tsv
                outdir: out3
                outrider: {threads: 4}
                runs:
                  - name: broad
                    threads: 8
                  - name: specific
                    threads: 8
                    outrider: {threads: 2}
            """))
        runs3 = effective_runs(load_config(cfg3))
        assert runs3[0]["outrider"]["threads"] == 8, runs3[0]
        assert runs3[1]["outrider"]["threads"] == 2, runs3[1]
        print("[config] per-run threads precedence")

        # Bad CLI values fail before any pipeline work.
        for extra, needle in ((["run", "counts.tsv", "out3", "--threads", "0"],
                               "threads"),
                              (["outsingle", "counts.tsv", "out3", "--prefix",
                                "a/b"], "prefix"),
                              (["run", "counts.tsv", "out3", "--report-top",
                                "-1"], "report top")):
            proc = cli(*extra, cwd=tmp, check=False)
            assert proc.returncode != 0 and needle in proc.stderr, (
                extra, proc.returncode, proc.stderr)
        print("[config-cli] invalid CLI values rejected")


def check_report():
    with tempfile.TemporaryDirectory(prefix="outs_report_") as tmp:
        genes = ["geneA", "geneB", "geneC"]
        samples = ["s1", "s2"]
        # runA: padj preferred over pvalue for OUTRIDER.
        write_matrix(os.path.join(tmp, "runA_outrider_padj.tsv"),
                     genes, samples, [[0.01, 0.5], [0.2, 0.9], [0.9, 0.9]])
        write_matrix(os.path.join(tmp, "runA_outrider_pvalue.tsv"),
                     genes, samples, [[0.9, 0.9], [0.9, 0.9], [0.9, 0.9]])
        write_matrix(os.path.join(tmp, "runA_outsingle_p.tsv"),
                     genes, samples, [[0.5, 0.5], [0.02, 0.8], [0.001, 0.9]])
        write_matrix(os.path.join(tmp, "runA_axo.tsv"),
                     genes, samples, [[-10.0, -1.0], [-5.0, -2.0],
                                      [-1.0, -0.5]], fmt="%.2f")
        # runB intentionally lacks geneC: the report uses a gene union and
        # leaves missing cells empty rather than inventing a score.
        write_matrix(os.path.join(tmp, "runB_axo.tsv"),
                     genes[:2], samples, [[-2.0, -1.0], [-20.0, -3.0]],
                     fmt="%.2f")

        groups = discover_results([tmp])
        assert [g["method"] for g in groups] == [
            "outrider", "outsingle", "axo", "axo"], groups
        assert groups[0]["metric"] == "padj"
        print("[report] discovery picks padj and finds all runs")

        out = os.path.join(tmp, "report.html")
        info = build_report([tmp], out, title="synthetic", top=2)
        assert os.path.exists(out) and info["columns"] == 5
        payload, text = read_payload(out)
        assert payload["meta"]["title"] == "synthetic"
        assert payload["meta"]["n_columns"] == 5  # 4 files + consensus
        cols = payload["columns"]
        assert [c["run"] for c in cols] == ["runA", "runA", "runA", "runB"]
        assert [c["method"] for c in cols] == [
            "outrider", "outsingle", "axo", "axo"]
        assert payload["consensus"] is not None

        # One row per significant (sample, gene) pair, in discovery order:
        # (geneA,s1) from OUTRIDER, (geneC,s1) from OUTSINGLE, then the two
        # AXO pairs (geneB,s1) and (geneB,s2).
        assert payload["genes"] == ["geneA", "geneC", "geneB"]
        assert payload["samples"] == ["s1", "s2"]
        assert [(e["g"], e["s"]) for e in payload["events"]] == [
            (0, 0), (1, 0), (2, 0), (2, 1)]
        assert payload["meta"]["n_events"] == 4

        outrider = cols[0]
        assert outrider["metric"] == "padj"
        assert outrider["values"] == [0.01, 0.9, 0.2, 0.9]
        assert outrider["ranks"] == [1.0, None, None, None]
        assert outrider["flags"] == [True, False, False, False]
        outsingle = cols[1]
        assert outsingle["values"] == [0.5, 0.001, 0.02, 0.8]
        assert outsingle["ranks"] == [None, 1.0, None, None]
        axo_a = cols[2]
        assert axo_a["values"] == [-10.0, -1.0, -5.0, -2.0]
        assert axo_a["ranks"] == [1.0, None, 2.0, 3.0]
        assert axo_a["sample_ranks"] == [1.0, None, 2.0, 1.0]
        axo_b = cols[3]
        assert axo_b["values"] == [-2.0, None, -20.0, -3.0]
        assert axo_b["ranks"] == [3.0, None, 1.0, 2.0]
        # runB lacks geneC, so its cell at the OUTSINGLE event stays empty.
        assert axo_b["values"][1] is None
        consensus = payload["consensus"]
        assert consensus["n_flag"] == [3, 1, 2, 2]
        assert np.allclose(consensus["mean_rank"], [5.0 / 3, 1.0, 1.5, 2.5])
        print("[report] event rows, ranks, flags, gene union, consensus")

        assert "runA" in text and "OUTRIDER" in text and "consensus" in text
        assert "synthetic" in text
        # top=2 only limits the initial render; the payload keeps every event.
        assert payload["meta"]["top"] == 2
        assert payload["meta"]["n_events"] == 4
        assert len(payload["genes"]) == 3
        print("[report] self-contained HTML contains labels and full data")

        # A run with no significant cell still writes a report (with columns)
        # instead of failing the analysis that asked for --html.
        empty_dir = os.path.join(tmp, "empty")
        os.makedirs(empty_dir)
        write_matrix(os.path.join(empty_dir, "clean_outsingle_p.tsv"),
                     genes, samples, [[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]])
        empty_out = os.path.join(tmp, "empty.html")
        empty_info = build_report([empty_dir], empty_out)
        assert empty_info["events"] == 0 and empty_info["columns"] == 1
        empty_payload, _ = read_payload(empty_out)
        assert empty_payload["meta"]["n_events"] == 0
        assert [c["method"] for c in empty_payload["columns"]] == ["outsingle"]
        print("[report] empty report still lists columns")

        try:
            build_report([os.path.join(tmp, "nope")], out)
        except ValueError as exc:
            assert "not a file or directory" in str(exc)
        else:
            raise AssertionError("missing path accepted")
        print("[report] missing path rejected")


def main():
    check_config()
    check_report()
    print("all config/report checks passed")


if __name__ == "__main__":
    main()
