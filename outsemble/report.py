"""Interactive, self-contained HTML report for outsemble result files.

The report scans one or more result directories, finds the primary score file
of every method/run (OUTRIDER ``padj``, OUTSINGLE ``p``, AXO ``score``), and
renders a single gene-by-column table.  Each column is one method in one run,
so several parameter settings can be compared side by side without a server
or any external JavaScript dependency.
"""
from __future__ import annotations

import html
import json
import os
import re
import time
from collections import Counter
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from . import __version__

METHOD_ORDER = {"outrider": 0, "outsingle": 1, "axo": 2}
METHOD_LABEL = {"outrider": "OUTRIDER", "outsingle": "OUTSINGLE",
                "axo": "AXO", "consensus": "CONSENSUS"}

# metric -> (priority, direction, display format, significance label)
METRICS: Dict[Tuple[str, str], Dict[str, Any]] = {
    ("outrider", "padj"): {
        "priority": 0, "direction": "asc", "fmt": "sci",
        "sig_label": "padj<0.05", "threshold": 0.05, "sig_op": "lt",
    },
    ("outrider", "pvalue"): {
        "priority": 1, "direction": "asc", "fmt": "sci",
        "sig_label": "p<0.05", "threshold": 0.05, "sig_op": "lt",
    },
    ("outrider", "zscore"): {
        "priority": 2, "direction": "desc_abs", "fmt": "fixed2",
        "sig_label": "|z|>=2", "threshold": 2.0, "sig_op": "abs_ge",
    },
    ("outsingle", "p"): {
        "priority": 0, "direction": "asc", "fmt": "sci",
        "sig_label": "p<0.01", "threshold": 0.01, "sig_op": "lt",
    },
    ("outsingle", "z"): {
        "priority": 1, "direction": "desc_abs", "fmt": "fixed2",
        "sig_label": "|z|>=2", "threshold": 2.0, "sig_op": "abs_ge",
    },
    ("axo", "axo"): {
        "priority": 0, "direction": "asc", "fmt": "fixed2",
        "sig_label": "score<=-2", "threshold": -2.0, "sig_op": "le",
    },
}

_RESULT_RE = re.compile(
    r"^(?P<prefix>.+)_(?P<method>outrider|outsingle|axo)"
    r"(?:_(?P<metric>padj|pvalue|zscore|normcounts|z|p))?"
    r"\.(?:tsv|txt|csv)(?:\.gz)?$",
    re.IGNORECASE,
)


def _candidate_files(paths: Sequence[str]) -> List[str]:
    found = []
    for raw in paths:
        path = os.path.abspath(os.path.expanduser(str(raw)))
        if os.path.isfile(path):
            found.append(path)
        elif os.path.isdir(path):
            for root, dirs, files in os.walk(path):
                dirs.sort()
                for name in sorted(files):
                    found.append(os.path.join(root, name))
        else:
            raise ValueError("not a file or directory: %s" % raw)
    # de-duplicate while keeping deterministic order
    return list(dict.fromkeys(found))


def _parse_result_file(path: str) -> Dict[str, Any] | None:
    match = _RESULT_RE.match(os.path.basename(path))
    if not match:
        return None
    method = match.group("method").lower()
    metric = (match.group("metric") or "").lower()
    if method == "axo":
        if metric not in ("", "axo"):
            return None
        metric = "axo"
    key = (method, metric)
    if key not in METRICS:
        return None
    return {
        "path": path,
        "prefix": match.group("prefix"),
        "method": method,
        "metric": metric,
        "meta": METRICS[key],
    }


def discover_results(paths: Sequence[str]) -> List[Dict[str, Any]]:
    """Find the primary score file for every method/run under ``paths``."""
    parsed = []
    for path in _candidate_files(paths):
        item = _parse_result_file(path)
        if item is not None:
            parsed.append(item)
    if not parsed:
        raise ValueError(
            "no outsemble result files found (expected *_[method]_[metric].tsv.gz)")

    # One column per prefix/method/directory.  Prefer padj over pvalue/zscore,
    # and p over z; this keeps the report to one ranking per method.
    grouped: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for item in parsed:
        key = (item["prefix"], item["method"], os.path.dirname(item["path"]))
        old = grouped.get(key)
        if old is None or item["meta"]["priority"] < old["meta"]["priority"]:
            grouped[key] = item

    groups = list(grouped.values())
    # Label every (prefix, directory) run once; all methods of that run share
    # the same label.  A suffix is only needed when one prefix occurs in
    # several directories.
    run_dirs = {}
    for group in groups:
        run_dirs.setdefault(group["prefix"], set()).add(
            os.path.dirname(group["path"]))
    labels = {}
    used = Counter()
    for prefix, dirs in run_dirs.items():
        for directory in sorted(dirs):
            label = prefix
            if len(dirs) > 1:
                parent = os.path.basename(directory) or "."
                label = "%s @ %s" % (prefix, parent)
            base = label
            used[base] += 1
            if used[base] > 1:
                label = "%s (%d)" % (base, used[base])
            labels[(prefix, directory)] = label
    for group in groups:
        group["run"] = labels[(group["prefix"],
                                os.path.dirname(group["path"]))]

    groups.sort(key=lambda g: (g["run"], METHOD_ORDER[g["method"]],
                               g["prefix"]))
    return groups


def _read_matrix(path: str):
    df = pd.read_csv(path, sep="\t", index_col=0)
    if df.index.has_duplicates:
        dup = df.index[df.index.duplicated()][0]
        raise ValueError("duplicate gene id %r in %s" % (dup, path))
    arr = df.to_numpy(dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] == 0:
        raise ValueError("empty matrix in %s" % path)
    return [str(g) for g in df.index], [str(s) for s in df.columns], arr


def _aggregate(arr, samples, meta):
    n_genes = arr.shape[0]
    direction = meta["direction"]
    score = np.abs(arr) if direction == "desc_abs" else arr
    if direction == "asc":
        score = np.where(np.isfinite(score), score, np.inf)
        best = np.argmin(score, axis=1)
    else:
        score = np.where(np.isfinite(score), score, -np.inf)
        best = np.argmax(score, axis=1)
    row = np.arange(n_genes)
    values = arr[row, best]
    valid = np.isfinite(score[row, best])
    values = np.where(valid, values, np.nan)
    best_samples = [samples[int(best[i])] if valid[i] else None
                    for i in range(n_genes)]

    if meta["sig_op"] == "lt":
        n_sig = np.sum(arr < meta["threshold"], axis=1)
    elif meta["sig_op"] == "le":
        n_sig = np.sum(arr <= meta["threshold"], axis=1)
    else:
        n_sig = np.sum(np.abs(arr) >= meta["threshold"], axis=1)

    ranks = np.full(n_genes, np.nan)
    ok = np.isfinite(values)
    if ok.any():
        key = values[ok] if direction == "asc" else -np.abs(values[ok])
        ranks[ok] = rankdata(key, method="average")
    return values, ranks, best_samples, n_sig


def _none(value):
    return None if value is None or not np.isfinite(value) else float(value)


def _none_int(value):
    return None if value is None or not np.isfinite(value) else int(round(value))


def _build_columns(groups):
    raw_columns = []
    for group in groups:
        genes, samples, arr = _read_matrix(group["path"])
        values, ranks, best_samples, n_sig = _aggregate(
            arr, samples, group["meta"])
        raw_columns.append({
            "run": group["run"],
            "method": group["method"],
            "metric": group["metric"],
            "meta": group["meta"],
            "file": group["path"],
            "genes": genes,
            "samples": samples,
            "values": values,
            "ranks": ranks,
            "best_samples": best_samples,
            "n_sig": n_sig,
        })

    # Union of genes in the order they first appear.  This keeps reports from
    # different runs comparable even if one run filtered a few genes.
    gene_index: Dict[str, int] = {}
    genes: List[str] = []
    for col in raw_columns:
        for gene in col["genes"]:
            if gene not in gene_index:
                gene_index[gene] = len(genes)
                genes.append(gene)
    n_genes = len(genes)

    columns = []
    for index, col in enumerate(raw_columns):
        values = [None] * n_genes
        ranks = [None] * n_genes
        best_samples = [None] * n_genes
        n_sig = [None] * n_genes
        for local, gene in enumerate(col["genes"]):
            global_index = gene_index[gene]
            values[global_index] = _none(col["values"][local])
            ranks[global_index] = _none_int(col["ranks"][local])
            best_samples[global_index] = col["best_samples"][local]
            n_sig[global_index] = int(col["n_sig"][local])
        finite_ranks = [r for r in ranks if r is not None]
        columns.append({
            "id": "c%d" % index,
            "run": col["run"],
            "method": col["method"],
            "method_label": METHOD_LABEL[col["method"]],
            "metric": col["metric"],
            "label": "%s · %s" % (col["run"], METHOD_LABEL[col["method"]]),
            "direction": col["meta"]["direction"],
            "fmt": col["meta"]["fmt"],
            "sig_label": col["meta"]["sig_label"],
            "threshold": col["meta"]["threshold"],
            "file": col["file"],
            "n_genes": len(finite_ranks),
            "n_samples": len(col["samples"]),
            "max_rank": int(round(max(finite_ranks))) if finite_ranks else 0,
            "values": values,
            "ranks": ranks,
            "samples": best_samples,
            "n_sig": n_sig,
        })

    consensus = None
    if len(columns) > 1:
        sums = np.zeros(n_genes, dtype=np.float64)
        counts = np.zeros(n_genes, dtype=np.int64)
        for col in columns:
            for i, rank in enumerate(col["ranks"]):
                if rank is not None:
                    sums[i] += rank
                    counts[i] += 1
        values = [float(sums[i] / counts[i]) if counts[i] else None
                  for i in range(n_genes)]
        ranks = [None] * n_genes
        ok = [i for i, value in enumerate(values) if value is not None]
        if ok:
            ranked = rankdata([values[i] for i in ok], method="average")
            for i, rank in zip(ok, ranked):
                ranks[i] = int(round(rank))
        finite_ranks = [r for r in ranks if r is not None]
        consensus = {
            "id": "consensus",
            "run": "all",
            "method": "consensus",
            "method_label": METHOD_LABEL["consensus"],
            "metric": "mean rank",
            "label": "consensus · mean rank",
            "direction": "asc",
            "fmt": "fixed1",
            "sig_label": "mean of available ranks",
            "threshold": None,
            "file": None,
            "n_genes": len(finite_ranks),
            "n_samples": 0,
            "max_rank": int(round(max(finite_ranks))) if finite_ranks else 0,
            "values": values,
            "ranks": ranks,
            "samples": [None] * n_genes,
            "n_sig": [None] * n_genes,
            "derived": True,
        }
    return genes, columns, consensus


def build_report(paths, output, title=None, top=200):
    """Build a self-contained interactive HTML report.

    Parameters
    ----------
    paths : str or sequence of str
        Result directories and/or individual result files.
    output : str
        Destination HTML path.
    title : str, optional
        Report title.
    top : int
        Initially rendered number of genes; ``0`` means all.

    Returns
    -------
    dict with ``output``, ``genes``, ``columns``, ``files`` and ``title``.
    """
    if isinstance(paths, (str, os.PathLike)):
        paths = [str(paths)]
    if int(top or 0) < 0:
        raise ValueError("top must be >= 0")
    paths = [str(p) for p in paths]
    groups = discover_results(paths)
    genes, columns, consensus = _build_columns(groups)
    if not genes:
        raise ValueError("no genes found in result files")
    title = title or "outsemble report"
    top = int(top or 0)
    files = [{
        "label": col["run"],
        "path": col["file"],
        "method": col["method"],
        "metric": col["metric"],
        "genes": col["n_genes"],
        "samples": col["n_samples"],
    } for col in columns]
    meta = {
        "title": title,
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "outsemble_version": __version__,
        "n_genes": len(genes),
        "n_columns": len(columns) + (1 if consensus else 0),
        "n_files": len(files),
        "top": top,
    }
    data = {
        "meta": meta,
        "genes": genes,
        "columns": columns,
        "consensus": consensus,
        "files": files,
    }
    payload = json.dumps(data, ensure_ascii=False,
                         separators=(",", ":")).replace("</", "<\\/")
    page = (_HTML_TEMPLATE
            .replace("__REPORT_TITLE__", html.escape(title))
            .replace("__REPORT_GENERATED__", html.escape(meta["generated"]))
            .replace("__REPORT_VERSION__", html.escape(__version__))
            .replace("__REPORT_DATA__", payload))
    output = os.path.abspath(os.path.expanduser(str(output)))
    parent = os.path.dirname(output)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(output, "w", encoding="utf-8") as fh:
        fh.write(page)
    return {
        "output": output,
        "genes": len(genes),
        "columns": meta["n_columns"],
        "files": len(files),
        "title": title,
    }


_HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__REPORT_TITLE__</title>
<style>
:root {
  --bg: #f8fafc; --panel: #ffffff; --ink: #0f172a; --muted: #64748b;
  --line: #e2e8f0; --accent: #2563eb; --shadow: 0 1px 3px rgba(15,23,42,.10);
}
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; }
body {
  background: var(--bg); color: var(--ink);
  font: 14px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto,
        "Helvetica Neue", Arial, "Noto Sans", sans-serif;
}
header {
  position: sticky; top: 0; z-index: 30; padding: 14px 20px 10px;
  background: rgba(255,255,255,.96); border-bottom: 1px solid var(--line);
  box-shadow: var(--shadow); backdrop-filter: blur(6px);
}
.title-row { display: flex; align-items: baseline; gap: 12px; flex-wrap: wrap; }
h1 { margin: 0; font-size: 20px; letter-spacing: -.01em; }
.meta { color: var(--muted); font-size: 12px; }
.sub { color: var(--muted); font-size: 12px; margin-top: 2px; }
.toolbar {
  display: flex; align-items: center; gap: 10px; flex-wrap: wrap;
  margin-top: 10px;
}
input[type=search], select, button {
  height: 32px; border: 1px solid var(--line); border-radius: 7px;
  background: var(--panel); color: var(--ink); padding: 0 10px; font: inherit;
}
input[type=search] { width: 240px; }
button { cursor: pointer; }
button:hover { border-color: #94a3b8; }
.columns { position: relative; }
.columns summary {
  cursor: pointer; list-style: none; padding: 6px 10px;
  border: 1px solid var(--line); border-radius: 7px; background: var(--panel);
  user-select: none;
}
.columns summary::-webkit-details-marker { display: none; }
#coltoggles {
  position: absolute; top: 38px; left: 0; z-index: 40; min-width: 320px;
  max-height: 55vh; overflow: auto; padding: 10px 12px;
  background: var(--panel); border: 1px solid var(--line);
  border-radius: 8px; box-shadow: 0 10px 30px rgba(15,23,42,.16);
}
#coltoggles label { display: flex; gap: 8px; align-items: center;
  padding: 4px 0; white-space: nowrap; }
.legend { color: var(--muted); font-size: 12px; margin-top: 8px; }
.legend b { color: var(--ink); font-weight: 600; }
main { padding: 14px 20px 32px; }
.table-wrap {
  max-height: calc(100vh - 245px); overflow: auto;
  background: var(--panel); border: 1px solid var(--line);
  border-radius: 9px; box-shadow: var(--shadow);
}
table { border-collapse: separate; border-spacing: 0; min-width: 100%; }
th, td {
  border-bottom: 1px solid var(--line); padding: 6px 9px;
  white-space: nowrap; text-align: left;
}
thead th {
  position: sticky; top: 0; z-index: 10; background: #f1f5f9;
  vertical-align: top; font-size: 11px; font-weight: 600;
  border-bottom: 1px solid #cbd5e1;
}
thead th[data-col] { cursor: pointer; min-width: 138px; }
thead th[data-col]:hover { background: #e2e8f0; }
thead th.sorted { box-shadow: inset 0 -3px 0 var(--accent); }
th.gene-head, td.gene {
  position: sticky; left: 0; z-index: 8; background: var(--panel);
  min-width: 170px; max-width: 300px; overflow: hidden; text-overflow: ellipsis;
}
thead th.gene-head { z-index: 12; background: #f1f5f9; }
td.gene { font-weight: 600; font-family: ui-monospace, SFMono-Regular,
  Menlo, Consolas, monospace; font-size: 12px; }
.run { color: var(--muted); font-size: 10px; font-weight: 500;
  margin-bottom: 3px; overflow: hidden; text-overflow: ellipsis; }
.method { display: flex; align-items: center; gap: 5px; }
.hint { color: var(--muted); font-size: 10px; font-weight: 400; margin-top: 3px; }
.badge {
  display: inline-block; padding: 1px 5px; border-radius: 4px;
  font-size: 9px; font-weight: 700; letter-spacing: .02em;
  background: #e2e8f0; color: #334155;
}
.badge.outrider { background: #fee2e2; color: #991b1b; }
.badge.outsingle { background: #dbeafe; color: #1e40af; }
.badge.axo { background: #ede9fe; color: #5b21b6; }
.badge.consensus { background: #e2e8f0; color: #334155; }
td.score { font-variant-numeric: tabular-nums; min-width: 138px; }
.rank { font-size: 10px; color: #64748b; margin-right: 6px; }
.val { font-weight: 600; }
tr.gene-row { cursor: pointer; }
tr.gene-row:hover td { filter: brightness(.985); }
tr.gene-row.selected td { box-shadow: inset 0 1px 0 var(--accent),
  inset 0 -1px 0 var(--accent); }
#status { color: var(--muted); font-size: 12px; margin: 8px 2px 0; }
#detail {
  margin-bottom: 12px; padding: 12px 14px; background: var(--panel);
  border: 1px solid var(--line); border-left: 3px solid var(--accent);
  border-radius: 8px; box-shadow: var(--shadow);
}
#detail h2 { margin: 0 0 8px; font-size: 15px; }
#detail table { min-width: 0; }
#detail th, #detail td { font-size: 12px; padding: 4px 10px 4px 0; }
#detail .close { float: right; margin-left: 12px; }
.files { margin-top: 18px; color: var(--muted); font-size: 12px; }
.files summary { cursor: pointer; }
.files ul { margin: 8px 0 0; padding-left: 20px; }
.files code { color: var(--ink); }
@media (max-width: 700px) {
  header { padding: 10px 12px 8px; }
  main { padding: 10px 12px 24px; }
  input[type=search] { width: 150px; }
  .table-wrap { max-height: calc(100vh - 300px); }
}
</style>
</head>
<body>
<header>
  <div class="title-row">
    <h1>__REPORT_TITLE__</h1>
    <span class="meta">generated __REPORT_GENERATED__ · outsemble __REPORT_VERSION__</span>
  </div>
  <div class="sub" id="subtitle"></div>
  <div class="toolbar">
    <input id="search" type="search" placeholder="Search gene id…" autocomplete="off">
    <label>Show
      <select id="topsel">
        <option value="50">top 50</option>
        <option value="100">top 100</option>
        <option value="200">top 200</option>
        <option value="500">top 500</option>
        <option value="1000">top 1000</option>
        <option value="0">all genes</option>
      </select>
    </label>
    <button id="export">Export CSV</button>
    <button id="reset">Reset</button>
    <details class="columns"><summary>Columns</summary><div id="coltoggles"></div></details>
  </div>
  <div class="legend">
    <b>Lower rank = stronger outlier.</b> Each column is one method/run; the
    cell shows its best gene-level score (most significant sample for padj/p,
    most negative for AXO). Click a column header to sort; click a row for
    details. <b>consensus</b> is the mean available rank.
  </div>
</header>
<main>
  <section id="detail" hidden></section>
  <div class="table-wrap">
    <table>
      <thead><tr id="head-row"></tr></thead>
      <tbody id="tbody"></tbody>
    </table>
  </div>
  <div id="status"></div>
  <details class="files">
    <summary>Input files</summary>
    <ul id="files"></ul>
  </details>
</main>
<script id="report-data" type="application/json">__REPORT_DATA__</script>
<script>
(function () {
  "use strict";
  var D = JSON.parse(document.getElementById("report-data").textContent);
  var ALL = D.columns.slice();
  if (D.consensus) ALL.push(D.consensus);
  var byId = {};
  ALL.forEach(function (c) { byId[c.id] = c; });
  var visible = {};
  ALL.forEach(function (c) { visible[c.id] = true; });
  var sortCol = D.consensus ? "consensus" : (D.columns.length ? D.columns[0].id : null);
  var sortDir = 1;
  var topN = D.meta.top;
  var query = "";
  var selected = null;
  var shownCount = 0;
  var togglesBound = false;

  function esc(value) {
    return String(value == null ? "" : value)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;")
      .replace(/>/g, "&gt;").replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }
  function visibleCols() {
    return ALL.filter(function (c) { return visible[c.id]; });
  }
  function colById(id) { return id && byId[id] ? byId[id] : null; }
  function fmt(value, col) {
    if (value == null || !isFinite(value)) return "—";
    if (col.fmt === "sci") {
      var e = value.toExponential(2);
      return e.replace("e", "e");
    }
    if (col.fmt === "fixed1") return value.toFixed(1);
    if (col.fmt === "fixed2") return value.toFixed(2);
    return value.toFixed(3);
  }
  function cellStyle(col, rank) {
    if (rank == null) return "";
    var max = col.max_rank || 1;
    var frac = max > 1 ? (rank - 1) / (max - 1) : 0;
    var alpha = 0.035 + 0.30 * (1 - frac);
    if (col.derived) return "background:rgba(100,116,139," + (alpha * 0.55) + ")";
    return "background:rgba(220,38,38," + alpha + ")";
  }
  function sampleTitle(col, i) {
    var bits = [];
    if (col.samples && col.samples[i] != null)
      bits.push("best sample: " + col.samples[i]);
    if (col.n_sig && col.n_sig[i] != null)
      bits.push(col.sig_label + ": " + col.n_sig[i] + " sample(s)");
    if (col.file) bits.push(col.file);
    return bits.join(" · ");
  }
  function renderHeader() {
    var html = '<th class="gene-head">Gene</th>';
    visibleCols().forEach(function (c) {
      var sorted = c.id === sortCol ? " sorted" : "";
      var arrow = c.id === sortCol ? (sortDir > 0 ? " ↑" : " ↓") : "";
      html += '<th data-col="' + esc(c.id) + '" class="' + sorted.trim() + '">' +
        '<div class="run" title="' + esc(c.run) + '">' + esc(c.run) + '</div>' +
        '<div class="method"><span class="badge ' + esc(c.method) + '">' +
        esc(c.method_label) + '</span><span>' + esc(c.metric) + arrow + '</span></div>' +
        '<div class="hint">' + esc(c.sig_label) + '</div></th>';
    });
    document.getElementById("head-row").innerHTML = html;
  }
  function sortIndices() {
    var idx = D.genes.map(function (_, i) { return i; });
    if (query) {
      idx = idx.filter(function (i) {
        return D.genes[i].toLowerCase().indexOf(query) !== -1;
      });
    }
    var col = colById(sortCol);
    if (!col) return idx;
    idx.sort(function (a, b) {
      var ra = col.ranks[a], rb = col.ranks[b];
      if (ra == null && rb == null) return a - b;
      if (ra == null) return 1;
      if (rb == null) return -1;
      return (ra - rb) * sortDir || a - b;
    });
    return idx;
  }
  function renderBody() {
    var idx = sortIndices();
    var shown = topN > 0 ? idx.slice(0, topN) : idx;
    shownCount = shown.length;
    var cols = visibleCols();
    var html = shown.map(function (i) {
      var cells = cols.map(function (c) {
        var rank = c.ranks[i], value = c.values[i];
        var title = sampleTitle(c, i);
        return '<td class="score" style="' + cellStyle(c, rank) + '" ' +
          'title="' + esc(title) + '">' +
          '<span class="rank">' + (rank == null ? "—" : "#" + rank) + '</span>' +
          '<span class="val">' + esc(fmt(value, c)) + '</span></td>';
      }).join("");
      var cls = "gene-row" + (selected === i ? " selected" : "");
      return '<tr class="' + cls + '" data-i="' + i + '"><td class="gene" ' +
        'title="' + esc(D.genes[i]) + '">' + esc(D.genes[i]) + '</td>' +
        cells + '</tr>';
    }).join("");
    document.getElementById("tbody").innerHTML = html;
    var status = "showing " + shown.length + " of " + idx.length + " matching genes";
    if (idx.length !== D.genes.length)
      status += " (" + D.genes.length + " total)";
    if (query) status += ' · filter: "' + query + '"';
    document.getElementById("status").textContent = status;
    if (selected != null) showDetail(selected);
  }
  function render() { renderHeader(); renderBody(); }
  function showDetail(i) {
    selected = i;
    var cols = visibleCols();
    var rows = cols.map(function (c) {
      var rank = c.ranks[i], value = c.values[i];
      return "<tr><td>" + esc(c.run) + "</td><td>" + esc(c.method_label) +
        "</td><td>" + esc(c.metric) + "</td><td>" +
        (rank == null ? "—" : "#" + rank) + "</td><td>" +
        esc(fmt(value, c)) + "</td><td>" +
        esc(c.samples[i] == null ? "—" : c.samples[i]) + "</td><td>" +
        (c.n_sig[i] == null ? "—" : c.n_sig[i]) + "</td></tr>";
    }).join("");
    var box = document.getElementById("detail");
    box.innerHTML = '<button class="close" id="close-detail">Close</button>' +
      "<h2>" + esc(D.genes[i]) + "</h2><table><thead><tr>" +
      "<th>run</th><th>method</th><th>metric</th><th>rank</th>" +
      "<th>best score</th><th>best sample</th><th>significant</th>" +
      "</tr></thead><tbody>" + rows + "</tbody></table>";
    box.hidden = false;
    document.getElementById("close-detail").onclick = function () {
      box.hidden = true; selected = null; renderBody();
    };
    Array.prototype.forEach.call(
      document.querySelectorAll("#tbody tr"), function (tr) {
        tr.classList.toggle("selected", Number(tr.dataset.i) === i);
      });
  }
  function initToggles() {
    var box = document.getElementById("coltoggles");
    box.innerHTML = ALL.map(function (c) {
      return '<label><input type="checkbox" data-col="' + esc(c.id) +
        '" checked> <span class="badge ' + esc(c.method) + '">' +
        esc(c.method_label) + '</span> ' + esc(c.run) + " · " +
        esc(c.metric) + "</label>";
    }).join("");
    if (!togglesBound) {
      togglesBound = true;
      box.addEventListener("change", function (event) {
        var input = event.target.closest("input[data-col]");
        if (!input) return;
        visible[input.dataset.col] = input.checked;
        if (!colById(sortCol) || !visible[sortCol]) {
          var first = visibleCols()[0];
          sortCol = first ? first.id : null;
        }
        render();
      });
    }
  }
  function initFiles() {
    var list = document.getElementById("files");
    list.innerHTML = D.files.map(function (f) {
      return "<li><b>" + esc(f.label) + "</b> · " + esc(f.method) +
        " (" + esc(f.metric) + ", " + f.genes + " genes × " +
        f.samples + " samples) — <code>" + esc(f.path) + "</code></li>";
    }).join("");
  }
  function exportCsv() {
    var cols = visibleCols();
    var header = ["gene"];
    cols.forEach(function (c) {
      header.push(c.run + " | " + c.method_label + " | " + c.metric + " | rank");
      header.push(c.run + " | " + c.method_label + " | " + c.metric + " | score");
      header.push(c.run + " | " + c.method_label + " | " + c.metric + " | sample");
    });
    var lines = [header.map(csvCell).join(",")];
    sortIndices().forEach(function (i) {
      var row = [D.genes[i]];
      cols.forEach(function (c) {
        row.push(c.ranks[i] == null ? "" : c.ranks[i]);
        row.push(c.values[i] == null ? "" : c.values[i]);
        row.push(c.samples[i] == null ? "" : c.samples[i]);
      });
      lines.push(row.map(csvCell).join(","));
    });
    var blob = new Blob([lines.join("\n") + "\n"], {type: "text/csv;charset=utf-8"});
    var a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "outsemble_report.csv";
    document.body.appendChild(a); a.click();
    setTimeout(function () { URL.revokeObjectURL(a.href); a.remove(); }, 0);
  }
  function csvCell(value) {
    var s = String(value == null ? "" : value);
    return /[",\n\r]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
  }

  document.getElementById("subtitle").textContent =
    D.meta.n_genes.toLocaleString() + " genes · " +
    D.meta.n_columns + " columns · " + D.meta.n_files + " result files";
  // `--top` may be any integer; add a matching option when it is not one of
  // the preset choices so the selector never renders blank.
  (function ensureTopOption() {
    var sel = document.getElementById("topsel");
    var exists = Array.prototype.some.call(sel.options, function (o) {
      return Number(o.value) === topN;
    });
    if (!exists) {
      var opt = document.createElement("option");
      opt.value = String(topN);
      opt.textContent = topN > 0 ? ("top " + topN) : "all genes";
      sel.appendChild(opt);
    }
    sel.value = String(topN);
  })();
  initToggles();
  initFiles();

  document.getElementById("head-row").addEventListener("click", function (event) {
    var th = event.target.closest("th[data-col]");
    if (!th) return;
    var id = th.dataset.col;
    if (sortCol === id) sortDir = -sortDir;
    else { sortCol = id; sortDir = 1; }
    render();
  });
  document.getElementById("tbody").addEventListener("click", function (event) {
    var tr = event.target.closest("tr[data-i]");
    if (tr) showDetail(Number(tr.dataset.i));
  });
  document.getElementById("search").addEventListener("input", function (event) {
    query = event.target.value.trim().toLowerCase();
    renderBody();
  });
  document.getElementById("topsel").addEventListener("change", function (event) {
    topN = Number(event.target.value);
    renderBody();
  });
  document.getElementById("export").addEventListener("click", exportCsv);
  document.getElementById("reset").addEventListener("click", function () {
    query = ""; document.getElementById("search").value = "";
    topN = D.meta.top; document.getElementById("topsel").value = String(topN);
    ALL.forEach(function (c) { visible[c.id] = true; });
    initToggles();
    sortCol = D.consensus ? "consensus" : (D.columns.length ? D.columns[0].id : null);
    sortDir = 1; selected = null;
    document.getElementById("detail").hidden = true;
    render();
  });

  render();
})();
</script>
</body>
</html>
"""


__all__ = ["build_report", "discover_results"]
