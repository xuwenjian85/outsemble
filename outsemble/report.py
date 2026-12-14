"""Interactive, self-contained HTML report for outsemble result files.

The report scans one or more result directories, finds the primary score file
of every method/run (OUTRIDER ``padj``, OUTSINGLE ``p``, AXO ``score``), and
renders a single event-by-column table.  Each **row is one (sample, gene)
pair** -- the unit every method actually scores -- and each column is one
method in one run, so several parameter settings can be compared side by side
without a server or any external JavaScript dependency.

A pair enters the table when at least one method calls it significant.  Every
method then contributes its score for that same pair, so a row can be read
across columns and the agreement between methods is immediately visible.  The
``consensus`` column counts how many methods call the pair significant and
reports their mean rank.  When nothing passes any threshold the table is empty
but the report is still written, with one column per ``(run, method)``.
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

if __package__:
    from . import __version__
else:  # allow running the module as a standalone script
    __version__ = "unknown"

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

_METRIC_SIG_BASE = {
    "padj": "padj", "pvalue": "p", "zscore": "|z|",
    "p": "p", "z": "|z|", "axo": "score",
}
_SIG_OP_TEXT = {"lt": "<", "le": "<=", "abs_ge": ">="}


def _format_sig_label(metric, sig_op, threshold):
    """Rebuild the significance label from the current threshold."""
    base = _METRIC_SIG_BASE.get(metric, metric)
    return "%s%s%g" % (base, _SIG_OP_TEXT.get(sig_op, "?"), threshold)


def _parse_thresholds(spec):
    """Normalize a per-method (or per-metric) threshold override.

    Accepts a mapping (or iterable of pairs) whose key is a method name
    (``"outrider"``), a ``"method.metric"`` string or a ``(method, metric)``
    tuple, and whose value is a number.  Returns ``{(method, metric): float}``
    with ``metric=None`` for a method-wide override.
    """
    if not spec:
        return {}
    items = spec.items() if hasattr(spec, "items") else spec
    out = {}
    for key, value in items:
        try:
            value = float(value)
        except (TypeError, ValueError):
            raise ValueError(
                "threshold for %r is not a number: %r" % (key, value))
        if isinstance(key, (tuple, list)):
            if len(key) == 1:
                out[(str(key[0]).strip().lower(), None)] = value
            elif len(key) == 2:
                out[(str(key[0]).strip().lower(),
                     str(key[1]).strip().lower())] = value
            else:
                raise ValueError("bad threshold key: %r" % (key,))
            continue
        name = str(key).strip().lower()
        if "." in name:
            method, metric = name.split(".", 1)
            out[(method, metric)] = value
        else:
            out[(name, None)] = value
    return out


def _meta_with_thresholds(meta, method, metric, overrides):
    """Return ``meta`` carrying an overridden threshold, else ``meta`` as-is.

    The returned mapping is a copy, so the shared ``METRICS`` table is never
    modified.
    """
    value = overrides.get((method, metric))
    if value is None:
        value = overrides.get((method, None))
    if value is None:
        return meta
    meta = dict(meta)
    meta["threshold"] = value
    meta["sig_label"] = _format_sig_label(metric, meta["sig_op"], value)
    return meta


_RESULT_RE = re.compile(
    r"^(?P<prefix>.+)_(?P<method>outrider|outsingle|axo)"
    r"(?:_(?P<metric>padj|pvalue|zscore|normcounts|z|p))?"
    r"\.(?:tsv|txt|csv)(?:\.gz)?$",
    re.IGNORECASE,
)

# OUTSINGLE does not depend on the OUTRIDER encoding dimension ``q``, so a
# multi-q driver writes an identical copy under every q
# (``<name>_q22_outsingle_p``, ``<name>_q37_outsingle_p`` ...).  Collapsing the
# trailing ``_q<q>`` for OUTSINGLE keeps it to a single column and counts it
# once in the consensus, instead of once per q.
_Q_SUFFIX_RE = re.compile(r"_q\d+$")


def _column_prefix(item: Dict[str, Any]) -> str:
    """Prefix used as the grouping key of a result column."""
    if item["method"] == "outsingle":
        return _Q_SUFFIX_RE.sub("", item["prefix"])
    return item["prefix"]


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


def discover_results(paths: Sequence[str],
                     thresholds=None) -> List[Dict[str, Any]]:
    """Find the primary score file for every method/run under ``paths``.

    ``thresholds`` optionally overrides each method's significance rule; see
    :func:`_parse_thresholds` for the accepted forms.
    """
    overrides = _parse_thresholds(thresholds)
    parsed = []
    for path in _candidate_files(paths):
        item = _parse_result_file(path)
        if item is not None:
            item["meta"] = _meta_with_thresholds(
                item["meta"], item["method"], item["metric"], overrides)
            parsed.append(item)
    if not parsed:
        raise ValueError(
            "no outsemble result files found (expected *_[method]_[metric].tsv.gz)")

    # One column per prefix/method/directory.  Prefer padj over pvalue/zscore,
    # and p over z; this keeps the report to one ranking per method.  OUTSINGLE
    # is keyed on its q-collapsed prefix so the copies written per q merge into
    # a single column.
    grouped: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for item in parsed:
        key = (_column_prefix(item), item["method"],
               os.path.dirname(item["path"]))
        old = grouped.get(key)
        if old is None or item["meta"]["priority"] < old["meta"]["priority"]:
            grouped[key] = item

    groups = list(grouped.values())
    # Label every (prefix, directory) run once; all methods of that run share
    # the same label.  A suffix is only needed when one prefix occurs in
    # several directories.
    run_dirs = {}
    for group in groups:
        run_dirs.setdefault(_column_prefix(group), set()).add(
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
        group["run"] = labels[(_column_prefix(group),
                                os.path.dirname(group["path"]))]

    groups.sort(key=lambda g: (g["run"], METHOD_ORDER[g["method"]],
                               g["prefix"]))
    return groups


def _read_matrix(path: str):
    """Read a genes x samples TSV into ``(genes, samples, matrix)``."""
    df = pd.read_csv(path, sep="\t", index_col=0)
    if df.index.has_duplicates:
        dup = df.index[df.index.duplicated()][0]
        raise ValueError("duplicate gene id %r in %s" % (dup, path))
    arr = df.to_numpy(dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] == 0:
        raise ValueError("empty matrix in %s" % path)
    return [str(g) for g in df.index], [str(s) for s in df.columns], arr


def _sig_mask(arr: np.ndarray, meta: Dict[str, Any]) -> np.ndarray:
    """Boolean mask of cells that pass the method's significance rule."""
    if meta["sig_op"] == "lt":
        return arr < meta["threshold"]
    if meta["sig_op"] == "le":
        return arr <= meta["threshold"]
    return np.abs(arr) >= meta["threshold"]


def _rank_within(values: np.ndarray, direction: str) -> np.ndarray:
    """Ranks of a 1-D score vector, 1 = strongest outlier."""
    if values.size == 0:
        return np.empty(0, dtype=np.float64)
    key = values if direction == "asc" else -np.abs(values)
    return rankdata(key, method="average")


def _rank_within_sample(arr: np.ndarray, direction: str) -> np.ndarray:
    """Per-sample ranks of a genes x samples score matrix.

    Each column (sample) is ranked independently across *all* genes in that
    sample, so rank 1 is the strongest outlier of that sample.  The result has
    the same shape as ``arr`` and uses the same direction convention as
    :func:`_rank_within`.
    """
    if arr.size == 0:
        return np.empty(arr.shape, dtype=np.float64)
    key = arr if direction == "asc" else -np.abs(arr)
    return rankdata(key, axis=0, method="average")


def _none(value):
    return None if value is None or not np.isfinite(value) else float(value)


def _none_int(value):
    return None if value is None or not np.isfinite(value) else int(round(value))


def _build_event_table(groups, max_events=0):
    """Build one row per significant (sample, gene) pair.

    Pass 1 locates the significant cells of every method/run and collects the
    union of those (sample, gene) pairs -- the row set.  Pass 2 re-reads each
    file and gathers every method's score for those same pairs, so a row is
    directly comparable across columns.  Cells that no method flags keep their
    score but no rank.
    """
    event_index: Dict[Tuple[str, str], int] = {}
    events: List[Tuple[str, str]] = []
    scans = []
    for group in groups:
        genes, samples, arr = _read_matrix(group["path"])
        mask = _sig_mask(arr, group["meta"])
        rows, cols = np.nonzero(mask)
        local: Dict[Tuple[str, str], Tuple[float, float, float]] = {}
        if rows.size:
            values = arr[rows, cols]
            ranks = _rank_within(values, group["meta"]["direction"])
            sample_ranks = _rank_within_sample(arr, group["meta"]["direction"])
            for k in range(rows.size):
                row, col = int(rows[k]), int(cols[k])
                key = (genes[row], samples[col])
                local[key] = (float(values[k]), float(ranks[k]),
                              float(sample_ranks[row, col]))
                if key not in event_index:
                    event_index[key] = len(events)
                    events.append(key)
            del sample_ranks
        scans.append({"group": group, "local": local, "n_sig": int(rows.size)})
        del arr, mask

    n_events = len(events)

    # Stable output indices for genes and samples actually used by the events.
    gene_order: Dict[str, int] = {}
    gene_list: List[str] = []
    sample_order: Dict[str, int] = {}
    sample_list: List[str] = []
    for gene, sample in events:
        if gene not in gene_order:
            gene_order[gene] = len(gene_list)
            gene_list.append(gene)
        if sample not in sample_order:
            sample_order[sample] = len(sample_list)
            sample_list.append(sample)

    all_keys = list(event_index.items())  # [(key, row_index), ...]
    columns = []
    for index, scan in enumerate(scans):
        group = scan["group"]
        genes, samples, arr = _read_matrix(group["path"])
        gene_pos = {g: i for i, g in enumerate(genes)}
        sample_pos = {s: j for j, s in enumerate(samples)}

        row_pos = np.fromiter(
            (gene_pos.get(key[0], -1) for key, _ in all_keys),
            dtype=np.int64, count=n_events)
        col_pos = np.fromiter(
            (sample_pos.get(key[1], -1) for key, _ in all_keys),
            dtype=np.int64, count=n_events)
        present = (row_pos >= 0) & (col_pos >= 0)
        picked = np.full(n_events, np.nan, dtype=np.float64)
        if present.any():
            picked[present] = arr[row_pos[present], col_pos[present]]

        values = [_none(v) for v in picked.tolist()]
        ranks: List[float | None] = [None] * n_events
        sample_ranks: List[float | None] = [None] * n_events
        flags = [False] * n_events
        for key, row in all_keys:
            hit = scan["local"].get(key)
            if hit is not None:
                ranks[row] = hit[1]
                sample_ranks[row] = hit[2]
                flags[row] = True
                if np.isfinite(hit[0]):
                    values[row] = hit[0]

        columns.append({
            "id": "c%d" % index,
            "run": group["run"],
            "method": group["method"],
            "method_label": METHOD_LABEL[group["method"]],
            "metric": group["metric"],
            "label": "%s · %s" % (group["run"], METHOD_LABEL[group["method"]]),
            "direction": group["meta"]["direction"],
            "fmt": group["meta"]["fmt"],
            "sig_label": group["meta"]["sig_label"],
            "threshold": group["meta"]["threshold"],
            "file": group["path"],
            "n_events": scan["n_sig"],
            "max_rank": scan["n_sig"],
            "max_sample_rank": len(genes),
            "n_genes": len(genes),
            "n_samples": len(samples),
            "values": values,
            "ranks": ranks,
            "sample_ranks": sample_ranks,
            "flags": flags,
        })
        del arr

    # consensus: how many methods flag the pair, and their mean rank.
    n_columns = len(columns)
    n_flag = [0] * n_events
    rank_sum = [0.0] * n_events
    rank_cnt = [0] * n_events
    srank_sum = [0.0] * n_events
    srank_cnt = [0] * n_events
    for col in columns:
        ranks = col["ranks"]
        sample_ranks = col["sample_ranks"]
        for i in range(n_events):
            rank = ranks[i]
            if rank is not None:
                n_flag[i] += 1
                rank_sum[i] += rank
                rank_cnt[i] += 1
            srank = sample_ranks[i]
            if srank is not None:
                srank_sum[i] += srank
                srank_cnt[i] += 1
    mean_rank = [(rank_sum[i] / rank_cnt[i]) if rank_cnt[i] else None
                 for i in range(n_events)]
    mean_sample_rank = [(srank_sum[i] / srank_cnt[i]) if srank_cnt[i] else None
                        for i in range(n_events)]

    consensus = None
    if n_columns > 1:
        consensus = {
            "id": "consensus",
            "run": "all",
            "method": "consensus",
            "method_label": METHOD_LABEL["consensus"],
            "metric": "agreement",
            "label": "consensus · agreement",
            "fmt": "fixed1",
            "sig_label": "methods flagging the pair",
            "n_columns": n_columns,
            "n_flag": n_flag,
            "mean_rank": mean_rank,
            "mean_sample_rank": mean_sample_rank,
            "derived": True,
        }

    # Optional cap on the number of rows, strongest first (agreement, then
    # mean rank).  0 keeps every significant pair.
    keep = list(range(n_events))
    if max_events > 0 and n_events > max_events:
        order = sorted(
            range(n_events),
            key=lambda i: (-n_flag[i],
                           mean_rank[i] if mean_rank[i] is not None else np.inf,
                           i))
        keep = sorted(order[:max_events])
        events = [events[i] for i in keep]
        for col in columns:
            col["values"] = [col["values"][i] for i in keep]
            col["ranks"] = [col["ranks"][i] for i in keep]
            col["sample_ranks"] = [col["sample_ranks"][i] for i in keep]
            col["flags"] = [col["flags"][i] for i in keep]
        if consensus is not None:
            consensus["n_flag"] = [n_flag[i] for i in keep]
            consensus["mean_rank"] = [mean_rank[i] for i in keep]
            consensus["mean_sample_rank"] = [mean_sample_rank[i] for i in keep]
        n_events = len(keep)

    used_genes: Dict[str, int] = {}
    used_samples: Dict[str, int] = {}
    out_events = []
    for gene, sample in events:
        if gene not in used_genes:
            used_genes[gene] = len(used_genes)
        if sample not in used_samples:
            used_samples[sample] = len(used_samples)
        out_events.append({"g": used_genes[gene], "s": used_samples[sample]})

    genes_out = list(used_genes.keys())
    samples_out = list(used_samples.keys())
    return genes_out, samples_out, out_events, columns, consensus


def build_report(paths, output, title=None, top=200, max_events=0,
                 thresholds=None):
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
        Initially rendered number of event rows; ``0`` means all.
    max_events : int
        Upper bound on the number of significant pairs written into the page;
        ``0`` (default) keeps every pair flagged by at least one method.
    thresholds : mapping, optional
        Per-method significance threshold, overriding the built-in default.
        Keys are a method name (``"outrider"``, ``"outsingle"``, ``"axo"``),
        a ``"method.metric"`` string, or a ``(method, metric)`` tuple; values
        are numbers.  A method-wide key applies to that method's primary
        metric.  The signature label shown in the report is rebuilt to match.

    Returns
    -------
    dict with ``output``, ``events``, ``genes``, ``columns``, ``files`` and
    ``title``.
    """
    if isinstance(paths, (str, os.PathLike)):
        paths = [str(paths)]
    if int(top or 0) < 0:
        raise ValueError("top must be >= 0")
    if int(max_events or 0) < 0:
        raise ValueError("max_events must be >= 0")
    paths = [str(p) for p in paths]
    groups = discover_results(paths, thresholds=thresholds)
    genes, samples, events, columns, consensus = _build_event_table(
        groups, max_events=int(max_events or 0))
    title = title or "outsemble report"
    top = int(top or 0)
    files = [{
        "label": col["run"],
        "path": col["file"],
        "method": col["method"],
        "metric": col["metric"],
        "genes": 0,
        "samples": col["n_samples"],
        "events": col["n_events"],
    } for col in columns]
    meta = {
        "title": title,
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "outsemble_version": __version__,
        "n_events": len(events),
        "n_genes": len(genes),
        "n_samples": len(samples),
        "n_columns": len(columns) + (1 if consensus else 0),
        "n_files": len(files),
        "top": top,
    }
    data = {
        "meta": meta,
        "genes": genes,
        "samples": samples,
        "events": events,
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
        "events": len(events),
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
thead th[data-col] { cursor: pointer; min-width: 168px; }
thead th[data-col]:hover { background: #e2e8f0; }
thead th.sorted { box-shadow: inset 0 -3px 0 var(--accent); }
th.k1, td.k1 {
  position: sticky; left: 0; z-index: 8; background: var(--panel);
  width: 158px; min-width: 158px; max-width: 158px;
  overflow: hidden; text-overflow: ellipsis;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 12px;
}
th.k2, td.k2 {
  position: sticky; left: 158px; z-index: 8; background: var(--panel);
  width: 138px; min-width: 138px; max-width: 138px;
  overflow: hidden; text-overflow: ellipsis;
  box-shadow: 3px 0 0 -1px var(--line);
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 12px;
}
thead th.k1, thead th.k2 { z-index: 12; background: #f1f5f9; }
td.k1 { font-weight: 600; }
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
td.score { font-variant-numeric: tabular-nums; min-width: 168px; }
td.score.dim .val { color: var(--muted); font-weight: 400; }
.rank, .srank { font-size: 10px; margin-right: 5px; }
.rank { color: #64748b; }
.srank { color: #2563eb; }
.rank.soft, .srank.soft { color: #94a3b8; }
.rank.strong, .srank.strong { font-weight: 700; }
.val { font-weight: 600; }
.agree { font-weight: 700; }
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
    <input id="search" type="search" placeholder="Search gene or sample id…" autocomplete="off">
    <label>Show
      <select id="topsel">
        <option value="50">top 50 events</option>
        <option value="100">top 100 events</option>
        <option value="200">top 200 events</option>
        <option value="500">top 500 events</option>
        <option value="1000">top 1000 events</option>
        <option value="0">all events</option>
      </select>
    </label>
    <label title="Which rank drives sorting and cell shading">Rank
      <select id="rankmode">
        <option value="global">global (all significant cells)</option>
        <option value="sample">within-sample (all genes)</option>
      </select>
    </label>
    <button id="export">Export CSV</button>
    <button id="reset">Reset</button>
    <details class="columns"><summary>Columns</summary><div id="coltoggles"></div></details>
  </div>
  <div class="legend">
    <b>Lower rank = stronger outlier.</b> Each row is one significant
    (sample, gene) pair; each column is one method/run. A cell shows that
    method's score and, when the method flags the pair, two ranks:
    <span class="rank">#N</span> is the global rank among all significant cells
    of that column, and <span class="srank">s#N</span> is the within-sample
    rank among all genes of that sample. Click a column header to sort (by the
    selected rank mode); click a row for details. <b>consensus</b> counts how
    many methods flag the pair and gives their mean rank.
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
  var rankMode = "global";  // "global" or "sample"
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
  function geneOf(i) { return D.genes[D.events[i].g]; }
  function sampleOf(i) { return D.samples[D.events[i].s]; }
  function fmt(value, col) {
    if (value == null || !isFinite(value)) return "—";
    if (col.fmt === "sci") return value.toExponential(2);
    if (col.fmt === "fixed1") return value.toFixed(1);
    if (col.fmt === "fixed2") return value.toFixed(2);
    return value.toFixed(3);
  }
  function rankOf(col, i) {
    if (rankMode === "sample")
      return col.sample_ranks ? col.sample_ranks[i] : null;
    return col.ranks ? col.ranks[i] : null;
  }
  function rankMax(col) {
    return rankMode === "sample" ? (col.max_sample_rank || 1)
                                 : (col.max_rank || 1);
  }
  function cellStyle(col, rank) {
    if (rank == null) return "";
    var max = rankMax(col);
    var frac = max > 1 ? (rank - 1) / (max - 1) : 0;
    var alpha = 0.035 + 0.30 * (1 - frac);
    return "background:rgba(220,38,38," + alpha + ")";
  }
  function cellTitle(col, i) {
    var bits = [];
    if (col.ranks && col.ranks[i] != null)
      bits.push("global rank #" + col.ranks[i] + " of " + (col.max_rank || "?"));
    else bits.push("not significant");
    if (col.sample_ranks && col.sample_ranks[i] != null)
      bits.push("within-sample rank s#" + col.sample_ranks[i] + " of " +
                (col.max_sample_rank || "?"));
    bits.push(col.sig_label);
    if (col.file) bits.push(col.file);
    return bits.join(" · ");
  }
  function arrow(id) {
    return id === sortCol ? (sortDir > 0 ? " ↑" : " ↓") : "";
  }
  function renderHeader() {
    var html = '<th class="k1" data-col="gene">Gene' + arrow("gene") + '</th>' +
      '<th class="k2" data-col="sample">Sample' + arrow("sample") + '</th>';
    visibleCols().forEach(function (c) {
      if (c.derived) {
        var ds = c.id === sortCol ? " sorted" : "";
        html += '<th data-col="' + esc(c.id) + '" class="' + ds.trim() + '">' +
          '<div class="run" title="' + esc(c.run) + '">' + esc(c.run) + '</div>' +
          '<div class="method"><span class="badge consensus">' +
          esc(c.method_label) + '</span><span>' + esc(c.metric) + arrow(c.id) +
          '</span></div><div class="hint">' + esc(c.sig_label) + '</div></th>';
        return;
      }
      var sorted = c.id === sortCol ? " sorted" : "";
      html += '<th data-col="' + esc(c.id) + '" class="' + sorted.trim() + '">' +
        '<div class="run" title="' + esc(c.run) + '">' + esc(c.run) + '</div>' +
        '<div class="method"><span class="badge ' + esc(c.method) + '">' +
        esc(c.method_label) + '</span><span>' + esc(c.metric) + arrow(c.id) +
        '</span></div>' +
        '<div class="hint">' + esc(c.sig_label) + ' · ' + c.n_events +
        ' events</div></th>';
    });
    document.getElementById("head-row").innerHTML = html;
  }
  function sortIndices() {
    var idx = D.events.map(function (_, i) { return i; });
    if (query) {
      idx = idx.filter(function (i) {
        return geneOf(i).toLowerCase().indexOf(query) !== -1 ||
               sampleOf(i).toLowerCase().indexOf(query) !== -1;
      });
    }
    if (sortCol === "gene" || sortCol === "sample") {
      idx.sort(function (a, b) {
        var ka = sortCol === "gene" ? geneOf(a) : sampleOf(a);
        var kb = sortCol === "gene" ? geneOf(b) : sampleOf(b);
        if (ka === kb) return a - b;
        return (ka < kb ? -1 : 1) * sortDir;
      });
      return idx;
    }
    if (sortCol === "consensus") {
      var C = D.consensus;
      var mrs = rankMode === "sample" ? C.mean_sample_rank : C.mean_rank;
      idx.sort(function (a, b) {
        var fa = C.n_flag[a], fb = C.n_flag[b];
        if (fa !== fb) return (fb - fa) * sortDir;
        var ma = mrs ? mrs[a] : null, mb = mrs ? mrs[b] : null;
        ma = ma == null ? Infinity : ma;
        mb = mb == null ? Infinity : mb;
        if (ma !== mb) return (ma - mb) * sortDir;
        return a - b;
      });
      return idx;
    }
    var col = colById(sortCol);
    if (!col) return idx;
    idx.sort(function (a, b) {
      var ra = rankOf(col, a), rb = rankOf(col, b);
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
        if (c.derived) {
          var C = D.consensus;
          var mean = rankMode === "sample" ? C.mean_sample_rank : C.mean_rank;
          var mr = mean ? mean[i] : null;
          var label = C.n_flag[i] + "/" + C.n_columns;
          if (mr != null) label += " · " +
            (rankMode === "sample" ? "s#" : "#") +
            (Math.round(mr * 10) / 10);
          var shade = C.n_flag[i] / C.n_columns;
          var style = "background:rgba(37,99,235," + (0.05 + 0.18 * shade) + ")";
          return '<td class="score consensus" style="' + style + '" title="' +
            C.n_flag[i] + ' of ' + C.n_columns + ' methods flag this pair">' +
            '<span class="agree">' + esc(label) + '</span></td>';
        }
        var rank = c.ranks[i];
        var srank = c.sample_ranks ? c.sample_ranks[i] : null;
        var value = c.values[i], flag = c.flags[i];
        var cls = "score" + (flag ? "" : " dim");
        var body;
        if (flag) {
          var gcls = "rank" + (rankMode === "sample" ? " soft" : " strong");
          var scls = "srank" + (rankMode === "sample" ? " strong" : " soft");
          body = '<span class="' + gcls + '">#' + rank + '</span>' +
            (srank == null ? "" : '<span class="' + scls + '">s#' +
             srank + '</span>') +
            '<span class="val">' + esc(fmt(value, c)) + '</span>';
        } else {
          body = '<span class="val">' + esc(fmt(value, c)) + '</span>';
        }
        return '<td class="' + cls + '" style="' + cellStyle(c, rankOf(c, i)) +
          '" title="' + esc(cellTitle(c, i)) + '">' + body + '</td>';
      }).join("");
      var cls = "gene-row" + (selected === i ? " selected" : "");
      return '<tr class="' + cls + '" data-i="' + i + '">' +
        '<td class="k1" title="' + esc(geneOf(i)) + '">' + esc(geneOf(i)) + '</td>' +
        '<td class="k2" title="' + esc(sampleOf(i)) + '">' + esc(sampleOf(i)) + '</td>' +
        cells + '</tr>';
    }).join("");
    document.getElementById("tbody").innerHTML = html;
    var status = "showing " + shown.length + " of " + idx.length +
      " matching events";
    if (idx.length !== D.events.length)
      status += " (" + D.events.length + " total)";
    if (query) status += ' · filter: "' + query + '"';
    document.getElementById("status").textContent = status;
    if (selected != null) showDetail(selected);
  }
  function render() { renderHeader(); renderBody(); }
  function showDetail(i) {
    selected = i;
    var C = D.consensus;
    var rows = visibleCols().map(function (c) {
      if (c.derived) {
        var smr = C.mean_sample_rank ? C.mean_sample_rank[i] : null;
        return "<tr><td>all</td><td>CONSENSUS</td><td>agreement</td><td>" +
          (C.mean_rank[i] == null ? "—" :
           "#" + (Math.round(C.mean_rank[i] * 10) / 10)) + "</td><td>" +
          (smr == null ? "—" : "s#" + (Math.round(smr * 10) / 10)) +
          "</td><td>—</td><td>" +
          esc(C.n_flag[i] + "/" + C.n_columns) + "</td></tr>";
      }
      var flag = c.flags[i];
      return "<tr><td>" + esc(c.run) + "</td><td>" + esc(c.method_label) +
        "</td><td>" + esc(c.metric) + "</td><td>" +
        (c.ranks[i] == null ? "—" : "#" + c.ranks[i]) + "</td><td>" +
        (c.sample_ranks && c.sample_ranks[i] != null
          ? "s#" + c.sample_ranks[i] : "—") + "</td><td>" +
        esc(fmt(c.values[i], c)) + "</td><td>" +
        (flag ? "yes" : "no") + "</td></tr>";
    }).join("");
    var box = document.getElementById("detail");
    box.innerHTML = '<button class="close" id="close-detail">Close</button>' +
      "<h2>" + esc(geneOf(i)) + " · " + esc(sampleOf(i)) +
      "</h2><table><thead><tr>" +
      "<th>run</th><th>method</th><th>metric</th><th>global rank</th>" +
      "<th>within-sample rank</th><th>score</th><th>significant</th>" +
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
        " (" + esc(f.metric) + ", " + f.events + " significant events · " +
        f.samples + " samples) — <code>" + esc(f.path) + "</code></li>";
    }).join("");
  }
  function exportCsv() {
    var cols = visibleCols();
    var header = ["gene", "sample"];
    cols.forEach(function (c) {
      var base = c.run + " | " + c.method_label + " | " + c.metric;
      if (c.derived) {
        header.push(base + " | n_methods");
        header.push(base + " | mean_rank");
        header.push(base + " | mean_sample_rank");
        return;
      }
      header.push(base + " | score");
      header.push(base + " | rank");
      header.push(base + " | sample_rank");
      header.push(base + " | significant");
    });
    var lines = [header.map(csvCell).join(",")];
    sortIndices().forEach(function (i) {
      var C = D.consensus;
      var row = [geneOf(i), sampleOf(i)];
      cols.forEach(function (c) {
        if (c.derived) {
          row.push(C.n_flag[i]);
          row.push(C.mean_rank[i] == null ? "" : C.mean_rank[i]);
          row.push(C.mean_sample_rank && C.mean_sample_rank[i] != null
                   ? C.mean_sample_rank[i] : "");
          return;
        }
        row.push(c.values[i] == null ? "" : c.values[i]);
        row.push(c.ranks[i] == null ? "" : c.ranks[i]);
        row.push(c.sample_ranks && c.sample_ranks[i] != null
                 ? c.sample_ranks[i] : "");
        row.push(c.flags[i] ? "yes" : "no");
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
    D.meta.n_events.toLocaleString() + " significant events · " +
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
      opt.textContent = topN > 0 ? ("top " + topN + " events") : "all events";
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
  document.getElementById("rankmode").addEventListener("change", function (event) {
    rankMode = event.target.value;
    render();
  });
  document.getElementById("export").addEventListener("click", exportCsv);
  document.getElementById("reset").addEventListener("click", function () {
    query = ""; document.getElementById("search").value = "";
    topN = D.meta.top; document.getElementById("topsel").value = String(topN);
    rankMode = "global"; document.getElementById("rankmode").value = rankMode;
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


def _main(argv=None):
    """Command-line entry point: ``python report.py <dir> -o out.html``."""
    import argparse
    ap = argparse.ArgumentParser(
        description="Build a self-contained HTML report from outsemble results.")
    ap.add_argument("paths", nargs="+", help="result directories and/or files")
    ap.add_argument("-o", "--output", help="destination HTML path")
    ap.add_argument("--title", default=None, help="report title")
    ap.add_argument("--top", type=int, default=200,
                    help="initially rendered rows (0 = all)")
    ap.add_argument("--max-events", type=int, default=0,
                    help="cap the number of events written (0 = no cap)")
    ap.add_argument("-T", "--threshold", metavar="KEY=VALUE", action="append",
                    default=None,
                    help="per-method significance threshold, e.g. "
                         "-T outrider=0.01 -T axo=-3 (repeatable)")
    args = ap.parse_args(argv)

    thresholds = {}
    for item in (args.threshold or []):
        if "=" not in item:
            ap.error("--threshold expects KEY=VALUE, got %r" % (item,))
        key, value = item.split("=", 1)
        thresholds[key.strip()] = value.strip()

    out = args.output
    if not out:
        first = str(args.paths[0]).rstrip("/")
        out = (first if os.path.isfile(first)
               else os.path.join(first, "report.html"))
    info = build_report(args.paths, out, title=args.title or "outsemble report",
                        top=args.top, max_events=args.max_events,
                        thresholds=thresholds or None)
    print("report: %(output)s (%(genes)d genes, %(columns)d columns, "
          "%(files)d files)" % info)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())


__all__ = ["build_report", "discover_results"]
