"""YAML run configuration for :mod:`outsemble`.

A single file can hold the input/output paths, the method and the main
parameters of each stage::

    counts: counts.tsv
    outdir: results
    method: axo
    threads: 16
    outrider:
      q: 42
    outsingle:
      transpose: false
    axo:
      percent: 0.1
      n_neighbors: 20
    html: true
    report:
      output: results/report.html
      top: 200

Optional ``runs:`` entries make it possible to sweep parameters in one
invocation.  Each run is merged over the top-level defaults and gets its own
output prefix::

    runs:
      - name: q21
        outrider: {q: 21}
      - name: q42
        outrider: {q: 42}

Relative paths in the YAML are resolved relative to the YAML file, which makes
configs movable together with their data directory.
"""
from __future__ import annotations

import copy
import os
from typing import Any, Dict, List, Mapping

from .pipeline import METHODS, normalize_method

try:  # imported lazily by load_config, but declared in pyproject dependencies
    import yaml
except ImportError:  # pragma: no cover - exercised only in broken installs
    yaml = None


class ConfigError(ValueError):
    """Invalid or unusable YAML configuration."""


DEFAULTS: Dict[str, Any] = {
    "method": "axo",
    "prefix": None,
    "threads": 16,
    "html": False,
    "report": {
        "output": None,
        "top": 200,
        "title": None,
    },
    "outrider": {
        "q": None,
        "threads": None,
    },
    "outsingle": {
        "transpose": False,
    },
    "axo": {
        "percent": 0.1,
        "n_neighbors": 20,
        "seed": 0,
        "block": 32,
        "lof_block": 256,
        "replace_zeros": True,
    },
}

_TOP_KEYS = {
    "counts", "input", "counts_path", "outdir", "output_dir",
    "method", "prefix", "threads", "html", "report", "outrider",
    "outsingle", "axo", "runs",
}
_RUN_KEYS = {
    "name", "prefix", "method", "threads", "html", "outrider",
    "outsingle", "axo",
}
_SECTION_KEYS = {
    "outrider": {"q", "threads"},
    "outsingle": {"transpose"},
    "axo": {"percent", "n_neighbors", "seed", "block", "lof_block",
            "replace_zeros"},
}
_REPORT_KEYS = {"output", "top", "title"}


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]):
    out = copy.deepcopy(dict(base))
    for key, value in override.items():
        if (key in out and isinstance(out[key], Mapping)
                and isinstance(value, Mapping)):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _section(doc: Mapping[str, Any], name: str) -> Dict[str, Any]:
    value = doc.get(name, {})
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ConfigError("%s must be a mapping, got %r" % (name, value))
    unknown = sorted(set(value) - _SECTION_KEYS[name])
    if unknown:
        raise ConfigError("unknown %s key(s): %s"
                          % (name, ", ".join(unknown)))
    return dict(value)


def _one_alias(doc: Mapping[str, Any], names):
    present = [(name, doc[name]) for name in names if name in doc]
    if len(present) > 1:
        raise ConfigError("use only one of %s" % ", ".join(names))
    return present[0][1] if present else None


def _expect_bool(value, name):
    if value is None:
        return None
    if not isinstance(value, bool):
        raise ConfigError("%s must be true/false, got %r" % (name, value))
    return value


def _expect_int(value, name, minimum=1):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError("%s must be an integer, got %r" % (name, value))
    if value < minimum:
        raise ConfigError("%s must be >= %d, got %r"
                          % (name, minimum, value))
    return value


def _expect_number(value, name, low, high):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError("%s must be a number, got %r" % (name, value))
    value = float(value)
    if not (low < value <= high):
        raise ConfigError("%s must be in (%s, %s], got %r"
                          % (name, low, high, value))
    return value


def _expect_str(value, name):
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ConfigError("%s must be a non-empty string, got %r"
                          % (name, value))
    return value


def _resolve_path(value, base_dir):
    value = _expect_str(value, "path")
    if value is None:
        return None
    value = os.path.expanduser(value)
    if os.path.isabs(value):
        return os.path.normpath(value)
    return os.path.normpath(os.path.join(base_dir, value))


def _expect_method(value):
    try:
        return normalize_method(value)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc


def _normalise_section(name, values):
    out = dict(values)
    if name == "outrider":
        out["q"] = _expect_int(out.get("q"), "outrider.q", 1)
        out["threads"] = _expect_int(out.get("threads"),
                                     "outrider.threads", 1)
    elif name == "outsingle":
        out["transpose"] = _expect_bool(out.get("transpose"),
                                        "outsingle.transpose")
    elif name == "axo":
        out["percent"] = _expect_number(out.get("percent"),
                                        "axo.percent", 0.0, 100.0)
        out["n_neighbors"] = _expect_int(out.get("n_neighbors"),
                                         "axo.n_neighbors", 1)
        out["seed"] = _expect_int(out.get("seed"), "axo.seed", 0)
        out["block"] = _expect_int(out.get("block"), "axo.block", 1)
        out["lof_block"] = _expect_int(out.get("lof_block"),
                                       "axo.lof_block", 1)
        out["replace_zeros"] = _expect_bool(out.get("replace_zeros"),
                                           "axo.replace_zeros")
    return out


def _normalise_run(run, index):
    if not isinstance(run, Mapping):
        raise ConfigError("runs[%d] must be a mapping" % index)
    unknown = sorted(set(run) - _RUN_KEYS)
    if unknown:
        raise ConfigError("unknown runs[%d] key(s): %s"
                          % (index, ", ".join(unknown)))
    out = dict(run)
    out["name"] = _expect_str(out.get("name"), "runs[%d].name" % index)
    out["prefix"] = _expect_str(out.get("prefix"),
                                "runs[%d].prefix" % index)
    if "method" in out:
        out["method"] = _expect_method(out["method"])
    if "threads" in out:
        out["threads"] = _expect_int(out["threads"],
                                     "runs[%d].threads" % index, 1)
    if "html" in out:
        out["html"] = _expect_bool(out["html"],
                                   "runs[%d].html" % index)
    for section in ("outrider", "outsingle", "axo"):
        out[section] = _normalise_section(
            section, _section(out, section)) if section in out else {}
    return out


def load_config(path):
    """Read and validate a YAML config file.

    Returns a dict with all defaults filled in, except for ``counts`` and
    ``outdir`` which may be omitted when supplied on the command line.
    """
    if yaml is None:
        raise ConfigError("PyYAML is required for --config; install pyyaml")
    path = os.path.abspath(os.path.expanduser(str(path)))
    try:
        with open(path, "r", encoding="utf-8") as fh:
            doc = yaml.safe_load(fh)
    except OSError as exc:
        raise ConfigError("cannot read config %s: %s" % (path, exc)) from exc
    except Exception as exc:  # yaml.YAMLError
        raise ConfigError("invalid YAML in %s: %s" % (path, exc)) from exc
    if doc is None:
        doc = {}
    if not isinstance(doc, Mapping):
        raise ConfigError("top level of %s must be a mapping" % path)

    unknown = sorted(set(doc) - _TOP_KEYS)
    if unknown:
        raise ConfigError("unknown top-level key(s): %s"
                          % ", ".join(unknown))

    base_dir = os.path.dirname(path)
    counts = _one_alias(doc, ("counts", "input", "counts_path"))
    outdir = _one_alias(doc, ("outdir", "output_dir"))
    cfg = copy.deepcopy(DEFAULTS)

    if "method" in doc:
        cfg["method"] = _expect_method(doc["method"])
    if "prefix" in doc:
        cfg["prefix"] = _expect_str(doc["prefix"], "prefix")
    if "threads" in doc:
        cfg["threads"] = _expect_int(doc["threads"], "threads", 1)
    if "html" in doc:
        cfg["html"] = _expect_bool(doc["html"], "html")
    if "report" in doc:
        report = doc["report"]
        if report is None:
            report = {}
        if not isinstance(report, Mapping):
            raise ConfigError("report must be a mapping")
        unknown = sorted(set(report) - _REPORT_KEYS)
        if unknown:
            raise ConfigError("unknown report key(s): %s"
                              % ", ".join(unknown))
        cfg["report"] = _deep_merge(cfg["report"], dict(report))
    cfg["report"]["output"] = _resolve_path(
        cfg["report"].get("output"), base_dir)
    cfg["report"]["top"] = _expect_int(cfg["report"].get("top"),
                                       "report.top", 0)
    cfg["report"]["title"] = _expect_str(cfg["report"].get("title"),
                                         "report.title")

    for section in ("outrider", "outsingle", "axo"):
        merged = _deep_merge(cfg[section], _section(doc, section))
        cfg[section] = _normalise_section(section, merged)

    runs = doc.get("runs")
    if runs is None:
        runs = []
    if not isinstance(runs, list):
        raise ConfigError("runs must be a list")
    cfg["runs"] = [_normalise_run(run, i) for i, run in enumerate(runs)]

    cfg["counts"] = _resolve_path(counts, base_dir)
    cfg["outdir"] = _resolve_path(outdir, base_dir)
    return cfg


def effective_runs(cfg):
    """Expand a config into one effective mapping per run.

    A config without ``runs`` yields a single entry.  With ``runs`` each entry
    is the top-level config deep-merged with that run; ``name`` becomes its
    default prefix.  Private ``_run_*`` keys are used by the CLI.
    """
    cfg = copy.deepcopy(cfg)
    runs = cfg.pop("runs", []) or []
    base_prefix = cfg.get("prefix")
    if not runs:
        cfg["_run_index"] = 0
        cfg["_run_count"] = 1
        cfg["_run_prefix_explicit"] = base_prefix is not None
        return [cfg]

    out = []
    for index, run in enumerate(runs):
        eff = copy.deepcopy(cfg)
        for key in ("method", "prefix", "threads", "html"):
            if key in run and run[key] is not None:
                eff[key] = run[key]
        for section in ("outrider", "outsingle", "axo"):
            for key, value in run.get(section, {}).items():
                if value is not None:
                    eff[section][key] = value
        # A run-level thread override is the OUTRIDER thread count unless the
        # same run also set the more specific outrider.threads.
        if (run.get("threads") is not None
                and "threads" not in run.get("outrider", {})):
            eff["outrider"]["threads"] = run["threads"]
        explicit = run.get("prefix") is not None or run.get("name") is not None
        if run.get("name") and run.get("prefix") is None:
            eff["prefix"] = run["name"]
        eff["_run_index"] = index
        eff["_run_count"] = len(runs)
        eff["_run_prefix_explicit"] = explicit
        out.append(eff)
    return out


def default_config():
    """Return a standalone copy of the built-in defaults."""
    cfg = copy.deepcopy(DEFAULTS)
    cfg["counts"] = None
    cfg["outdir"] = None
    cfg["runs"] = []
    return cfg


__all__ = ["ConfigError", "DEFAULTS", "default_config", "effective_runs",
           "load_config", "METHODS"]
