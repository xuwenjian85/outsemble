"""outsemble: unified OUTRIDER + OUTSINGLE + AXO pipeline in one Python process.

Pick a method explicitly:

* ``run_outrider``  -- NB autoencoder + p-values (bundled OUTRIDER core)
* ``run_outsingle`` -- SVD-based z-scores/p-values (numpy only)
* ``run_axo``       -- all three, then the AXO outlier score

or call ``run_pipeline(..., method="outrider" | "outsingle" | "axo")``.
The command line entry point is ``outsemble``.
"""
__version__ = "0.2.0"

from .axo import axo_scores
from .config import load_config
from .outsingle import outsingle_pvalues
from .pipeline import (METHODS, outrider_normcounts, run_axo, run_outrider,
                       run_outsingle, run_pipeline)
from .report import build_report

__all__ = [
    "METHODS",
    "axo_scores",
    "build_report",
    "load_config",
    "outsingle_pvalues",
    "outrider_normcounts",
    "run_axo",
    "run_outrider",
    "run_outsingle",
    "run_pipeline",
]
