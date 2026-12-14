"""Optimal hard-threshold rank selection (Gavish & Donoho).

Port of ``axolotl/outsingle/optht.py`` with two changes:

* the Marcenko-Pastur integral (which only depends on the matrix aspect ratio)
  is cached, and
* a matrix with no singular value above the cutoff returns rank 0 instead of
  raising ``ValueError: zero-size array to reduction``; callers clamp to >= 1.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import scipy.integrate as si


def _optimal_coef_sigma_known(beta):
    return np.sqrt(
        2 * (beta + 1)
        + (8 * beta) / (beta + 1 + np.sqrt(beta ** 2 + 14 * beta + 1))
    )


def _marpas(x, top, bottom, beta):
    if (top - x) * (x - bottom) > 0:
        return np.sqrt((top - x) * (x - bottom)) / (beta * x) / (2 * np.pi)
    return 0.0


@lru_cache(maxsize=None)
def _median_marcenko_pastur(beta):
    bottom = low = (1 - np.sqrt(beta)) ** 2
    top = high = (1 + np.sqrt(beta)) ** 2
    change = 1
    while change and (high - low) > 0.001:
        change = 0
        x = np.linspace(low, high, 10)
        y = np.empty_like(x)
        for i, xi in enumerate(x):
            yi, _ = si.quad(_marpas, a=xi, b=top, args=(top, bottom, beta))
            y[i] = 1 - yi
        if np.any(y < 0.5):
            low = np.max(x[y < 0.5])
            change = 1
        if np.any(y > 0.5):
            high = np.min(x[y > 0.5])
            change = 1
    return (high + low) / 2.0


@lru_cache(maxsize=None)
def _coef_sigma_unknown(beta):
    return _optimal_coef_sigma_known(beta) / np.sqrt(
        _median_marcenko_pastur(beta))


def optht_rank(shape, sv):
    """Return the optimal rank for a matrix of ``shape`` with singular values ``sv``."""
    m, n = min(shape), max(shape)
    beta = m / n
    cutoff = _coef_sigma_unknown(beta) * np.median(sv)
    above = np.where(np.asarray(sv) > cutoff)[0]
    if above.size == 0:
        return 0
    return int(above.max()) + 1
