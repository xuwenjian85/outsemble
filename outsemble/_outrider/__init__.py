"""Bundled OUTRIDER core (formerly outrider_lite), pybind11 kernels."""
from ._ol import (est_theta, fit_d_all, est_e, loss_ed)
from .outrider import (fit_outrider, compute_results, estimate_size_factors,
                       estimate_best_q, robust_mom_theta, read_counts)
from .outrider import main

__all__ = ['est_theta', 'fit_d_all', 'est_e', 'loss_ed', 'fit_outrider',
           'compute_results', 'estimate_size_factors', 'estimate_best_q',
           'robust_mom_theta', 'read_counts', 'main']
__version__ = '0.1.0'
