"""
rejection-sampler

A small package for validating rejection sampling setups and computing
the optimal rejection constant M.
"""

from rejection_sampler.core import PDF, find_optimal_M
from rejection_sampler.plotting import plot_check

__all__ = ["PDF", "find_optimal_M", "plot_check"]
