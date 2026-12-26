"""
rejection-sampler

A small package for validating rejection sampling setups and computing
the optimal rejection constant M.
"""

from rejection_sampler.core import PDF, find_optimal_M

__all__ = ["PDF", "find_optimal_M"]
