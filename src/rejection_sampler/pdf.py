from collections.abc import Callable
from dataclasses import dataclass

import sympy as sp

from rejection_sampler.exceptions import PDFValidationError

PDF = Callable[[float], float] | sp.Expr
"""
Accepted PDF representation.

Can be either:
- a callable Python function f(x)
- a SymPy expression

See README for more examples.
"""


@dataclass(frozen=True, slots=True)
class _PDF:
    func: PDF
    support: tuple[float, float]
    is_symbolic: bool

    def __init__(self, pdf: PDF, support: tuple[float, float]):
        object.__setattr__(self, "func", pdf)
        object.__setattr__(self, "support", support)

        if isinstance(pdf, sp.Expr):
            object.__setattr__(self, "is_symbolic", True)

        elif callable(pdf):
            object.__setattr__(self, "is_symbolic", False)

        else:
            raise PDFValidationError(f"Invalid input type of {pdf}.")

    def as_callable(self, x: sp.Symbol) -> Callable[[float], float]:
        if self.is_symbolic:
            return sp.lambdify(x, self.func, modules=["scipy", "numpy"])
        return self.func

    def active_regions(self, domain: sp.Interval):
        # Folding also exposes joins in sums of piecewise PDFs and absolute values.
        expr = sp.piecewise_fold(self.func.rewrite(sp.Piecewise))
        if isinstance(expr, sp.Piecewise):
            return expr.as_expr_set_pairs(domain=domain)
        return [(expr, domain)]


def _resolve_symbol(target: _PDF, proposal: _PDF) -> sp.Symbol:
    x = None
    if target.is_symbolic:
        x = next(iter(target.func.free_symbols), None)
    if x is None and proposal.is_symbolic:
        x = next(iter(proposal.func.free_symbols), None)
    if x is None:
        x = sp.Symbol("x", real=True)
    return x
