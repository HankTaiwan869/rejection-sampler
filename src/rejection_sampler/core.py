import warnings
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import sympy as sp
from scipy import integrate, optimize

from rejection_sampler.exceptions import (
    BoundsNotProvidedError,
    PDFValidationError,
    ScipyFailedError,
    SympyFailedError,
)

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


def find_optimal_M(
    target_pdf: PDF,
    target_support: tuple[float, float],
    proposal_pdf: PDF,
    proposal_support: tuple[float, float],
    error: float = 1e-6,
    bounds: None | tuple[float, float] = None,
) -> float:
    """
    Validate a rejection-sampling setup and compute the optimal rejection
    constant ``M`` such that

        target_pdf(x) <= M * proposal_pdf(x)

    for all ``x`` in the target support.

    Both symbolic (`sympy.Expr`) and numerical (`Callable`) probability
    density functions are supported. The function first validates the target
    and proposal distributions, then attempts to compute the supremum of the
    density ratio

        target_pdf(x) / proposal_pdf(x)

    using symbolic optimization via SymPy. If symbolic methods fail, numerical
    optimization via SciPy is used as a fallback.

    Parameters
    ----------
    target_pdf : PDF
        Target probability density function. May be either:
        - a callable ``f(x) -> float``
        - a symbolic ``sympy.Expr``

    target_support : tuple[float, float]
        Support interval of the target PDF.
        Use ``float("inf")`` or ``-float("inf")`` for infinite bounds.

    proposal_pdf : PDF
        Proposal probability density function used for rejection sampling.

    proposal_support : tuple[float, float]
        Support interval of the proposal PDF.

    error : float, default=1e-6
        Numerical tolerance used when checking:
        - PDF non-negativity
        - normalization
        - floating-point comparisons

    bounds : tuple[float, float] | None, default=None
        Numerical search intervals for pdfs with infinite support.
        Provide a sufficiently large bound to prevent finding local optima.
        A larger bound could help with unexpected result.

    Returns
    -------
    float
        The optimal rejection constant ``M``.

    Examples
    --------
    Sympy example:

    >>> x = sp.Symbol("x", real=True)
    >>> target = sp.exp(-x)
    >>> proposal = sp.exp(-x / 2) / 2
    >>> find_optimal_M(
    ...     target,
    ...     (0, float("inf")),
    ...     proposal,
    ...     (0, float("inf")),
    ... )

    Callable functions example:

    >>> def target(x): return np.exp(-x)
    >>> def proposal(x): return 0.5 * np.exp(-x / 2)
    >>> find_optimal_M(
    ...     target,
    ...     (0, float("inf")),
    ...     proposal,
    ...     (0, float("inf")),
    ...     bounds=(0, 10),
    ... )

    Note
    ---------
    Use numpy for math expressions. Avoid using built-in math package.

    """

    # Dynamically retrieve variable 'x'
    x = None
    proposal = _PDF(proposal_pdf, proposal_support)
    target = _PDF(target_pdf, target_support)
    if target.is_symbolic:
        x = next(iter(target.func.free_symbols), None)
    if x is None and proposal.is_symbolic:
        x = next(iter(proposal.func.free_symbols), None)
    if x is None:
        x = sp.Symbol("x", real=True)

    def _as_callable(pdf: _PDF) -> Callable[[float], float]:
        # turns sp.Expr into a callable function for numerical approximation
        if pdf.is_symbolic:
            return sp.lambdify(x, pdf.func, modules=["scipy", "numpy"])
        return pdf.func

    proposal_zeros = set()

    def _is_valid_pdf(pdf: _PDF) -> bool:
        a, b = pdf.support

        if pdf.is_symbolic:
            try:
                interval = sp.Interval(a, b)

                # handle piecewise functions separately
                if isinstance(pdf.func, sp.Piecewise):
                    for expr, cond in pdf.func.args:
                        if cond is True:
                            active_set = interval
                        else:
                            active_set = sp.solveset(cond, x, domain=interval)

                        if active_set is sp.EmptySet:
                            continue

                        # Constant negative branch over any non-empty active set.
                        if expr.is_number and float(expr) < -error:
                            return False

                        # Try symbolic minimum on the active set.
                        try:
                            min_value = sp.minimum(expr, x, domain=active_set)
                            if min_value.is_real and float(min_value) < -error:
                                return False
                        except Exception:
                            pass
                else:
                    # check normalization
                    integral = sp.integrate(pdf.func, (x, a, b))
                    if abs(float(integral) - 1) > error:
                        return False
                    # check non-negativity
                    min_value = sp.minimum(pdf.func, x, domain=interval)
                    if min_value.is_real and float(min_value) < -error:
                        return False
                    # two pdf tests are passed, return True
                    return True

            except Exception:
                # Fall back to numerical checks below.
                pass

        f = _as_callable(pdf)
        # Check non-negativity numerically on finite support
        if np.isfinite(a) and np.isfinite(b):
            try:
                result = optimize.minimize_scalar(
                    lambda t: float(f(t)),
                    bounds=(a, b),
                    method="bounded",
                )
                if not result.success or result.fun < -error:
                    return False
                if pdf is proposal and result.fun == 0:
                    if target.support[0] <= result.x <= target.support[1]:
                        proposal_zeros.add(result.x)
            except Exception:
                return False

        # Check normalization
        try:
            integral, _ = integrate.quad(
                lambda t: float(f(t)),
                a,
                b,
                limit=200,
            )
        except Exception:
            return False

        return abs(float(integral) - 1.0) < error

    def _support_check(
        proposal_support: tuple[float, float],
        target_support: tuple[float, float],
    ) -> bool:
        p_left, p_right = proposal_support
        t_left, t_right = target_support

        return p_left <= t_left and p_right >= t_right

    best = -np.inf

    def _valid_M(value: float) -> bool:
        return np.isfinite(value) and value >= 1 - error

    def _active_regions(expr: sp.Expr, domain: sp.Interval):
        # Folding also exposes joins in sums of piecewise PDFs and absolute values.
        expr = sp.piecewise_fold(expr.rewrite(sp.Piecewise))
        if isinstance(expr, sp.Piecewise):
            return expr.as_expr_set_pairs(domain=domain)
        return [(expr, domain)]

    def _check_with_sympy(proposal: _PDF, target: _PDF) -> float:
        domain = sp.Interval(*target.support)
        points = set()
        unresolved = None

        def consider(value: sp.Expr, point) -> None:
            nonlocal best, unresolved
            if value == sp.oo:
                raise PDFValidationError(f"Unbounded PDF ratio at x={point}.")
            # A closed special-function value can be real even if SymPy
            # cannot infer that property from its symbolic expression.
            if value.is_real is None and value.is_number:
                value = value.evalf()
            if value.is_real and value.is_number:
                best = max(best, float(value))
            else:
                unresolved = f"Unresolved PDF ratio at x={point}."

        def search_interval(f: sp.Expr, g: sp.Expr, region: sp.Interval) -> None:
            nonlocal unresolved
            if g.is_zero:
                if f.is_zero:
                    return
                if f.is_positive or sp.solveset(f, x, domain=region).is_FiniteSet:
                    raise PDFValidationError(f"Unbounded PDF ratio on {region}.")
                unresolved = f"Proposal vanishes on {region}."
                return

            # Locate zeros before simplification can cancel them. The derivative
            # can also be singular at a corner where the ratio itself is finite.
            zeros = sp.solveset(g, x, domain=region)
            if zeros.is_FiniteSet:
                proposal_zeros.update(zeros)
            else:
                unresolved = f"Could not isolate proposal zeros on {region}."
                zeros = sp.EmptySet

            ratio = sp.simplify(f / g)
            derivative = sp.diff(ratio, x)
            cuts = zeros
            for expr in (f, g, derivative):
                singular = sp.singularities(expr, x, domain=region)
                if singular.is_FiniteSet:
                    cuts = cuts.union(singular)
                else:
                    unresolved = f"Could not isolate singularities on {region}."

            points.update(cuts)
            if derivative.is_zero:
                consider(ratio, region)
                return

            for span in sp.Union.make_args(region.interior - cuts):
                if not isinstance(span, sp.Interval):
                    unresolved = f"Could not partition {region}."
                    continue
                for point, direction in ((span.start, "+"), (span.end, "-")):
                    consider(sp.limit(ratio, x, point, dir=direction), point)

                roots = sp.solveset(derivative, x, domain=span)
                if not roots.is_FiniteSet:
                    unresolved = f"Unresolved stationary points on {span}."
                    continue
                for point in roots:
                    consider(ratio.subs(x, point), point)

        targets = _active_regions(target.func, domain)
        proposals = _active_regions(proposal.func, domain)
        for f, target_set in targets:
            for g, proposal_set in proposals:
                for region in sp.Union.make_args(target_set & proposal_set):
                    if region.is_FiniteSet:
                        points.update(region)
                    elif isinstance(region, sp.Interval):
                        points.update(region.boundary)
                        search_interval(f, g, region)
                    else:
                        unresolved = f"Unresolved active region {region}."

        # At jumps the included value can differ from both one-sided limits.
        for point in points:
            f = target.func.subs(x, point)
            g = proposal.func.subs(x, point)
            if g.is_zero:
                if f.is_positive or (f.is_number and f.evalf().is_positive):
                    raise PDFValidationError(f"Unbounded PDF ratio at x={point}.")
                if not f.is_zero:
                    unresolved = f"Unresolved target at proposal zero x={point}."
            elif not (f.has(sp.nan, sp.zoo) or g.has(sp.nan, sp.zoo)):
                consider(f / g, point)

        if unresolved:
            raise SympyFailedError(unresolved)
        if not _valid_M(best):
            raise SympyFailedError("Could not establish a finite maximum of at least 1.")
        return best

    def _check_with_scipy(proposal: _PDF, target: _PDF) -> float:
        f = _as_callable(target)
        g = _as_callable(proposal)
        a, b = target.support
        finite = np.isfinite(a) and np.isfinite(b)
        if finite:
            left, right = a, b
        elif bounds is None:
            raise BoundsNotProvidedError(
                "Please provide sufficiently large bounds for numerical "
                "optimization. Or try using Sympy expression for analytic optimization."
            )
        else:
            left, right = max(a, bounds[0]), min(b, bounds[1])

        def _ratio_at(t: float) -> float | None:
            nonlocal best
            # A floating-point underflow is not evidence of a proposal zero.
            try:
                with np.errstate(
                    under="raise", over="raise", divide="ignore", invalid="ignore"
                ):
                    ft = float(f(np.float64(t)))
                    gt = float(g(np.float64(t)))
            except (FloatingPointError, OverflowError) as exc:
                raise ScipyFailedError(
                    f"Cannot evaluate PDF ratio at x={t}: {exc}"
                ) from exc
            except ZeroDivisionError:
                return None

            if ft < -error:
                raise PDFValidationError(f"Target pdf is negative at x={t}.")
            if gt < -error:
                raise PDFValidationError(f"Proposal pdf is negative at x={t}.")
            if np.isnan(ft) or np.isnan(gt) or (np.isinf(ft) and np.isinf(gt)):
                return None
            if (gt == 0 and ft > 0) or np.isinf(ft):
                raise PDFValidationError(f"Unbounded PDF ratio at x={t}.")
            if gt <= 0:
                return None

            value = max(ft, 0.0) / gt
            if not np.isfinite(value):
                raise ScipyFailedError(f"PDF ratio overflow at x={t}.")
            best = max(best, value)
            return value

        def _one_sided_ratio(t: float, edge: float) -> float:
            previous = None
            stable = 0
            # Halve the distance until the ratio settles or we run out of precision.
            for i in range(4, np.finfo(float).nmant + 2):
                nearby = t + (edge - t) * 2.0**-i
                if nearby == t:
                    break
                value = _ratio_at(nearby)
                if value is None:
                    break
                if previous is not None and np.isclose(
                    value, previous, rtol=1e-10, atol=1e-10
                ):
                    stable += 1
                    if stable >= 2 and i >= 12:
                        return value
                else:
                    stable = 0
                previous = value
            side = "left" if edge < t else "right"
            raise ScipyFailedError(
                f"PDF ratio did not stabilize as x approached {t} from the {side}."
            )

        def neg_ratio(t: float) -> float:
            value = _ratio_at(t)
            if value is None:
                value = max(
                    _one_sided_ratio(t, edge) for edge in (left, right) if edge != t
                )
            return -value

        # Include actual support endpoints, even on a half-line. Interior
        # samples can expose isolated zeros that a continuous search misses.
        for t in {a, b}.union(map(float, proposal_zeros)):
            if left <= t <= right:
                neg_ratio(t)
        for t in np.linspace(left, right, 17)[1:-1]:
            neg_ratio(t)

        if not (target.is_symbolic and proposal.is_symbolic):
            result = optimize.differential_evolution(
                lambda z: neg_ratio(z[0]), bounds=[(left, right)], maxiter=1000
            )
            if not result.success:
                raise ScipyFailedError(f"PDF ratio search failed: {result.message}")

        if finite:
            result = optimize.minimize_scalar(
                neg_ratio, bounds=(a, b), method="bounded"
            )
            if result.success and _valid_M(-result.fun):
                return best

        result = optimize.differential_evolution(
            lambda z: neg_ratio(z[0]), bounds=[(left, right)], maxiter=1000
        )
        if not result.success:
            raise ScipyFailedError(f"PDF ratio search failed: {result.message}")
        return best

    if not _support_check(proposal_support, target_support):
        raise PDFValidationError("Target support is not a subset of proposal support.")
    if not _is_valid_pdf(proposal):
        raise PDFValidationError("Proposal pdf is not a valid pdf.")
    if not _is_valid_pdf(target):
        raise PDFValidationError("Target pdf is not a valid pdf.")

    fallback = ""
    if target.is_symbolic and proposal.is_symbolic:
        try:
            return float(_check_with_sympy(proposal, target))
        except (SympyFailedError, NotImplementedError, sp.PolynomialError) as exc:
            fallback = f"Symbolic search failed ({exc}). "
            M = _check_with_scipy(proposal, target)
    else:
        M = _check_with_scipy(proposal, target)


    if not _valid_M(M):
        raise ScipyFailedError("Could not establish a finite maximum of at least 1.")
    warnings.warn(
        f"{fallback}Numerical estimate of M. Global domination is unverified.",
        RuntimeWarning,
        stacklevel=2,
    )
    return float(M)
