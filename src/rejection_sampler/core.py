import warnings
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import sympy as sp
from scipy import integrate, optimize

from rejection_sampler.exceptions import (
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
) -> float:
    """
    Validate a rejection-sampling setup and find or estimate the smallest
    constant ``M`` such that

        target_pdf(x) <= M * proposal_pdf(x)

    for all ``x`` in the target support.

    Both symbolic (`sympy.Expr`) and numerical (`Callable`) probability
    density functions are supported. The function first validates the target
    and proposal distributions, then attempts to compute the supremum of the
    density ratio

        target_pdf(x) / proposal_pdf(x)

    using SymPy when both inputs are symbolic. SymPy can establish extrema
    and limits at infinity. Callable inputs and unresolved symbolic searches
    use SciPy and emit a RuntimeWarning when returning an estimate.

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
        - floating-point comparisons and tail stabilization

    Returns
    -------
    float
        The optimal rejection constant or a numerical estimate. An
        underestimated ``M`` can bias rejection sampling.

    Raises
    ------
    PDFValidationError
        A PDF is invalid, supports are incompatible or domination fails.
    ScipyFailedError
        A numerical calculation is unreliable or tail growth leaves the
        bound unresolved. A finite window alone cannot prove divergence.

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
    ... )

    Note
    ---------
    On infinite support the numerical search expands each tail independently.
    A plateau cannot rule out further growth or an unseen peak.
    Use numerically stable formulas. For example, the standard logistic
    density is ``z / (1 + z)**2`` with ``z = np.exp(-abs(x))``.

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
    search_interval = target.support

    def _refine_minima(
        objective: Callable[[float], float], samples: dict[float, float], label: str
    ) -> None:
        # Center each search on its sample so precision scales with the bracket.
        grid = sorted(samples)
        for lo, center, hi in zip(grid, grid[1:], grid[2:]):
            if samples[center] > min(samples[lo], samples[hi]):
                continue
            if samples[lo] == samples[center] == samples[hi]:
                continue
            refined = optimize.minimize_scalar(
                lambda offset, center=center: objective(center + offset),
                bounds=(lo - center, hi - center),
                method="bounded",
                options={"xatol": (hi - lo) * 1e-12},
            )
            if not refined.success:
                raise ScipyFailedError(f"{label} refinement failed: {refined.message}")

    def _is_valid_pdf(pdf: _PDF) -> bool:
        a, b = pdf.support
        label = "Proposal pdf" if pdf is proposal else "Target pdf"

        if pdf.is_symbolic:
            try:
                mass = sp.S.Zero
                for expr, active in _active_regions(pdf.func, sp.Interval(a, b)):
                    for region in sp.Union.make_args(active):
                        if region.is_FiniteSet:
                            if any(float(expr.subs(x, t)) < -error for t in region):
                                return False
                            continue
                        if not isinstance(region, sp.Interval):
                            raise SympyFailedError
                        minimum = sp.minimum(expr, x, domain=region)
                        if not minimum.is_extended_real:
                            raise SympyFailedError
                        if float(minimum) < -error:
                            return False
                        mass += sp.integrate(expr, (x, region.start, region.end))
                if not mass.has(sp.Integral) and mass.is_extended_real:
                    return abs(float(mass) - 1) <= error
            except (SympyFailedError, NotImplementedError, TypeError, ValueError):
                pass

        return _check_numeric_pdf(pdf, label)

    def _check_numeric_pdf(pdf: _PDF, label: str) -> bool:
        nonlocal search_interval
        a, b = pdf.support
        finite = np.isfinite(a) and np.isfinite(b)
        f = _as_callable(pdf)
        points = {}

        def density(t: float) -> float:
            value = float(f(t))
            if not np.isfinite(value):
                raise ScipyFailedError(f"{label} is non-finite at x={t}.")
            if value < -error:
                raise PDFValidationError(
                    f"{label} is not a valid pdf. Negative at x={t}."
                )
            if not finite:
                points[t] = max(value, 0.0)
            return value

        def check_minimum(t: float) -> float:
            value = density(t)
            if (
                pdf is proposal
                and value == 0
                and target.support[0] <= t <= target.support[1]
            ):
                proposal_zeros.add(t)
            return value

        def transformed(t: float) -> float:
            # t = exp(-distance) maps each entire half-line onto (0, 1].
            distance = -np.log(t)
            if np.isfinite(a):
                return density(a + distance) / t
            if np.isfinite(b):
                return density(b - distance) / t
            return (density(-distance) + density(distance)) / t

        def check_interval(left: float, right: float) -> None:
            # Leave potentially singular endpoints to the ratio checks.
            grid = np.linspace(left, right, 17)[1:-1]
            try:
                samples = {t: check_minimum(t) for t in grid}
                _refine_minima(check_minimum, samples, label)
            except (ArithmeticError, ValueError) as exc:
                raise ScipyFailedError(f"Could not evaluate {label}: {exc}") from exc

        if finite:
            check_interval(a, b)
        try:
            options = {
                "limit": 200,
                "full_output": True,
                "epsabs": error / 10,
                "epsrel": 0,
            }
            with np.errstate(
                over="raise", invalid="ignore", divide="ignore", under="ignore"
            ):
                try:
                    result = integrate.quad(density, a, b, **options)
                except (OverflowError, FloatingPointError):
                    if finite:
                        raise
                    points.clear()
                    result = integrate.quad(transformed, 0, 1, **options)
        except (ArithmeticError, ValueError) as exc:
            raise ScipyFailedError(f"Could not evaluate {label}: {exc}") from exc

        integral, uncertainty, _, *messages = result
        if messages:
            raise ScipyFailedError(f"{label} integration failed: {messages[0]}")
        if not np.isfinite(integral) or not np.isfinite(uncertainty):
            raise ScipyFailedError(f"{label} integration returned a non-finite result.")

        deviation = abs(integral - 1)
        if deviation > error + uncertainty:
            return False
        if deviation + uncertainty > error:
            raise ScipyFailedError(
                f"Uncertain {label} normalization: mass {integral} +/- {uncertainty}."
            )
        if not finite:
            # Approximate percentiles only seed the search. The mass check above
            # uses adaptive quadrature over the entire declared support.
            grid, values = np.array(sorted(points.items())).T
            mass = integrate.cumulative_trapezoid(values, grid, initial=0)
            lo, hi = np.interp([0.05, 0.95], mass / mass[-1], grid)
            left = a if np.isfinite(a) else lo
            right = b if np.isfinite(b) else hi
            if not left < right:
                raise ScipyFailedError(f"Could not locate {label} search interval.")
            check_interval(left, right)
            if pdf is target:
                search_interval = left, right
        return True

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
            raise SympyFailedError(
                "Could not establish a finite maximum of at least 1."
            )
        return best

    def _check_with_scipy(proposal: _PDF, target: _PDF) -> float:
        f = _as_callable(target)
        g = _as_callable(proposal)
        a, b = target.support
        # Symbolic validation may have finished without taking numerical samples.
        if not np.all(np.isfinite(search_interval)) and not _check_numeric_pdf(
            target, "Target pdf"
        ):
            raise ScipyFailedError("Could not locate the numerical target mass.")
        left, right = search_interval

        def _ratio_at(t: float) -> float | None:
            nonlocal best
            # A floating-point underflow is not evidence of a proposal zero.
            try:
                with np.errstate(
                    under="raise", over="raise", divide="ignore", invalid="ignore"
                ):
                    gt = float(g(np.float64(t)))
                    # A target rounded to zero contributes a negligible ratio
                    # only when the proposal is positive and normally represented.
                    under = "ignore" if gt >= np.finfo(float).tiny else "raise"
                    with np.errstate(under=under):
                        ft = float(f(np.float64(t)))
            except (FloatingPointError, OverflowError) as exc:
                raise ScipyFailedError(
                    f"Cannot evaluate PDF ratio at x={t}: {exc}"
                ) from exc
            except ZeroDivisionError:
                ft = gt = np.nan

            in_tail = (t <= left and left > a) or (t >= right and right < b)
            if in_tail and not (np.isfinite(ft) and np.isfinite(gt)):
                raise ScipyFailedError(f"Non-finite PDF in the tail at x={t}.")
            if ft < -error:
                raise PDFValidationError(f"Target pdf is negative at x={t}.")
            if gt < -error:
                raise PDFValidationError(f"Proposal pdf is negative at x={t}.")
            if np.isnan(ft) or np.isnan(gt) or (np.isinf(ft) and np.isinf(gt)):
                return None
            if in_tail and gt < np.finfo(float).tiny:
                raise ScipyFailedError(f"Proposal may have underflowed at x={t}.")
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

        # Keep endpoints and known proposal zeros in the comparison. The grid
        # also locates peaks that the global search may not converge to.
        grid = np.linspace(left, right, 17)
        samples = {t: neg_ratio(t) for t in grid}
        for t in map(float, proposal_zeros):
            if left <= t <= right and t not in samples:
                samples[t] = neg_ratio(t)

        result = optimize.differential_evolution(
            lambda z: neg_ratio(z[0]), bounds=[(left, right)], polish=False
        )
        if not result.success:
            raise ScipyFailedError(f"PDF ratio search failed: {result.message}")
        samples[result.x[0]] = result.fun

        _refine_minima(neg_ratio, samples, "PDF ratio")

        # Extend each infinite side without diluting the central grid. Retain
        # one inner neighbor so peaks at the joins can also be refined.
        center = (left + right) / 2
        if np.isfinite(a):
            center = a
        elif np.isfinite(b):
            center = b
        for side, endpoint, edge, neighbor in (
            ("left", a, left, grid[1]),
            ("right", b, right, grid[-2]),
        ):
            if np.isfinite(endpoint):
                continue
            stable = 0
            previous_span = np.inf
            inner = samples[neighbor]
            message = f"Unresolved {side} tail growth"
            for _ in range(48):
                outer = edge + (edge - center)
                if not np.isfinite(outer) or outer == edge:
                    break
                probes = np.linspace(edge, outer, 9)
                try:
                    band = {t: neg_ratio(t) for t in probes}
                    ratios = -np.array(list(band.values()))
                    band[neighbor] = inner
                    _refine_minima(neg_ratio, band, "PDF ratio")
                except ScipyFailedError as exc:
                    raise ScipyFailedError(f"{message}: {exc}") from exc

                # Require two declining or nearly flat bands. A small but
                # persistent increase alone is not evidence of convergence.
                span = np.ptp(ratios)
                scale = max(1.0, ratios.max())
                flat = span <= error * scale / 100 and (
                    span < previous_span or span <= 32 * np.finfo(float).eps * scale
                )
                stable = stable + 1 if flat or np.all(np.diff(ratios) <= 0) else 0
                if stable >= 2:
                    break
                previous_span = span
                neighbor, edge = probes[-2], outer
                inner = band[neighbor]
            if stable < 2:
                raise ScipyFailedError(f"{message} beyond x={edge}.")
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
