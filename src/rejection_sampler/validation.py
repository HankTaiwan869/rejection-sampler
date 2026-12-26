from collections.abc import Callable

import numpy as np
import sympy as sp
from scipy import integrate, optimize

from rejection_sampler.exceptions import (
    PDFValidationError,
    ScipyFailedError,
    SympyFailedError,
)
from rejection_sampler.pdf import _PDF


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


def _validate_pdf(
    pdf: _PDF,
    x: sp.Symbol,
    error: float,
    target_support: tuple[float, float] | None = None,
) -> tuple[tuple[float, float], set[float]] | None:
    """Return the interval and zeros, or None for an invalid PDF.

    Pass target_support when checking the proposal to collect its zeros
    within the target support.
    """
    a, b = pdf.support
    if pdf.is_symbolic:
        try:
            mass = sp.S.Zero
            for expr, active in pdf.active_regions(sp.Interval(a, b)):
                for region in sp.Union.make_args(active):
                    if region.is_FiniteSet:
                        if any(float(expr.subs(x, t)) < -error for t in region):
                            return None
                        continue
                    if not isinstance(region, sp.Interval):
                        raise SympyFailedError
                    minimum = sp.minimum(expr, x, domain=region)
                    if not minimum.is_extended_real:
                        raise SympyFailedError
                    if float(minimum) < -error:
                        return None
                    mass += sp.integrate(expr, (x, region.start, region.end))
            if not mass.has(sp.Integral) and mass.is_extended_real:
                if abs(float(mass) - 1) <= error:
                    return pdf.support, set()
                return None
        except (SympyFailedError, NotImplementedError, TypeError, ValueError):
            pass

    return _check_numeric_pdf(pdf, x, error, target_support)


def _check_numeric_pdf(
    pdf: _PDF,
    x: sp.Symbol,
    error: float,
    target_support: tuple[float, float] | None = None,
) -> tuple[tuple[float, float], set[float]] | None:
    label = "Target pdf" if target_support is None else "Proposal pdf"
    proposal_zeros = set()
    a, b = pdf.support
    finite = np.isfinite(a) and np.isfinite(b)
    f = pdf.as_callable(x)
    points = {}

    def density(t: float) -> float:
        value = float(f(t))
        if not np.isfinite(value):
            raise ScipyFailedError(f"{label} is non-finite at x={t}.")
        if value < -error:
            raise PDFValidationError(f"{label} is not a valid pdf. Negative at x={t}.")
        if not finite:
            points[t] = max(value, 0.0)
        return value

    def check_minimum(t: float) -> float:
        value = density(t)
        if (
            target_support is not None
            and value == 0
            and target_support[0] <= t <= target_support[1]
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
        return None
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
        return (left, right), proposal_zeros
    return pdf.support, proposal_zeros


def _support_check(
    proposal_support: tuple[float, float],
    target_support: tuple[float, float],
) -> bool:
    p_left, p_right = proposal_support
    t_left, t_right = target_support

    return p_left <= t_left and p_right >= t_right


def _validate_pdfs(
    target: _PDF, proposal: _PDF, x: sp.Symbol, error: float
) -> tuple[tuple[float, float], set[float]]:
    """Return the initial target search interval and known proposal zeros."""
    if not _support_check(proposal.support, target.support):
        raise PDFValidationError("Target support is not a subset of proposal support.")
    proposal_result = _validate_pdf(proposal, x, error, target_support=target.support)
    if proposal_result is None:
        raise PDFValidationError("Proposal pdf is not a valid pdf.")
    target_result = _validate_pdf(target, x, error)
    if target_result is None:
        raise PDFValidationError("Target pdf is not a valid pdf.")
    search_interval, _ = target_result
    _, proposal_zeros = proposal_result
    return search_interval, proposal_zeros
