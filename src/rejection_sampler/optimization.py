import numpy as np
import sympy as sp
from scipy import optimize

from rejection_sampler.exceptions import (
    PDFValidationError,
    ScipyFailedError,
    SympyFailedError,
)
from rejection_sampler.pdf import _PDF
from rejection_sampler.validation import _check_numeric_pdf, _refine_minima


class _Optimizer:
    def __init__(
        self,
        target: _PDF,
        proposal: _PDF,
        x: sp.Symbol,
        error: float,
        search_interval: tuple[float, float],
        proposal_zeros: set[float],
    ):
        self.target = target
        self.proposal = proposal
        self.x = x
        self.error = error
        self.search_interval = search_interval
        self.proposal_zeros = proposal_zeros
        # Keep candidates found before an unresolved symbolic search falls back.
        self.best = -np.inf

    def _valid_M(self) -> bool:
        return np.isfinite(self.best) and self.best >= 1 - self.error

    def check_with_sympy(self) -> float:
        x = self.x
        domain = sp.Interval(*self.target.support)
        points = set()
        unresolved = None

        def consider(value: sp.Expr, point) -> None:
            nonlocal unresolved
            if value == sp.oo:
                raise PDFValidationError(f"Unbounded PDF ratio at x={point}.")
            # A closed special-function value can be real even if SymPy
            # cannot infer that property from its symbolic expression.
            if value.is_real is None and value.is_number:
                value = value.evalf()
            if value.is_real and value.is_number:
                self.best = max(self.best, float(value))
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
                self.proposal_zeros.update(zeros)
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

        targets = self.target.active_regions(domain)
        proposals = self.proposal.active_regions(domain)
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
            f = self.target.func.subs(x, point)
            g = self.proposal.func.subs(x, point)
            if g.is_zero:
                if f.is_positive or (f.is_number and f.evalf().is_positive):
                    raise PDFValidationError(f"Unbounded PDF ratio at x={point}.")
                if not f.is_zero:
                    unresolved = f"Unresolved target at proposal zero x={point}."
            elif not (f.has(sp.nan, sp.zoo) or g.has(sp.nan, sp.zoo)):
                consider(f / g, point)

        if unresolved:
            raise SympyFailedError(unresolved)
        if not self._valid_M():
            raise SympyFailedError(
                "Could not establish a finite maximum of at least 1."
            )
        return self.best

    def check_with_scipy(self) -> float:
        self.f = self.target.as_callable(self.x)
        self.g = self.proposal.as_callable(self.x)
        # Symbolic validation may have finished without taking numerical samples.
        if not np.all(np.isfinite(self.search_interval)):
            validation = _check_numeric_pdf(self.target, self.x, self.error)
            if validation is None:
                raise ScipyFailedError("Could not locate the numerical target mass.")
            self.search_interval, _ = validation
        left, right = self.search_interval

        # Keep endpoints and known proposal zeros in the comparison. The grid
        # also locates peaks that the global search may not converge to.
        grid = np.linspace(left, right, 17)
        samples = {t: self._neg_ratio(t) for t in grid}
        for t in map(float, self.proposal_zeros):
            if left <= t <= right and t not in samples:
                samples[t] = self._neg_ratio(t)

        result = optimize.differential_evolution(
            lambda z: self._neg_ratio(z[0]), bounds=[(left, right)], polish=False
        )
        if not result.success:
            raise ScipyFailedError(f"PDF ratio search failed: {result.message}")
        samples[result.x[0]] = result.fun

        _refine_minima(self._neg_ratio, samples, "PDF ratio")

        self._search_tails(grid, samples)
        if not self._valid_M():
            raise ScipyFailedError(
                "Could not establish a finite maximum of at least 1."
            )
        return self.best

    def _ratio_at(self, t: float) -> float | None:
        a, b = self.target.support
        left, right = self.search_interval
        # A floating-point underflow is not evidence of a proposal zero.
        try:
            with np.errstate(
                under="raise", over="raise", divide="ignore", invalid="ignore"
            ):
                gt = float(self.g(np.float64(t)))
                # A target rounded to zero contributes a negligible ratio
                # only when the proposal is positive and normally represented.
                under = "ignore" if gt >= np.finfo(float).tiny else "raise"
                with np.errstate(under=under):
                    ft = float(self.f(np.float64(t)))
        except (FloatingPointError, OverflowError) as exc:
            raise ScipyFailedError(
                f"Cannot evaluate PDF ratio at x={t}: {exc}"
            ) from exc
        except ZeroDivisionError:
            ft = gt = np.nan

        in_tail = (t <= left and left > a) or (t >= right and right < b)
        if in_tail and not (np.isfinite(ft) and np.isfinite(gt)):
            raise ScipyFailedError(f"Non-finite PDF in the tail at x={t}.")
        if ft < -self.error:
            raise PDFValidationError(f"Target pdf is negative at x={t}.")
        if gt < -self.error:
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
        self.best = max(self.best, value)
        return value

    def _one_sided_ratio(self, t: float, edge: float) -> float:
        previous = None
        stable = 0
        # Halve the distance until the ratio settles or we run out of precision.
        for i in range(4, np.finfo(float).nmant + 2):
            nearby = t + (edge - t) * 2.0**-i
            if nearby == t:
                break
            value = self._ratio_at(nearby)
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

    def _neg_ratio(self, t: float) -> float:
        value = self._ratio_at(t)
        if value is None:
            value = max(
                self._one_sided_ratio(t, edge)
                for edge in self.search_interval
                if edge != t
            )
        return -value

    def _search_tails(self, grid: np.ndarray, samples: dict[float, float]) -> None:
        a, b = self.target.support
        left, right = self.search_interval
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
                    band = {t: self._neg_ratio(t) for t in probes}
                    ratios = -np.array(list(band.values()))
                    band[neighbor] = inner
                    _refine_minima(self._neg_ratio, band, "PDF ratio")
                except ScipyFailedError as exc:
                    raise ScipyFailedError(f"{message}: {exc}") from exc

                # Require two declining or nearly flat bands. A small but
                # persistent increase alone is not evidence of convergence.
                span = np.ptp(ratios)
                scale = max(1.0, ratios.max())
                flat = span <= self.error * scale / 100 and (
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
