"""Reference problems and expected answers from docs/reference-cases.md."""

import numpy as np
import pytest
import sympy as sp
from sympy import Abs, Piecewise, Rational, exp, pi, sqrt

from rejection_sampler import find_optimal_M
from rejection_sampler.exceptions import PDFValidationError, ScipyFailedError

x = sp.Symbol("x", real=True)
half = Rational(1, 2)
unit = (0, 1)
positive = (0, np.inf)
real = (-np.inf, np.inf)
negative = (-np.inf, 0)
normal = exp(-(x**2) / 2) / sqrt(2 * pi)
wide_normal = exp(-(x**2) / 8) / (2 * sqrt(2 * pi))
shifted_normal = normal.subs(x, x - 1)
laplace = exp(-Abs(x)) / 2
cauchy = 1 / (pi * (1 + x**2))
wide_cauchy = 2 / (pi * (4 + x**2))
student = (2 + x**2) ** (-3 * half)
logistic = exp(-x) / (1 + exp(-x)) ** 2
beta22 = 6 * x * (1 - x)
arcsine = 1 / (pi * sqrt(x * (1 - x)))
tail_mass = (1 + sp.erf(-3 / sqrt(2))) / 2
central_mass = sp.erf(1 / sqrt(2))
bessel = sp.besseli(0, 2)
triangle = Piecewise((4 * x, x < half), (4 * (1 - x), True))
left = Piecewise((4 * x, x < half), (4 * (1 - x), x < 1), (0, True))
right = Piecewise((0, x < 1), (4 * (x - 1), x < 3 * half), (4 * (2 - x), True))
histogram = Piecewise((half, x < half), (2, x < Rational(3, 4)), (1, True))
left_normal = normal.subs(x, x + 2)
right_normal = normal.subs(x, x - 2)

# Target, proposal, target support, proposal support, exact M or validation reason.
CASES = {
    "W01": (beta22, 1, unit, unit, 3 * half),
    "W02": (1, exp(-x), unit, positive, sp.E),
    "W03": (x * exp(-x), exp(-x / 2) / 2, positive, positive, 4 / sp.E),
    "W04": (2 * normal, exp(-x), positive, positive, sqrt(2 * sp.E / pi)),
    "W05": (normal, laplace, real, real, sqrt(2 * sp.E / pi)),
    "W06": (normal, cauchy, real, real, sqrt(2 * pi / sp.E)),
    "W07": (normal, student, real, real, 3 * sqrt(3) / sqrt(2 * pi * sp.E)),
    "W08": (
        normal / tail_mass,
        3 * exp(-3 * (x - 3)),
        (3, np.inf),
        (3, np.inf),
        normal.subs(x, 3) / (3 * tail_mass),
    ),
    # Bounded intervals
    "B01": (1, 1, unit, unit, 1),
    "B02": (Rational(1, 3), Rational(1, 6), (-1, 2), (-2, 4), 2),
    "B03": (2 * x, 1, unit, unit, 2),
    "B04": (3 * (1 - x) ** 2, 1, unit, unit, 3),
    "B05": (30 * x * (1 - x) ** 4, 1, unit, unit, 1536 / 625),
    "B06": (60 * x**3 * (1 - x) ** 2, beta22, unit, unit, 40 / 27),
    "B07": (1, arcsine, unit, unit, pi / 2),
    "B08": (2 * sqrt(1 - x**2) / pi, half, (-1, 1), (-1, 1), 4 / pi),
    "B09": (normal / central_mass, normal, (-1, 1), real, 1 / central_mass),
    "B10": (
        exp(2 * sp.cos(x)) / (2 * pi * bessel),
        1 / (2 * pi),
        (-np.pi, np.pi),
        (-np.pi, np.pi),
        exp(2) / bessel,
    ),
    # Positive variables
    "P01": (2 * exp(-2 * x), exp(-x), positive, positive, 2),
    "P02": (
        2 * sqrt(x / pi) * exp(-x),
        exp(-x / 2) / 2,
        positive,
        positive,
        4 / sqrt(pi * sp.E),
    ),
    "P03": (4 * x**2 * exp(-2 * x), x * exp(-x), positive, positive, 4 / sp.E),
    "P04": (x * exp(-x / 2) / 4, x * exp(-x / 4) / 16, positive, positive, 4),
    "P05": (2 * x * exp(-(x**2)), exp(-x), positive, positive, 2),
    "P06": (
        x * exp(-(x**2) / 2),
        exp(-(x**2) / 4) / sqrt(pi),
        positive,
        positive,
        sqrt(2 * pi / sp.E),
    ),
    "P07": (3 / x**4, 1 / x**2, (1, np.inf), (1, np.inf), 3),
    "P08": (
        normal.subs(x, sp.log(x)) / x,
        wide_normal.subs(x, sp.log(x)) / x,
        positive,
        positive,
        2,
    ),
    "P09": (
        exp(-((x - 1) ** 2) / (2 * x)) / sqrt(2 * pi * x**3),
        exp(-x / 2) / 2,
        positive,
        positive,
        sqrt(54 / (pi * sp.E)),
    ),
    "P10": ((1 + x) ** -2, 2 * cauchy, positive, positive, pi / 2),
    # Real line
    "R01": (normal, wide_normal, real, real, 2),
    "R02": (shifted_normal, wide_normal, real, real, 2 * exp(Rational(1, 6))),
    "R03": (cauchy, wide_cauchy, real, real, 2),
    "R04": (wide_cauchy, cauchy, real, real, 2),
    "R05": (logistic, laplace, real, real, 2),
    "R06": (exp(-x - exp(-x)), logistic, real, real, 4 / sp.E),
    "R07": (normal * (1 + sp.erf(sqrt(2) * x)), normal, real, real, 2),
    "R08": (
        3 * exp(-(Abs(x) ** (3 * half))) / (4 * sp.gamma(Rational(2, 3))),
        laplace,
        real,
        real,
        3 * exp(Rational(4, 27)) / (2 * sp.gamma(Rational(2, 3))),
    ),
    "R09": (exp(-Abs(x - 1)) / 2, laplace, real, real, sp.E),
    "R10": (student, cauchy, real, real, 2 * pi / (3 * sqrt(3))),
    # Suprema approached only in the tails (derivations in docs/reference-cases.md).
    "T01": (3 * x**2 / (1 + x) ** 4, (1 + x) ** -2, positive, positive, 3),
    "T02": (2 * exp(x) * (1 - exp(x)), exp(x), negative, negative, 2),
    "T03": (9 * (18 + x**2) ** (-3 * half), student, real, real, 9),
    "T04": (3 * exp(-x) / (1 + 3 * exp(-x)) ** 2, logistic, real, real, 3),
    # Mixtures and piecewise densities
    "M01": (triangle, 1, unit, unit, 2),
    "M02": (triangle, beta22, unit, unit, 4 / 3),
    "M03": (histogram, 1, unit, unit, 2),
    "M04": ((left + 2 * right) / 3, half, (0, 2), (0, 2), 8 / 3),
    "M05": (15 * x * (1 - x) ** 4 + 15 * x**4 * (1 - x), 1, unit, unit, 5 / 4),
    "M06": (
        (left_normal + 3 * right_normal) / 4,
        (left_normal + right_normal) / 2,
        real,
        real,
        3 / 2,
    ),
    # Impossible proposals
    "N01": (1, 2, unit, (0, 0.5), "subset"),
    "N02": (normal, exp(-x), real, positive, "subset"),
    "N03": (arcsine, 1, unit, unit, "ratio"),
    "N04": (beta22, 12 * x**2 * (1 - x), unit, unit, "ratio"),
    "N05": (x * exp(-x), exp(-x), positive, positive, "ratio"),
    "N06": (exp(-x), 2 * exp(-2 * x), positive, positive, "ratio"),
    "N07": (shifted_normal, normal, real, real, "ratio"),
    "N08": (cauchy, normal, real, real, "ratio"),
    "N09": (half, (left + right) / 2, (0, 2), (0, 2), "ratio"),
    # Invalid densities
    "V01": (x, 1, unit, unit, "Target pdf"),
    "V02": (1, 6 * x, unit, unit, "Proposal pdf"),
    "V03": (4 * x - 1, 1, unit, unit, "Target pdf"),
    "V04": (1, 3 - 4 * x, unit, unit, "Proposal pdf"),
}


def _as_callable(expr, support):
    evaluate = sp.lambdify(x, expr, modules=["scipy", "numpy"])

    def pdf(t):
        if not support[0] <= t <= support[1]:
            return 0.0
        return float(evaluate(np.float64(t)))

    return pdf


@pytest.mark.parametrize(
    "case_id,mode,seed",
    [
        pytest.param(case_id, mode, 0, id=f"{case_id}-{mode}-seed0")
        for case_id in CASES
        for mode in ("callable", "sympy")
    ]
    + [
        # Only these two cases changed pass status across the ten benchmark seeds.
        pytest.param(case_id, "callable", seed, id=f"{case_id}-callable-seed{seed}")
        for case_id in ("P07", "P10")
        for seed in range(1, 10)
    ],
)
def test_reference_case(case_id, mode, seed):
    target, proposal, target_support, proposal_support, expected = CASES[case_id]
    target = sp.sympify(target)
    proposal = sp.sympify(proposal)
    if mode == "callable":
        target = _as_callable(target, target_support)
        proposal = _as_callable(proposal, proposal_support)

    args = (target, target_support, proposal, proposal_support)
    state = np.random.get_state()
    try:
        np.random.seed(seed)
        if case_id == "N04" and mode == "callable":
            with pytest.raises(ScipyFailedError, match="PDF ratio did not stabilize"):
                find_optimal_M(*args)
        elif case_id in ("N05", "N06", "N07", "N08") and mode == "callable":
            with pytest.raises(ScipyFailedError, match=r"Unresolved .*tail growth"):
                find_optimal_M(*args)
        elif isinstance(expected, str):
            with pytest.raises(PDFValidationError, match=expected):
                find_optimal_M(*args)
        else:
            result = find_optimal_M(*args)
            assert result == pytest.approx(float(expected), rel=1e-6, abs=0)
    finally:
        np.random.set_state(state)
