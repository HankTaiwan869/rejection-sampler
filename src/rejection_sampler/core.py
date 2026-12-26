import warnings

import sympy as sp

from rejection_sampler.exceptions import SympyFailedError
from rejection_sampler.optimization import _Optimizer
from rejection_sampler.pdf import _PDF, PDF, _resolve_symbol
from rejection_sampler.validation import _validate_pdfs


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

    proposal = _PDF(proposal_pdf, proposal_support)
    target = _PDF(target_pdf, target_support)
    x = _resolve_symbol(target, proposal)

    search_interval, proposal_zeros = _validate_pdfs(target, proposal, x, error)
    optimizer = _Optimizer(target, proposal, x, error, search_interval, proposal_zeros)

    fallback = ""
    if target.is_symbolic and proposal.is_symbolic:
        try:
            return float(optimizer.check_with_sympy())
        except (SympyFailedError, NotImplementedError, sp.PolynomialError) as exc:
            fallback = f"Symbolic search failed ({exc}). "

    M = optimizer.check_with_scipy()
    warnings.warn(
        f"{fallback}Numerical estimate of M. Global domination is unverified.",
        RuntimeWarning,
        stacklevel=2,
    )
    return float(M)
