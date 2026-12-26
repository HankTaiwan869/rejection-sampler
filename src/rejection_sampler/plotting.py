from typing import TYPE_CHECKING

import numpy as np

from rejection_sampler.pdf import PDF, _PDF, _resolve_symbol

if TYPE_CHECKING:
    from matplotlib.axes import Axes


def plot_check(
    target_pdf: PDF,
    target_support: tuple[float, float],
    proposal_pdf: PDF,
    proposal_support: tuple[float, float],
    M: float,
    *,
    xlim: tuple[float, float] | None = None,
) -> "Axes":
    """
    Plot the target and scaled proposal densities and shade the gap.

    Pass the same PDFs and supports as for find_optimal_M and the constant M
    to inspect. The plot defaults to the target support. Specify a finite
    xlim for unbounded targets.

    Returns the Matplotlib Axes without displaying the figure. A finite
    grid can miss peaks and cannot establish global domination.
    """
    try:
        from matplotlib import pyplot as plt
    except ModuleNotFoundError as exc:
        if exc.name != "matplotlib":
            raise
        raise ImportError(
            "plot_check requires Matplotlib. Install it with "
            "pip install 'rejection-sampler[plot]'."
        ) from exc

    if xlim is None:
        xlim = target_support
    if not np.isfinite(xlim).all():
        raise ValueError("Provide a finite xlim for plot_check.")

    target = _PDF(target_pdf, target_support)
    proposal = _PDF(proposal_pdf, proposal_support)
    symbol = _resolve_symbol(target, proposal)
    x = np.linspace(*xlim, 2001)

    def values(pdf: _PDF) -> np.ndarray:
        evaluate = pdf.as_callable(symbol)
        lo, hi = pdf.support
        return np.array([evaluate(t) if lo <= t <= hi else 0.0 for t in x], dtype=float)

    f = values(target)
    envelope = M * values(proposal)

    _, ax = plt.subplots(figsize=(7.8, 4.8))
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#a3afbb")
    ax.tick_params(colors="#1e293b", length=3)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", color="#e5e9ee", linewidth=0.8)
    ax.fill_between(x, f, envelope, color="#00867d", alpha=0.18, linewidth=0)
    ax.plot(x, f, color="#264c87", linewidth=2.3, label="Target $f(x)$")
    ax.plot(x, envelope, color="#00867d", linewidth=2, label="Envelope $M g(x)$")
    ax.set(xlim=xlim, xlabel="$x$", ylabel="Density")
    ax.set_ylim(bottom=0)
    ax.set_title(
        f"Rejection envelope   ($M = {M:.4f}$)", pad=12, fontsize=13, color="#1e293b"
    )
    ax.legend(frameon=False, handlelength=2.4)
    return ax
